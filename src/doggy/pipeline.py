from __future__ import annotations

import logging
import random
import threading
import time
from typing import Callable

import numpy as np

from doggy.vision.camera import Camera
from doggy.reaction.clips import ClipService
from doggy.core.config import Settings
from doggy.vision.analysis import DetectionAnalyzer, InventoryTracker
from doggy.core.pacer import Pacer
from doggy.hardware.power import PowerMonitor
from doggy.decision.gate import FireGate
from doggy.decision.schedule import armed_state
from doggy.reaction.hub import DogCaught, ReactionHub
from doggy.reaction.dataset import DatasetCapture
from doggy.reaction.outcome import OutcomeWatcher
from doggy.reaction.recorder import Recorder
from doggy.core.runtime import RuntimeSettings
from doggy.core.status import CONFIDENCE_DECIMALS, FrameBuffer, StatusStore
from doggy.hardware.thermal import ThermalGovernor
from doggy.decision.trigger import TriggerLogic
from doggy.vision.annotate import annotate

log = logging.getLogger("doggy")

# Idle poll while the detect loop waits for the capture thread's first frame.
_IDLE_POLL_SECONDS = 0.01
# Decimal places for the FPS readout (confidence uses CONFIDENCE_DECIMALS).
_FPS_DECIMALS = 1
_FPS_EMA_ALPHA = 0.2  # ~10-iteration memory for the smoothed FPS


def _fractions(box: tuple[int, int, int, int], shape: tuple[int, ...]) -> list[float]:
    h, w = shape[0], shape[1]
    return [round(min(1.0, max(0.0, v / size)), 3)
            for v, size in zip(box, (w, h, w, h))]


class Pipeline:
    def __init__(self, *, settings: Settings, analyzer: DetectionAnalyzer, camera: Camera,
                 runtime: RuntimeSettings, status: StatusStore,
                 raw_buffer: FrameBuffer, annotated_buffer: FrameBuffer,
                 gate: FireGate, recorder: Recorder, hub: ReactionHub,
                 clip_service: ClipService, outcome: OutcomeWatcher,
                 dataset: DatasetCapture | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 rng: random.Random | None = None) -> None:
        self.settings = settings
        self.analyzer = analyzer
        self.camera = camera
        self.runtime = runtime
        self.status = status
        self.raw_buffer = raw_buffer
        self.annotated_buffer = annotated_buffer
        self.gate = gate
        self.recorder = recorder
        self.hub = hub
        # Per-frame stage here and a hub Reaction (registers its pending clip on fire).
        self.clip_service = clip_service
        # Per-frame stage here and a hub Reaction (opens its incident on fire).
        self.outcome = outcome
        # Per-frame stage here and a hub Reaction (keeps the fire frame);
        # optional so web-less tests need not build one.
        self.dataset = dataset
        self.clock = clock
        self.trigger = TriggerLogic(runtime, rng=rng or random.Random())
        self.inventory_tracker = InventoryTracker()
        self.pacer = Pacer(clock=clock)
        self.governor = ThermalGovernor()
        self.power = PowerMonitor(clock=clock)
        # Last place a triggering animal was seen: the fire edge can land on a
        # flicker frame that has none.
        self._last_box: list[float] | None = None

    def run_once(self, frame: np.ndarray, at: float | None = None) -> bool:
        """Process a single frame: detect, annotate, trigger, maybe fire.
        ``at`` is when the camera delivered it (monotonic)."""
        now = self.clock()
        cfg = self.runtime.get()
        analysis = self.analyzer.analyze(frame, cfg)
        on_counter = self.inventory_tracker.update([d.label for d in analysis.inventory])
        # `targets` are drawn; `candidates` are the in-zone subset that may trigger.
        show_people = analysis.people if cfg.person_suppression_enabled else None
        annotated = annotate(frame, analysis.targets, analysis.candidates,
                             people=show_people,
                             inventory=analysis.inventory if cfg.show_inventory_boxes else None)
        blind, first = self.analyzer.blind, self.annotated_buffer.get() is None
        if blind:
            # Before a fire on this frame closes the visit it belongs to.
            self.outcome.on_unchecked()
            # Keep the old time: the age counts from the last CHECKED picture.
            _, at = self.annotated_buffer.get_timed()
        elif first:
            at = None  # it waited for the model to load; the camera is fine
        if not (blind and first):  # nothing was checked yet: still starting
            self.annotated_buffer.set(annotated, at)
        self.clip_service.on_frame(annotated, now, cfg)
        best = max(analysis.candidates, key=lambda d: d.confidence, default=None)
        top = best.confidence if best else 0.0
        dog_box = _fractions(best.box, frame.shape) if best else None
        self._last_box = dog_box or self._last_box
        fired = self.trigger.update(analysis.candidates, now)
        muted = not self.gate.allow(now)
        if fired and not muted:
            # Log the peak confidence over the confirm window (fire_confidence), not
            # this frame's `top`: the fire edge can land on a flicker frame that logs 0.
            # `now` = injected monotonic clock; time.time() = wall-clock for the record.
            record = self.recorder.record(
                frame, self.trigger.fire_confidence, self.trigger.fire_latency,
                time.time(), now, box=self._last_box,
            )
            self.gate.note_fire(now)
            self.hub.publish(DogCaught(record, frame, now))
            self.status.update(last_fire_ts=record.ts, last_fire_thumb=record.thumb)
        # After the fire block so the fire frame that opens an incident is
        # also its first observation.
        if blind:
            self.outcome.on_unchecked()  # also the visit this frame opened
        else:
            self.outcome.on_frame(analysis, now, cfg)
        if self.dataset is not None:
            # RAW frame, deliberately: annotated pixels would poison training.
            self.dataset.on_frame(frame, analysis, now, cfg)
        self.clip_service.finalize_due(now, cfg)
        self.status.update(state=self.trigger.state.value, confidence=round(top, CONFIDENCE_DECIMALS),
                           dog_box=dog_box,
                           # targets counts what is drawn/"in view"; certainty still comes from candidates.
                           targets=len(analysis.targets),
                           people=len(analysis.people) if cfg.person_suppression_enabled else 0,
                           on_counter=on_counter,
                           fires_this_hour=self.gate.fires_last_hour(now), muted=muted,
                           limit_seconds=self.gate.limit_remaining(now),
                           snoozed_until_seconds=self.gate.snooze_remaining(now))
        return fired and not muted

    def _capture_loop(self, stop: threading.Event) -> None:
        try:
            for frame in self.camera.frames():
                if stop.is_set():
                    return
                self.raw_buffer.set(frame)
        except Exception:
            log.exception("capture thread failed; signaling shutdown")
            stop.set()

    def run(self, stop: threading.Event) -> None:
        cap = threading.Thread(target=self._capture_loop, args=(stop,), daemon=True)
        cap.start()
        last = self.clock()
        fps_avg: float | None = None
        while not stop.is_set():
            frame, at = self.raw_buffer.get_timed()
            if frame is None:
                time.sleep(_IDLE_POLL_SECONDS)
                continue
            cfg = self.runtime.get()
            temp = self.governor.read_temp_c()
            interval = self.governor.effective_interval(temp, cfg)
            power = self.power.read()
            armed, next_change = armed_state(cfg, time.time())
            self.status.update(
                temp_c=temp, detect_interval_effective=interval,
                undervolt_now=power.undervolt_now if power else None,
                undervolt_since_boot=power.undervolt_since_boot if power else None,
                armed=armed, next_change_seconds=next_change,
            )
            self.pacer.wait(interval)
            self.run_once(frame, at)
            now = self.clock()
            dt = now - last
            if dt > 0:
                inst = 1.0 / dt
                # EMA (~10-iteration memory): one slow iteration (a catch's
                # snapshot + event write) must not read as "0.1 FPS".
                fps_avg = inst if fps_avg is None else (
                    fps_avg + _FPS_EMA_ALPHA * (inst - fps_avg))
                self.status.update(fps=round(inst, _FPS_DECIMALS),
                                   fps_avg=round(fps_avg, _FPS_DECIMALS))
            last = now
        self.camera.close()
