"""Dataset write paths: human verdicts and hand boxes, machine prelabels,
consensus auto-labels, jury disputes, and the catch log's "Not a dog" tap."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi import status as http_status

from doggy.core.config import Settings
from doggy.events.store import EventStore
from doggy.reaction.dataset_duplicates import FINGERPRINTS
from doggy.reaction.dataset_prune import sidecar_writes
from doggy.web.sidecar_index import SidecarIndex
from doggy.web.routers.dataset.sidecars import (
    FRAME_FILTERS,
    MARKED,
    VERDICTS,
    apply_autolabel,
    apply_clear_auto,
    apply_dispute,
    apply_prelabels,
    editing,
    matches,
    parse_boxes,
    sidecar_or_404,
)


# Everything an answer can change. An answer keeps what it replaced under
# "before" (itself a judgment key, so answering twice can be undone twice).
_JUDGMENT = ("human_label", "labeled_at", "auto_label", "disputed",
             "dispute_settled_at", "human_boxes", "reasons", "before")


def _judgment(meta: dict) -> dict:
    return {k: meta[k] for k in _JUDGMENT if k in meta}


def _undo(meta: dict) -> bool:
    """Put back exactly what the last answer replaced. False when there is
    nothing to put back."""
    before = meta.get("before")
    if not isinstance(before, dict):
        return False
    # Answering settles a dispute, so one that is here came in later.
    newer = {k: meta[k] for k in ("disputed",) if k in meta}
    for key in _JUDGMENT:
        meta.pop(key, None)
    meta.update({**before, **newer})
    return True


def _lists(stem: str, meta: dict) -> dict[str, bool]:
    """Which of the label page's lists the frame is on."""
    return {f: matches(f, meta.get("human_label"), meta, stem)
            for f in FRAME_FILTERS}


def _settle_dispute(meta: dict) -> None:
    # Re-judging a frame settles its dispute PERMANENTLY -- the nightly
    # audit must never ask the same question twice.
    if meta.pop("disputed", None) is not None:
        meta["dispute_settled_at"] = time.time()


def _drop_contradicted_boxes(meta: dict, verdict: str, body: dict) -> None:
    """A bare verdict that CONTRADICTS saved hand boxes wins: the boxes are
    cleared rather than silently outranking the human's newest judgment
    (boxes imply a verdict; a conflicting tap means the boxes were wrong)."""
    if "boxes" in body:
        return
    hand = meta.get("human_boxes")
    if not isinstance(hand, list):
        return
    has_dog_box = any(b.get("label") == "dog" for b in hand)
    wants_dog = verdict in ("dog", "dog_mixed")
    if has_dog_box != wants_dog:
        meta.pop("human_boxes", None)


def _attach_hand_boxes(meta: dict, body: dict) -> None:
    if "boxes" not in body:
        return
    # Hand-drawn boxes: the COMPLETE annotation for this frame (every dog
    # and person). Training trusts them over any model.
    meta["human_boxes"] = parse_boxes(body["boxes"])


def _apply_label(meta: dict, verdict: str, body: dict) -> None:
    meta["before"] = _judgment(meta)
    meta["human_label"] = verdict
    meta["labeled_at"] = time.time()
    # A human verdict supersedes any machine auto-label.
    meta.pop("auto_label", None)
    _settle_dispute(meta)
    _drop_contradicted_boxes(meta, verdict, body)
    _attach_hand_boxes(meta, body)


_DOG = ("dog", "dog_mixed")


def _mark_not_dog(meta: dict) -> None:
    if MARKED in meta.get("reasons", []) and meta.get("human_label") not in _DOG:
        return
    # The tap IS the verdict: this frame needs no second review.
    _apply_label(meta, "no_dog", {})
    meta["reasons"] = [MARKED]


def _mark_dog(meta: dict) -> None:
    """"It was a dog" is the newest word on it, whatever was said before."""
    if MARKED in meta.get("reasons", []):
        # Undo only the tap: the label page may have answered since.
        if meta.get("human_label") == "no_dog":
            _undo(meta)
        if MARKED in meta.get("reasons", []):
            meta["reasons"] = ["fire"]
    # Also when the answer was "dog" already: the new time keeps an older Undo
    # on the label page from taking it back.
    label = meta.get("human_label")
    _apply_label(meta, label if label in _DOG else "dog", {})


def build_router(settings: Settings, event_store: EventStore,
                 index: SidecarIndex) -> APIRouter:
    router = APIRouter()
    # Two taps on one visit must not make two photos or opposite answers.
    marking = threading.Lock()

    @router.post("/api/dataset/label")
    def api_label(body: dict) -> dict:
        verdict = body.get("verdict")
        if verdict != "undo" and verdict not in VERDICTS:
            raise HTTPException(status_code=422,
                                detail="verdict must be dog, dog_mixed, person, empty, "
                                       "skip, or undo")
        stem, side = sidecar_or_404(settings.dataset_dir, str(body.get("name", "")))
        with editing(side, index) as meta:
            was_on = _lists(stem, meta)
            if verdict != "undo":
                _apply_label(meta, verdict, body)
            # "labeled_at" says which answer the page is taking back: a newer
            # one, from another tab, stays.
            elif (body.get("labeled_at") != meta.get("labeled_at")
                  or not _undo(meta)):
                raise HTTPException(status_code=http_status.HTTP_409_CONFLICT,
                                    detail="nothing to undo")
            labeled_at = meta.get("labeled_at")
            # Which lists it left (-1) and joined (1), so the page can keep
            # its counts without the server counting every frame again.
            moved = {f: on - was_on[f] for f, on in _lists(stem, meta).items()
                     if on != was_on[f]}
        return {"ok": True, "labeled_at": labeled_at, "moved": moved}

    @router.post("/api/dataset/prelabels")
    def api_prelabels(body: dict) -> dict:
        """Merge big-model boxes (computed off-box, on the Mac) into a
        sidecar. The review page shows these as the machine's best guess and
        seeds the box editor from them -- they are what training will use
        unless a human overrides with hand boxes."""
        _, side = sidecar_or_404(settings.dataset_dir, str(body.get("name", "")))
        clean = parse_boxes(body.get("boxes"))
        with editing(side, index) as meta:
            apply_prelabels(meta, str(body.get("model", "?")), clean)
        return {"ok": True}

    @router.post("/api/dataset/autolabel")
    def api_autolabel(body: dict) -> dict:
        """Machine consensus verdict (deployed nano + big model agreeing),
        written by the trainer's nightly pass. Never touches a frame a human
        has judged, and trains only in the train split -- the held-out exam
        stays human-verified."""
        verdict = body.get("verdict")
        if verdict not in ("dog", "person", "empty"):
            raise HTTPException(status_code=422,
                                detail="verdict must be dog, person, or empty")
        _, side = sidecar_or_404(settings.dataset_dir, str(body.get("name", "")))
        with editing(side, index) as meta:
            applied = apply_autolabel(meta, verdict, time.time())
        return {"ok": True} if applied else {"ok": True, "skipped": "human label wins"}

    @router.post("/api/dataset/autolabel/clear")
    def api_clear_autolabel(body: dict) -> dict:
        """The jury re-judged this frame after a labeler change and no
        longer vouches for its auto-label: the frame returns to the human
        queue. Never touches a frame a human has judged."""
        _, side = sidecar_or_404(settings.dataset_dir, str(body.get("name", "")))
        with editing(side, index) as meta:
            applied = apply_clear_auto(meta)
        return {"ok": True} if applied else {
            "ok": True, "skipped": "human label wins or no auto-label"}

    @router.post("/api/dataset/dispute")
    def api_dispute(body: dict) -> dict:
        """The nightly jury contradicts an existing label: flag the frame
        for human re-review. Any fresh human verdict clears the flag."""
        _, side = sidecar_or_404(settings.dataset_dir, str(body.get("name", "")))
        model_says = str(body.get("model_says", ""))
        if not model_says:
            raise HTTPException(status_code=422, detail="model_says required")
        with editing(side, index) as meta:
            applied = apply_dispute(meta, model_says,
                                    float(body.get("nano_conf", 0)), time.time())
        return {"ok": True} if applied else {
            "ok": True, "skipped": "human already arbitrated"}

    def _visit_sample(event_id: str) -> str | None:
        """The training photo already kept for this visit: saved when the
        sound played, or copied by an earlier "Not a dog"."""
        for stem, meta in reversed(index.snapshot()):
            if meta.get("event_id") == event_id and (
                    {"fire", MARKED} & set(meta.get("reasons", []))):
                return stem
        return None

    @router.post("/api/dataset/mark/{event_id}")
    def api_mark_visit(event_id: str, body: dict | None = None) -> dict:
        """A visit's "Not a dog" button, and with {"not_dog": false} its
        "It was a dog" button. The visit leaves (or rejoins) the counts, and
        its one training photo carries the same answer. Works even with
        capture off: an explicit user label is always worth keeping.
        {"asked_dog": false} says the button named another animal: "not a
        cat" and "it was a cat" don't answer "is there a dog?", so the
        photo's answer stays as it is."""
        not_dog = bool((body or {}).get("not_dog", True))
        asked_dog = bool((body or {}).get("asked_dog", True))
        with marking:
            return _mark(Path(event_id).name, not_dog, asked_dog)

    def _mark(event_id: str, not_dog: bool, asked_dog: bool) -> dict:
        record = event_store.get(event_id)
        if record is None:
            raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND,
                                detail="not found")
        if not_dog and not asked_dog:
            event_store.set_not_dog(record.id, True)
            return {"ok": True}
        stem = _visit_sample(record.id)
        out = Path(settings.dataset_dir)
        if stem is None and not_dog:
            src = Path(settings.event_log_dir) / record.thumb
            if not src.is_file():
                raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND,
                                    detail="snapshot missing")
            out.mkdir(parents=True, exist_ok=True)
            stem = f"sample_{int(time.time() * 1000)}"
            shutil.copyfile(src, out / f"{stem}.jpg")
            (out / f"{stem}.json").write_text(json.dumps({
                "wall_time": record.wall_time or time.time(),
                "reasons": ["fire"],
                "event_id": record.id,
                "event_confidence": record.confidence,
            }))
        if stem is not None:
            with editing(out / f"{stem}.json", index) as meta:
                if not_dog:
                    _mark_not_dog(meta)
                elif asked_dog:
                    _mark_dog(meta)
                elif MARKED in meta.get("reasons", []):
                    # Or a restart, or an older Undo, marks the visit again.
                    meta.update(reasons=["fire"], labeled_at=time.time())
        event_store.set_not_dog(record.id, not_dog)
        return {"ok": True}

    @router.post("/api/dataset/clear")
    def api_clear_dataset() -> dict:
        d = Path(settings.dataset_dir)
        if not d.is_dir():
            return {"ok": True}
        for p in d.glob("sample_*"):
            if p.is_file():
                with sidecar_writes:  # or a label being saved writes its file again
                    p.unlink(missing_ok=True)  # the clean-up may be deleting too
        (d / FINGERPRINTS).unlink(missing_ok=True)
        return {"ok": True}

    return router
