from pathlib import Path

import numpy as np
import pytest

from doggy.core.config import TunableSettings
from doggy.vision.detection import Detection
from doggy.vision.detector import DATASET_FLOOR, StubDetector, keep_detection, select_device


def test_stub_detector_scripts_returns():
    stub = StubDetector([[Detection("dog", 0.9, (0, 0, 1, 1))], []])
    assert stub.detect(np.zeros((2, 2))) == [Detection("dog", 0.9, (0, 0, 1, 1))]
    assert stub.detect(np.zeros((2, 2))) == []
    assert stub.detect(np.zeros((2, 2))) == []  # exhausted -> empty


def test_select_device_returns_known_value():
    assert select_device() in {"mps", "cpu"}


def _keep_cfg(**over):
    base = dict(confidence=0.55, inventory_confidence=0.4, inventory_enabled=True)
    base.update(over)
    return TunableSettings(**base)


def test_keep_detection_alarm_threshold_not_loosened_by_inventory():
    # The laxer inventory bar must never admit a watched-class or person box.
    assert keep_detection("dog", 0.45, _keep_cfg()) is False
    assert keep_detection("person", 0.45, _keep_cfg()) is False


def test_keep_detection_inventory_uses_its_own_bar():
    assert keep_detection("cup", 0.45, _keep_cfg()) is True
    assert keep_detection("cup", 0.35, _keep_cfg()) is False


def test_keep_detection_inventory_disabled_drops_inventory():
    assert keep_detection("cup", 0.45, _keep_cfg(inventory_enabled=False)) is False


def test_keep_detection_target_above_threshold_kept():
    assert keep_detection("dog", 0.6, _keep_cfg()) is True


@pytest.mark.slow
@pytest.mark.skipif(not Path("tests/fixtures/dog.jpg").is_file(),
                    reason="photo fixtures are local-only, never in the repo")
def test_yolo_detects_dog_and_ignores_empty_room():
    from doggy.vision.detector import YoloDetector
    from doggy.core.config import TunableSettings
    from doggy.core.runtime import RuntimeSettings
    import cv2

    det = YoloDetector(Path("models/yolo26n.pt"), RuntimeSettings(TunableSettings(confidence=0.4)))
    dog = cv2.imread("tests/fixtures/dog.jpg")
    empty = cv2.imread("tests/fixtures/empty_room.jpg")
    assert any(d.label == "dog" for d in det.detect(dog))
    assert not any(d.label == "dog" for d in det.detect(empty))


def test_keep_detection_dataset_capture_lowers_floor_for_watched_classes():
    # With capture on, sub-threshold dogs/people survive down to DATASET_FLOOR
    # (the analyzer routes them to lowconf, never to alarm inputs).
    cfg = _keep_cfg(dataset_enabled=True)
    assert keep_detection("dog", 0.45, cfg) is True
    assert keep_detection("person", 0.30, cfg) is True
    assert keep_detection("dog", DATASET_FLOOR - 0.01, cfg) is False
    # Inventory bar unaffected by capture.
    assert keep_detection("cup", 0.35, cfg) is False


def test_a_crashed_model_is_reported_until_it_answers_again(monkeypatch):
    # "No dog" from a detector that crashed must not read as a checked picture.
    from concurrent.futures import Future
    from types import SimpleNamespace

    from doggy.core.runtime import RuntimeSettings
    from doggy.vision.detector import YoloDetector

    def pool(outcome):
        done = Future()
        if isinstance(outcome, Exception):
            done.set_exception(outcome)
        else:
            done.set_result(outcome)
        return SimpleNamespace(submit=lambda *a: done, shutdown=lambda **k: None)

    pools = iter([pool(RuntimeError("the child died")), pool([("dog", 0.9, (0, 0, 1, 1))])])
    monkeypatch.setattr(YoloDetector, "_start_pool", lambda self: next(pools))
    detector = YoloDetector("model", RuntimeSettings(TunableSettings()), device="cpu")
    frame = np.zeros((2, 2, 3), np.uint8)
    assert detector.detect(frame) == [] and detector.failing
    assert [d.label for d in detector.detect(frame)] == ["dog"] and not detector.failing
