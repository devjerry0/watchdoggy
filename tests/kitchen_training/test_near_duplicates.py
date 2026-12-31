"""Training and the Pi's clean-up must call the same photos duplicates: the
rule lives in two places because the cloud container has no doggy package."""
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from doggy.reaction import dataset_duplicates as pi  # noqa: E402

# The package also exports a function called build.
build = importlib.import_module("kitchen_training.build")


def _pictures(count):
    """Drawn scenes that repeat with noise, a light change or a patch, so
    both answers come up often and many land near the limits."""
    rng = np.random.default_rng(3)
    scenes = [cv2.resize(rng.integers(40, 215, (6, 8), dtype=np.uint8), (640, 480),
                         interpolation=cv2.INTER_CUBIC).astype(int) for _ in range(6)]
    for _ in range(count):
        picture = scenes[rng.integers(len(scenes))] + rng.integers(-5, 6, (480, 640))
        y, x = rng.integers(0, 400), rng.integers(0, 560)
        picture[y:y + 60, x:x + 60] += rng.integers(-40, 41)
        yield np.clip(picture + rng.integers(-8, 9), 0, 255).astype(np.uint8), rng.choice(["dog", "person", "empty"])


def test_the_pi_and_training_agree(tmp_path):
    count, on_pi, in_training = 400, [], []
    kept = build.KeptFrames(count)
    with open(tmp_path / "prints", "a+b", buffering=0) as file:
        pi_kept = pi._Kept(file, count)
        for n, (picture, label) in enumerate(_pictures(count)):
            photo = tmp_path / f"sample_{1000 + n}.jpg"
            cv2.imwrite(str(photo), picture)
            mine, code = pi._fingerprint(photo), pi._CODES[label]
            on_pi.append(pi_kept.repeated_by(mine, code) is not None)
            if not on_pi[-1]:
                pi_kept.add(mine, code)
            frame = build.fingerprint(cv2.imread(str(photo)))
            in_training.append(kept.has_twin(frame, label))
            if not in_training[-1]:
                kept.add(frame, label)
    assert on_pi == in_training
    assert 100 < sum(on_pi) < 300              # both answers were tested
    assert (build.DEDUP_HAMMING_FLOOR, build.MAX_BLOCK_CHANGE, build.LOOK_BACK, build._THUMB) == \
        (pi.DEDUP_HAMMING_FLOOR, pi.MAX_BLOCK_CHANGE, pi.LOOK_BACK, pi._THUMB)


def _build(tmp_path, monkeypatch, samples):
    monkeypatch.setattr(build, "labeled_sidecars", lambda include_auto: [(s, v, m) for s, v, m, _ in samples])
    monkeypatch.setattr(build, "prelabel", lambda stems: {s: {"dogs": [[9, 9, 90, 90]], "people": [], "shape": [480, 640]} for s in stems})
    pictures = {s: cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for s, _, _, p in samples}
    monkeypatch.setattr(build, "read_frames", lambda stems: ((s, b"jpg", pictures[s]) for s in stems))
    stats = build.build(tmp_path)
    return {s: split for s, *_ in samples for split in ("train", "val")
            if (tmp_path / f"dataset/images/{split}/{s}.jpg").exists()}, stats


def test_the_build_drops_repeats_but_no_hand_label_and_no_exam_frame(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    scene, other = (cv2.resize(rng.integers(40, 215, (6, 8), dtype=np.uint8), (640, 480)) for _ in range(2))
    hand = [s for s in (f"sample_{n}" for n in range(1000, 1100)) if build.split_for(s) == "train"][:2]
    exam = [s for s in (f"sample_{n}" for n in range(1000, 1100)) if build.split_for(s) == "val"][:2]
    auto = {"auto_label": {"verdict": "dog"}}
    samples = [("sample_1", "dog", auto, scene), ("sample_2", "empty", {}, scene),
               ("sample_3", "dog", auto, other), ("sample_4", "dog", auto, other)]
    samples += [(s, "dog", {"human_label": "dog"}, scene) for s in hand + exam]
    placed, stats = _build(tmp_path, monkeypatch, samples)
    assert placed == {**dict.fromkeys(hand, "train"), **dict.fromkeys(exam, "val"),
                      "sample_2": "train", "sample_3": "train"}
    assert stats["dedup_dropped"] == 2
