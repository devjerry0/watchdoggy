"""Near-duplicate removal, on drawn pictures."""
import json
import logging

import cv2
import numpy as np
import pytest

from doggy.reaction import dataset_duplicates as duplicates
from doggy.reaction import dataset_prune
from doggy.reaction.capture_policy import DEDUP_HAMMING_FLOOR, dhash_gray, hamming
from doggy.reaction.dataset_duplicates import FINGERPRINTS, remove_duplicates
from doggy.web.routers.dataset.sidecars import editing
from doggy.web.sidecar_index import SidecarIndex

END = "sample_9"  # newer than every photo here


@pytest.fixture(autouse=True)
def no_rests(monkeypatch):
    monkeypatch.setattr(duplicates, "PACE_SECONDS", 0)


def _scene(seed=0):
    """A smooth 640x480 picture; another seed is another scene."""
    rough = np.random.default_rng(seed).integers(40, 215, (6, 8), dtype=np.uint8)
    return cv2.resize(rough, (640, 480), interpolation=cv2.INTER_CUBIC)


def _noisy(picture, seed):
    noise = np.random.default_rng(seed).integers(-6, 7, picture.shape)
    return np.clip(picture.astype(int) + noise, 0, 255).astype(np.uint8)


def _with_dog(picture):
    picture = picture.copy()
    y, x = 300, 400
    picture[y:y + 40, x:x + 60] = np.where(picture[y:y + 40, x:x + 60] > 127, 60, 190)
    return picture


def _add(d, n, picture, label="empty", **meta):
    cv2.imwrite(str(d / f"sample_{n}.jpg"), picture)
    if label:
        meta["auto_label"] = {"verdict": label}
    (d / f"sample_{n}.json").write_text(json.dumps({"reasons": ["periodic"], **meta}))


def _left(d):
    left = sorted(p.stem for p in d.glob("sample_*.jpg"))
    assert left == sorted(p.stem for p in d.glob("sample_*.json"))
    return [int(stem.removeprefix("sample_")) for stem in left]


def _run(d):
    remove_duplicates(d, SidecarIndex(d), END)


def test_the_oldest_of_a_scene_stays_and_the_repeats_go(tmp_path, caplog):
    for n in range(100, 105):
        _add(tmp_path, n, _noisy(_scene(), n))
    _add(tmp_path, 105, _scene(1))
    with caplog.at_level(logging.INFO):
        _run(tmp_path)
    assert _left(tmp_path) == [100, 105]
    assert "removed 4 duplicate photos" in caplog.text
    _run(tmp_path)                          # the last copy is never a duplicate
    assert _left(tmp_path) == [100, 105]


def test_a_dog_sized_change_is_kept_although_the_hash_matches(tmp_path):
    empty, dog = _scene(), _with_dog(_scene())
    assert hamming(dhash_gray(empty), dhash_gray(dog)) < DEDUP_HAMMING_FLOOR
    _add(tmp_path, 100, empty)
    _add(tmp_path, 101, dog)
    _run(tmp_path)
    assert _left(tmp_path) == [100, 101]


@pytest.mark.parametrize("other", [
    {"label": "person"},                       # another label
    {"label": None},                           # nobody judged it
    {"human_label": "empty"},
    {"disputed": {"model_says": "dog"}},
    {"reasons": ["fire"]},
    {"reasons": ["fire_context"]},
    {"reasons": ["user_marked_fp"]},
])
def test_photos_that_are_never_removed(tmp_path, other):
    _add(tmp_path, 100, _scene())
    _add(tmp_path, 101, _scene(), **other)
    _run(tmp_path)
    assert _left(tmp_path) == [100, 101]


def test_only_an_older_photo_makes_another_one_a_repeat(tmp_path):
    _add(tmp_path, 101, _scene(), human_label="empty")
    _run(tmp_path)                             # the newer one has its record first
    _add(tmp_path, 100, _scene())
    _run(tmp_path)
    assert _left(tmp_path) == [100, 101]


def test_a_photo_that_may_still_get_its_label_is_not_looked_at(tmp_path):
    _add(tmp_path, 100, _scene())
    _add(tmp_path, 101, _scene())
    remove_duplicates(tmp_path, SidecarIndex(tmp_path), "sample_101")
    assert _left(tmp_path) == [100, 101]


def test_no_label_can_be_saved_between_the_last_look_and_the_deletion(tmp_path, monkeypatch):
    _add(tmp_path, 100, _scene())
    _add(tmp_path, 101, _scene())
    held = []
    for name in ("_still_repeats", "delete_sample"):
        def step(*args, real=getattr(duplicates, name)):
            held.append(dataset_prune.sidecar_writes.locked())
            return real(*args)
        monkeypatch.setattr(duplicates, name, step)
    _run(tmp_path)
    assert held == [True, True] and not dataset_prune.sidecar_writes.locked()


def test_a_full_card_still_loses_the_repeats_already_found(tmp_path, monkeypatch):
    for n in (100, 101, 102):
        _add(tmp_path, n, _scene())
    _add(tmp_path, 103, _scene(1))
    add = duplicates._Kept.add

    def full(self, photo, code):
        if self.count:
            raise OSError("the card is full")
        add(self, photo, code)
    monkeypatch.setattr(duplicates._Kept, "add", full)
    with pytest.raises(OSError):
        _run(tmp_path)
    assert _left(tmp_path) == [100, 103]


def test_a_photo_a_person_judged_can_be_the_one_that_stays(tmp_path):
    _add(tmp_path, 100, _scene(), label=None, human_label="empty")
    _add(tmp_path, 101, _scene())
    _run(tmp_path)
    assert _left(tmp_path) == [100]


@pytest.mark.parametrize("change", [
    lambda d, index: _edit(d, index, 101, human_label="empty"),
    lambda d, index: _edit(d, index, 101, auto_label={"verdict": "dog"}),
    lambda d, index: _edit(d, index, 100, human_label="dog"),
    lambda d, index: (d / "sample_101.json").write_text(""),
    lambda d, index: (d / "sample_100.jpg").unlink(),
], ids=["a person judged it", "new automatic label", "the kept one changed", "unreadable", "the kept one is gone"])
def test_a_change_between_marking_and_deleting_saves_the_photo(tmp_path, monkeypatch, change):
    _add(tmp_path, 100, _scene())
    _add(tmp_path, 101, _scene())
    index, delete = SidecarIndex(tmp_path), duplicates._delete

    def change_first(found):
        assert [photo.stem for photo, _, _ in found] == ["sample_101"]
        change(tmp_path, index)
        return delete(found)
    monkeypatch.setattr(duplicates, "_delete", change_first)
    remove_duplicates(tmp_path, index, END)
    assert (tmp_path / "sample_101.jpg").exists()


@pytest.mark.parametrize("spoil", [
    lambda d: (d / "sample_100.jpg").write_bytes(b""),
    lambda d: cv2.imwrite(str(d / "sample_100.jpg"), _scene(1)),
], ids=["the kept photo is empty", "its record is wrong"])
def test_a_record_alone_never_removes_a_photo(tmp_path, spoil):
    _add(tmp_path, 100, _scene())
    _run(tmp_path)
    spoil(tmp_path)                            # what a power cut can leave
    _add(tmp_path, 101, _scene())
    _add(tmp_path, 102, _scene())
    _run(tmp_path)
    assert _left(tmp_path) == [100, 101]       # and 101 is the new one to keep


def _edit(d, index, n, **meta):
    with editing(d / f"sample_{n}.json", index) as old:
        old.update(meta)


def test_a_restart_midway_goes_on_and_looks_at_each_photo_once(tmp_path, monkeypatch):
    for n in range(100, 110):
        _add(tmp_path, n, _scene(n % 5))       # 100-104 are new scenes, 105-109 repeat them
    looked, look = [], duplicates._fingerprint

    def stop_at_104(photo):
        if photo.stem == "sample_104" and "sample_104" not in looked:
            looked.append(photo.stem)
            raise KeyboardInterrupt
        looked.append(photo.stem)
        return look(photo)
    monkeypatch.setattr(duplicates, "_fingerprint", stop_at_104)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path)
    with open(tmp_path / FINGERPRINTS, "ab") as file:
        file.write(b"half a record")           # the power went during a write
    looked[:] = ["sample_104"]
    _run(tmp_path)
    assert _left(tmp_path) == [100, 101, 102, 103, 104]
    repeats = [stem for n in range(105, 110) for stem in (f"sample_{n}", f"sample_{n - 5}")]
    assert looked[1:] == ["sample_104", *repeats]  # each repeat with the one that stays
    looked[:] = ["sample_104"]
    _run(tmp_path)
    assert looked == ["sample_104"]            # nothing is decoded twice


def test_the_limit_holds_when_the_duplicates_fail(tmp_path, monkeypatch):
    from doggy.core.config import TunableSettings
    from doggy.core.runtime import RuntimeSettings
    from doggy.reaction import dataset as ds
    ran = []

    def fail(*a):
        ran.append("duplicates")
        raise OSError("the card is full")
    monkeypatch.setattr(ds, "remove_duplicates", fail)
    monkeypatch.setattr(ds, "prune", lambda *a: ran.append("limit"))
    capture = ds.DatasetCapture(tmp_path, 1, RuntimeSettings(TunableSettings()), SidecarIndex(tmp_path))
    capture._prune(END)
    assert ran == ["duplicates", "limit"]
