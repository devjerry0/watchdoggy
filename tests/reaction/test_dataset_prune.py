"""The photo clean-up: which photos go, which stay, and who waits for whom."""
import json
import logging
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from doggy.reaction import dataset_prune
from doggy.reaction.dataset_prune import KEEP_FREE_BYTES, prune
from doggy.web.routers.dataset.sidecars import apply_autolabel, editing
from doggy.web.sidecar_index import SidecarIndex

END = "sample_9"  # newer than every photo here
JPG = 1000


def _add(d, n, **meta):
    (d / f"sample_{n}.jpg").write_bytes(b"x" * JPG)
    (d / f"sample_{n}.json").write_text(json.dumps({"reasons": ["periodic"], **meta}))


def _left(d):
    assert {p.stem for p in d.glob("*.jpg")} >= {p.stem for p in d.glob("*.json")}
    return [int(p.stem.removeprefix("sample_")) for p in sorted(d.glob("*.jpg"))]


@pytest.fixture(autouse=True)
def card(monkeypatch):
    """A card with plenty of room; a test sets .free to change that."""
    card = SimpleNamespace(free=10 * KEEP_FREE_BYTES)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: card)
    return card


def test_oldest_unlabeled_go_first_until_under_the_cap(tmp_path):
    for n in range(100, 108):
        _add(tmp_path, n, **({"human_label": "dog"} if n == 100 else
                             {"auto_label": {"verdict": "empty"}} if n == 102 else {}))
    index = SidecarIndex(tmp_path)
    total = index.sample_bytes()
    prune(tmp_path, total - 2 * JPG, index, END)
    assert _left(tmp_path) == [100, 102, 104, 105, 106, 107]  # 101 and 103 went


def test_only_photos_about_to_go_are_opened(tmp_path, monkeypatch):
    for n in range(100, 150):
        _add(tmp_path, n, **({} if n in (120, 130) else {"human_label": "dog"}))
    index = SidecarIndex(tmp_path)
    index.snapshot()
    opened, read = [], Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path: opened.append(path.stem) or read(path))
    prune(tmp_path, 1, index, END)
    assert opened == ["sample_120", "sample_130"]
    assert len(_left(tmp_path)) == 48


def test_a_label_that_arrives_after_the_listing_saves_the_photo(tmp_path, monkeypatch):
    for n in (100, 101, 102):
        _add(tmp_path, n)
    index = SidecarIndex(tmp_path)
    listed = index.sizes

    def label_after_listing():
        index.snapshot()
        sizes = listed()
        with editing(tmp_path / "sample_101.json", index) as meta:
            apply_autolabel(meta, "dog", 1.0)
        return sizes

    monkeypatch.setattr(index, "sizes", label_after_listing)
    prune(tmp_path, 1, index, END)
    assert _left(tmp_path) == [101]


def test_a_photo_that_is_getting_its_label_waits_for_it(tmp_path):
    _add(tmp_path, 100)
    index = SidecarIndex(tmp_path)
    index.snapshot()
    cleaning = threading.Thread(target=prune, args=(tmp_path, 1, index, END))
    with editing(tmp_path / "sample_100.json", index) as meta:
        cleaning.start()
        cleaning.join(0.2)  # long enough to delete it, were it not waiting
        meta["human_label"] = "dog"
    cleaning.join()
    assert _left(tmp_path) == [100]


def test_a_label_does_not_wait_for_the_whole_clean_up(tmp_path, monkeypatch):
    for n in range(100, 400):
        _add(tmp_path, n)
    index, delete, gone, waited = SidecarIndex(tmp_path), dataset_prune.delete_sample, [], []
    index.snapshot()

    def slowly(image):
        time.sleep(0.002)
        gone.append(image)
        return delete(image)
    monkeypatch.setattr(dataset_prune, "delete_sample", slowly)
    cleaning = threading.Thread(target=prune, args=(tmp_path, 1, index, END))
    cleaning.start()
    for _ in range(15):
        time.sleep(0.01)
        before = len(gone)
        with dataset_prune.sidecar_writes:
            waited.append(len(gone) - before)
    assert cleaning.is_alive()
    cleaning.join()
    assert sorted(waited)[7] <= 1             # photos deleted while a label waits


def test_unreadable_sidecar_keeps_its_photo_and_a_missing_one_does_not(tmp_path):
    for n in (100, 101, 102, 103):
        _add(tmp_path, n)
    (tmp_path / "sample_100.json").write_text("")            # power cut mid-write
    (tmp_path / "sample_101.json").write_text('{"human_la')
    (tmp_path / "sample_102.json").unlink()                   # never had one
    prune(tmp_path, 1, SidecarIndex(tmp_path), END)
    assert _left(tmp_path) == [100, 101]


def test_a_photo_newer_than_the_clean_up_stays(tmp_path):
    _add(tmp_path, 100)
    _add(tmp_path, 101)
    (tmp_path / "sample_102.jpg").write_bytes(b"x")  # its sidecar is on the way
    prune(tmp_path, 1, SidecarIndex(tmp_path), "sample_101")
    assert _left(tmp_path) == [101, 102]


def test_a_full_card_lowers_the_limit(tmp_path, card, caplog):
    for n in range(100, 104):
        _add(tmp_path, n, **({"human_label": "dog"} if n > 101 else {}))
    index = SidecarIndex(tmp_path)
    card.free = KEEP_FREE_BYTES
    prune(tmp_path, 10**9, index, END)
    assert len(_left(tmp_path)) == 4                 # exactly enough room
    card.free = KEEP_FREE_BYTES - JPG
    prune(tmp_path, 10**9, index, END)
    assert _left(tmp_path) == [101, 102, 103]        # one photo makes up for it
    assert not caplog.records
    card.free = 0
    prune(tmp_path, 10**9, index, END)
    assert _left(tmp_path) == [102, 103]             # labels stay, card or no card
    assert "2 labeled frames" in caplog.text and "left free" in caplog.text


def test_labels_over_the_cap_stay_and_the_log_names_the_cap(tmp_path, caplog):
    _add(tmp_path, 100, human_label="dog")
    with caplog.at_level(logging.WARNING):
        prune(tmp_path, 1, SidecarIndex(tmp_path), END)
    assert _left(tmp_path) == [100]
    assert "DOGGY_DATASET_CAP_BYTES" in caplog.text and "left free" not in caplog.text


def test_a_power_cut_during_a_deletion_leaves_no_label_without_its_photo(tmp_path, monkeypatch):
    _add(tmp_path, 100)
    unlink, gone = type(tmp_path).unlink, []

    def cut(path, *a, **k):
        if gone:
            raise KeyboardInterrupt
        gone.append(path.name)
        unlink(path, *a, **k)
    monkeypatch.setattr(type(tmp_path), "unlink", cut)
    with pytest.raises(KeyboardInterrupt):
        dataset_prune.delete_sample(tmp_path / "sample_100.jpg")
    monkeypatch.undo()
    assert gone == ["sample_100.json"]
    prune(tmp_path, 1, SidecarIndex(tmp_path), END)
    assert _left(tmp_path) == []               # the limit still finds it
