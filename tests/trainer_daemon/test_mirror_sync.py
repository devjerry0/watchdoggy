"""Deleting cloud copies, against a volume in memory."""
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import mirror_sync  # noqa: E402


class FakeVolume:
    def __init__(self):
        self.files, self.broken, self.together = set(), set(), threading.Barrier(mirror_sync.DELETE_WORKERS)
        self.meet = False

    def batch_upload(self, force=False):
        volume = self

        class Up:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def put_file(self, local, remote):
                open(local, "rb").close()
                volume.files.add(remote)
        return Up()

    def remove_file(self, path):
        if self.meet:
            self.together.wait(10)      # passes only if this many run at once
        if path in self.broken:
            raise ConnectionError("try again")
        if path not in self.files:
            raise FileNotFoundError(path)
        self.files.remove(path)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(mirror_sync, "CHUNK_RETRY_WAIT_S", 0)
    for i in range(80):
        (tmp_path / f"sample_17900000{i:05d}.jpg").write_bytes(b"x")
    return tmp_path


def _photos(volume):
    return {f for f in volume.files if f.endswith(".jpg")}


def test_many_cloud_copies_are_deleted_at_once(folder):
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 80
    gone = sorted(folder.glob("*.jpg"))[:2 * mirror_sync.DELETE_WORKERS]
    for photo in gone:
        photo.unlink()
    volume.files.remove(mirror_sync.mirror_key(gone[0].name))   # already gone is fine
    volume.meet = True
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 80 - len(gone)
    listed = json.loads((folder / ".upload-manifest.json").read_text())
    assert not {photo.name for photo in gone} & listed.keys()   # none is tried again


def test_a_long_list_is_deleted_in_slices(folder, monkeypatch):
    monkeypatch.setattr(mirror_sync, "DELETE_SLICE", 7)
    handed, pool = [], mirror_sync.ThreadPoolExecutor

    class Pool(pool):
        def map(self, do, names):
            handed.append(len(names))
            return super().map(do, names)
    monkeypatch.setattr(mirror_sync, "ThreadPoolExecutor", Pool)
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    gone = sorted(folder.glob("*.jpg"))[:40]
    for photo in gone:
        photo.unlink()
    volume.broken = {mirror_sync.mirror_key(gone[i].name) for i in (3, 20)}
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 42 and volume.broken <= volume.files
    assert max(handed) == 7


def test_a_copy_that_could_not_be_deleted_is_tried_again_next_time(folder):
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    photo = next(folder.glob("*.jpg"))
    photo.unlink()
    volume.broken = {mirror_sync.mirror_key(photo.name)}
    mirror_sync.sync_mirror(volume, folder)
    assert volume.broken <= volume.files
    assert photo.name in json.loads((folder / ".upload-manifest.json").read_text())
    volume.broken = set()
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 79


def test_a_photo_removed_during_the_upload_does_not_stop_it(folder, monkeypatch):
    chunks = mirror_sync.upload_chunks

    def remove_one_first(names, sizes):
        (folder / names[0]).unlink()
        return chunks(names, sizes)
    monkeypatch.setattr(mirror_sync, "upload_chunks", remove_one_first)
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 79


def test_a_photo_removed_during_the_listing_does_not_stop_the_sync(folder, monkeypatch):
    is_file, victim = Path.is_file, sorted(folder.glob("*.jpg"))[0]

    def then_it_goes(path):
        found = is_file(path)
        if path == victim and found:
            path.unlink()
        return found
    monkeypatch.setattr(Path, "is_file", then_it_goes)
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 79


def test_a_power_cut_while_the_list_is_saved_keeps_the_old_list(folder, monkeypatch):
    volume = FakeVolume()
    mirror_sync.sync_mirror(volume, folder)
    for photo in sorted(folder.glob("*.jpg"))[:5]:
        photo.unlink()
    write = Path.write_text

    def cut(path, text, *a, **k):
        if "manifest" in path.name:
            write(path, "")
            raise KeyboardInterrupt
        return write(path, text, *a, **k)
    monkeypatch.setattr(Path, "write_text", cut)
    with pytest.raises(KeyboardInterrupt):
        mirror_sync.sync_mirror(volume, folder)
    monkeypatch.setattr(Path, "write_text", write)
    volume.files.add(mirror_sync.mirror_key("sample_1790000000000.jpg"))  # not deleted yet
    mirror_sync.sync_mirror(volume, folder)
    assert len(_photos(volume)) == 75
