"""EventStore CRUD/persistence: add, list, load (incl. malformed/old-schema
lines and wall_time backfill), delete, clear, and attach_* mutations."""
import itertools
import json
import random
import threading
import time

from doggy.events.store import EventStore

from tests.events.conftest import _img


def test_add_writes_jpeg_and_jsonl(tmp_path):
    s = EventStore(tmp_path, max_events=10, max_age_days=0)
    r = s.add(_img(), confidence=0.8, latency_s=1.5, wall_time=1000.0, mono_ts=5.0)
    assert (tmp_path / r.thumb).is_file()
    lines = (tmp_path / "events.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["confidence"] == 0.8
    assert r.latency_s == 1.5 and r.wall_time == 1000.0 and r.id


def test_list_is_recent_first(tmp_path):
    s = EventStore(tmp_path, max_events=10, max_age_days=0)
    a = s.add(_img(), 0.5, None, 1.0, 1.0)
    b = s.add(_img(), 0.6, None, 2.0, 2.0)
    assert [e.id for e in s.list()] == [b.id, a.id]


def test_loads_existing_and_old_schema(tmp_path):
    # old line missing id/wall_time/latency_s/clip must still load
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"ts": 3.0, "confidence": 0.7, "thumb": "old.jpg"}) + "\n")
    s = EventStore(tmp_path, max_events=10, max_age_days=0)
    e = s.list()[0]
    assert e.thumb == "old.jpg" and e.wall_time is None and e.latency_s is None
    assert e.id == "old"  # stem of thumb


def test_load_skips_malformed_lines(tmp_path):
    # A torn/truncated line (abrupt power loss on the SD card) or a line missing
    # required keys must not sink the whole history: valid events still load.
    good_a = json.dumps({"id": "fire_1", "ts": 1.0, "confidence": 0.5, "thumb": "fire_1.jpg"})
    good_b = json.dumps({"id": "fire_2", "ts": 2.0, "confidence": 0.6, "thumb": "fire_2.jpg"})
    (tmp_path / "events.jsonl").write_text(
        good_a + "\n"
        + "{not json\n"                                  # torn/garbage line
        + json.dumps({"ts": 3.0, "confidence": 0.7}) + "\n"  # missing "thumb"
        + "\n"                                            # blank line
        + good_b + "\n")
    s = EventStore(tmp_path, max_events=10, max_age_days=0)
    events = s.list()  # most-recent-first
    assert [e.id for e in events] == ["fire_2", "fire_1"]
    assert len(events) == 2


def test_delete_removes_record_and_file(tmp_path):
    s = EventStore(tmp_path, 10, 0)
    r = s.add(_img(), 0.5, None, 1.0, 1.0)
    assert s.delete(r.id) is True
    assert s.list() == [] and not (tmp_path / r.thumb).exists()
    assert s.delete("nope") is False


def test_clear_removes_all(tmp_path):
    s = EventStore(tmp_path, 10, 0)
    a = s.add(_img(), 0.5, None, 1.0, 1.0)
    b = s.add(_img(), 0.5, None, 2.0, 2.0)
    thumbs = [tmp_path / a.thumb, tmp_path / b.thumb]
    assert all(p.exists() for p in thumbs)
    s.clear()
    assert s.list() == []
    assert (tmp_path / "events.jsonl").read_text() == ""
    assert not any(p.exists() for p in thumbs)  # thumbnails removed from disk


def test_attach_clip_sets_and_persists(tmp_path):
    s = EventStore(tmp_path, 10, 0)
    r = s.add(_img(), 0.5, None, 1.0, 1.0)
    s.attach_clip(r.id, "clip.mp4")
    assert s.list()[0].clip == "clip.mp4"
    # A fresh store on the same dir must reload the clip from events.jsonl.
    reloaded = EventStore(tmp_path, 10, 0)
    assert reloaded.list()[0].clip == "clip.mp4"
    # Unknown id is a silent no-op: no raise, nothing changes.
    s.attach_clip("nope", "x.mp4")
    assert [e.clip for e in s.list()] == ["clip.mp4"]


def test_attach_sound_outcome_and_strikes_persist(tmp_path):
    s = EventStore(tmp_path, 100, 0)
    r = s.add(_img(), 0.9, 1.0, 1000.0, 1.0)
    s.attach_sound(r.id, "chirp.wav")
    s.bump_strikes(r.id)
    s.attach_outcome(r.id, clear_seconds=3.5, taken=["sandwich"], wall_time=1010.0)
    reloaded = EventStore(tmp_path, 100, 0).list()[0]
    assert reloaded.sound == "chirp.wav"
    assert reloaded.strikes == 2
    assert reloaded.clear_seconds == 3.5
    assert reloaded.taken == ["sandwich"]
    assert reloaded.outcome_at == 1010.0


def test_old_jsonl_lines_load_with_outcome_defaults(tmp_path):
    line = {"id": "fire_1", "ts": 1.0, "wall_time": 1000.0, "confidence": 0.9,
            "latency_s": 1.0, "thumb": "fire_1.jpg", "clip": None}
    (tmp_path / "events.jsonl").write_text(json.dumps(line) + "\n")
    r = EventStore(tmp_path, 100, 0).list()[0]
    assert r.sound is None and r.clear_seconds is None
    assert r.strikes == 1 and r.taken == [] and r.outcome_at is None


def test_concurrent_add_and_delete_is_safe(tmp_path):
    # The pipeline thread (add/prune) and the web thread (list/delete/stats)
    # share one EventStore. Without locking, a delete during prune raises
    # "list changed size during iteration" and the jsonl tears. Hammer it from
    # several threads and assert nothing blew up and the store stayed consistent.
    s = EventStore(tmp_path, max_events=50, max_age_days=30)
    base = time.time()
    counter = itertools.count()  # next() is atomic in CPython -> unique ids
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(400):
                roll = random.random()
                if roll < 0.5:
                    n = next(counter)
                    # wall_time near "now" so age-pruning doesn't nuke everything;
                    # unique n keeps event ids (and thumb files) distinct.
                    s.add(_img(), 0.5, 1.0, base + n, float(n))
                elif roll < 0.7:
                    ids = [e.id for e in s.list()]
                    if ids:
                        s.delete(random.choice(ids))
                elif roll < 0.85:
                    s.list()
                else:
                    s.stats()
        except BaseException as exc:  # noqa: BLE001 - report, don't crash the thread
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"threads raised: {errors!r}"
    # Internal consistency: memory, jsonl, and thumbnail files all agree.
    listed = s.list()
    lines = [ln for ln in (tmp_path / "events.jsonl").read_text().splitlines() if ln.strip()]
    assert len(listed) == len(lines)
    for e in listed:
        assert (tmp_path / e.thumb).is_file()


def test_backfills_wall_time_from_thumb_mtime(tmp_path):
    import os
    (tmp_path / "fire_5.jpg").write_bytes(b"\xff\xd8\xff")
    mtime = 1_700_000_000.0
    os.utime(tmp_path / "fire_5.jpg", (mtime, mtime))
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"ts": 5.0, "confidence": 0.7, "thumb": "fire_5.jpg"}) + "\n")
    e = EventStore(tmp_path, 100, 0).list()[0]
    assert e.wall_time == mtime                       # backfilled from jpg mtime
    persisted = json.loads((tmp_path / "events.jsonl").read_text().strip())
    assert persisted["wall_time"] == mtime            # and persisted to disk


def test_no_backfill_when_thumb_missing(tmp_path):
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"ts": 5.0, "confidence": 0.7, "thumb": "gone.jpg"}) + "\n")
    assert EventStore(tmp_path, 100, 0).list()[0].wall_time is None


def test_a_visit_marked_not_a_dog_leaves_the_numbers_and_survives_a_reload(tmp_path):
    now = time.time()
    store = EventStore(tmp_path, 100, 0)
    ids = [store.add(_img(), 0.8, 1.0, now + i, float(i)).id
           for i in range(3)]
    for i in ids:
        store.attach_sound(i, "a.wav")
    store.set_not_dog(ids[0], True)
    store = EventStore(tmp_path, 100, 0)
    assert store.get(ids[0]).not_dog is True
    assert store.stats()["this_week"] == 2
    assert store.lab_stats()["sounds"][0]["plays"] == 2
    store.set_not_dog(ids[0], False)
    assert store.stats()["this_week"] == 3


def test_revision_moves_with_every_change(tmp_path):
    store = EventStore(tmp_path, 100, 0)
    seen = [store.revision]
    r = store.add(_img(), 0.8, 1.0, 1000.0, 1.0)
    seen.append(store.revision)
    for change in (lambda: store.attach_clip(r.id, "c.webp"),
                   lambda: store.attach_outcome(r.id, 1.0, [], 1002.0),
                   lambda: store.set_not_dog(r.id, True),
                   lambda: store.delete(r.id)):
        change()
        seen.append(store.revision)
    assert seen == sorted(set(seen))


def test_new_limits_apply_at_the_next_visit(tmp_path):
    store = EventStore(tmp_path, 100, 0)
    for i in range(4):
        store.add(_img(), 0.8, 1.0, 1000.0 + i, float(i))
    store.set_retention(2, 0, 10)
    assert len(store.list()) == 4
    store.add(_img(), 0.8, 1.0, 1010.0, 10.0)
    assert len(store.list()) == 2
