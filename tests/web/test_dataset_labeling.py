import json

import numpy as np
import pytest

from .conftest import _dataset_client as _client
from .conftest import _seed_sample


def test_stats_empty(tmp_path):
    c, _, _ = _client(tmp_path)
    body = c.get("/api/dataset").json()
    assert body["samples"] == 0 and body["by_reason"] == {}


@pytest.mark.parametrize("total, room", [(32 * 10**9, 5000), (8000, None)], ids=["full card", "small share"])
def test_the_room_shown_is_the_limit_that_applies(tmp_path, monkeypatch, total, room):
    from types import SimpleNamespace
    from doggy.reaction import dataset_prune
    c, _, dataset_dir = _client(tmp_path)
    _seed_sample(dataset_dir, "sample_1", ["periodic"], 1.0)
    free = dataset_prune.KEEP_FREE_BYTES + 5000
    monkeypatch.setattr(dataset_prune.shutil, "disk_usage", lambda path: SimpleNamespace(total=total, free=free))
    body = c.get("/api/dataset").json()
    assert body["cap_bytes"] == (body["bytes"] + room if room else total // 2)


def test_mark_event_as_false_positive(tmp_path):
    c, store, dataset_dir = _client(tmp_path)
    r = store.add(np.zeros((8, 8, 3), np.uint8), 0.9, 1.0, 1_700_000_000.0, 1.0)
    assert c.post(f"/api/dataset/mark/{r.id}").json() == {"ok": True}
    sides = list(dataset_dir.glob("sample_*.json"))
    assert len(sides) == 1
    side = json.loads(sides[0].read_text())
    assert side["reasons"] == ["user_marked_fp"]
    assert side["event_id"] == r.id
    assert sides[0].with_suffix(".jpg").is_file()
    # And it shows up in stats.
    assert c.get("/api/dataset").json()["by_reason"]["user_marked_fp"] == 1


def test_mark_unknown_event_404(tmp_path):
    c, _, _ = _client(tmp_path)
    assert c.post("/api/dataset/mark/nope").status_code == 404


def test_mark_traversal_guarded(tmp_path):
    c, _, _ = _client(tmp_path)
    assert c.post("/api/dataset/mark/..%2F..%2Fetc").status_code == 404


def test_clear_removes_samples(tmp_path):
    c, store, dataset_dir = _client(tmp_path)
    r = store.add(np.zeros((8, 8, 3), np.uint8), 0.9, 1.0, 1_700_000_000.0, 1.0)
    c.post(f"/api/dataset/mark/{r.id}")
    assert c.post("/api/dataset/clear").json() == {"ok": True}
    assert list(dataset_dir.glob("sample_*")) == []


def test_next_serves_highest_signal_first_and_skips_labeled(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["periodic"], 100)
    _seed_sample(ddir, "sample_2", ["fire"], 50)          # older but higher signal
    _seed_sample(ddir, "sample_3", ["fire"], 60, label="dog")  # already labeled
    d = c.get("/api/dataset/next").json()
    assert d["remaining"] == 2 and d["labeled"] == 1
    assert d["sample"]["name"] == "sample_2"
    assert d["sample"]["image"] == "/dataset/sample_2.jpg"
    assert d["sample"]["detections"]["targets"][0]["label"] == "dog"


def test_label_writes_sidecar_and_next_advances(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    assert c.post("/api/dataset/label",
                  json={"name": "sample_1", "verdict": "no_dog"}).json()["ok"] is True
    meta = json.loads((ddir / "sample_1.json").read_text())
    assert meta["human_label"] == "no_dog" and "labeled_at" in meta
    d = c.get("/api/dataset/next").json()
    assert d["sample"] is None and d["labeled"] == 1


def test_label_rejects_bad_verdict_and_unknown_name(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    assert c.post("/api/dataset/label",
                  json={"name": "sample_1", "verdict": "cat"}).status_code == 422
    assert c.post("/api/dataset/label",
                  json={"name": "nope", "verdict": "dog"}).status_code == 404


def test_dataset_image_served_and_guarded(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    assert c.get("/dataset/sample_1.jpg").status_code == 200
    assert c.get("/dataset/..%2Fevents%2Fx.jpg").status_code == 404
    assert c.get("/dataset/sample_1.json").status_code == 404  # jpgs only


def test_every_address_opens_the_app(tmp_path):
    c, _, _ = _client(tmp_path)
    for path in ("/", "/label", "/review?frame=sample_1", "/training", "/visits",
                 "/visits/fire_1", "/settings", "/settings/dogs"):
        r = c.get(path)
        assert r.status_code == 200 and "/static/js/app.js" in r.text, path
        assert r.headers["cache-control"] == "no-cache"


def test_the_page_brings_all_its_own_files(tmp_path):
    # The Pi has no internet, so a file the page asks for must be on it.
    import re
    c, _, _ = _client(tmp_path)
    todo, seen = ["/"], set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        r = c.get(path)
        assert r.status_code == 200, path
        if path.endswith((".woff2", ".txt")):
            continue
        assert "https://" not in r.text and "http://" not in r.text.replace(
            "http://www.w3.org/2000/svg", ""), path
        todo += re.findall(r"/static/[\w./-]+\.\w+", r.text)
        todo += [f"/static/js/{m}" for m in re.findall(r'from "\./([\w-]+\.js)"', r.text)]
    assert "/static/archivo-condensed-black.woff2" in seen
    assert c.get("/static/js/app.js").headers["content-type"].startswith("text/javascript")


def test_mark_fp_is_prelabeled_no_dog(tmp_path):
    import numpy as np
    c, store, ddir = _client(tmp_path)
    r = store.add(np.zeros((8, 8, 3), np.uint8), 0.9, 1.0, 1_700_000_000.0, 1.0)
    c.post(f"/api/dataset/mark/{r.id}")
    side = json.loads(next(iter(ddir.glob("sample_*.json"))).read_text())
    assert side["human_label"] == "no_dog"
    # And it never shows up in the review queue.
    assert c.get("/api/dataset/next").json()["sample"] is None


def test_rich_verdicts_person_and_empty(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    _seed_sample(ddir, "sample_2", ["periodic"], 90)
    assert c.post("/api/dataset/label",
                  json={"name": "sample_1", "verdict": "person"}).json()["ok"] is True
    assert c.post("/api/dataset/label",
                  json={"name": "sample_2", "verdict": "empty"}).json()["ok"] is True
    assert json.loads((ddir / "sample_1.json").read_text())["human_label"] == "person"
    assert json.loads((ddir / "sample_2.json").read_text())["human_label"] == "empty"
    assert c.get("/api/dataset/next").json()["sample"] is None


def test_dog_mixed_verdict_flags_frame_for_box_surgery(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    assert c.post("/api/dataset/label",
                  json={"name": "sample_1", "verdict": "dog_mixed"}).json()["ok"] is True
    assert json.loads((ddir / "sample_1.json").read_text())["human_label"] == "dog_mixed"


def test_labeled_listing_newest_first_with_verdicts(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    _seed_sample(ddir, "sample_2", ["fire"], 90)
    c.post("/api/dataset/label", json={"name": "sample_1", "verdict": "dog"})
    c.post("/api/dataset/label", json={"name": "sample_2", "verdict": "person"})
    d = c.get("/api/dataset/labeled").json()["labeled"]
    assert [r["name"] for r in d] == ["sample_2", "sample_1"]  # newest labeled first
    assert d[0]["verdict"] == "person" and d[1]["verdict"] == "dog"
    assert d[0]["image"] == "/dataset/sample_2.jpg"


def test_undo_returns_the_frame_to_the_queue(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    _, at = _answer(c, "sample_1", "dog")
    assert c.get("/api/dataset/next").json()["sample"] is None
    assert _answer(c, "sample_1", "undo", labeled_at=at)[0] == 200
    meta = json.loads((ddir / "sample_1.json").read_text())
    assert "human_label" not in meta and "labeled_at" not in meta
    assert c.get("/api/dataset/next").json()["sample"]["name"] == "sample_1"


def test_relabel_overwrites(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    c.post("/api/dataset/label", json={"name": "sample_1", "verdict": "dog"})
    c.post("/api/dataset/label", json={"name": "sample_1", "verdict": "person"})
    assert json.loads((ddir / "sample_1.json").read_text())["human_label"] == "person"


def _meta(ddir, stem):
    return json.loads((ddir / f"{stem}.json").read_text())


def _answer(c, stem, verdict, **more):
    r = c.post("/api/dataset/label", json={"name": stem, "verdict": verdict, **more})
    return r.status_code, r.json().get("labeled_at")


def test_undo_puts_back_the_auto_label_the_dispute_and_the_hand_boxes(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    before = {**_meta(ddir, "sample_1"),
              "auto_label": {"verdict": "dog"}, "disputed": {"model_says": "empty"},
              "human_boxes": [{"label": "dog", "box": [0, 0, 4, 4]}]}
    (ddir / "sample_1.json").write_text(json.dumps(before))
    _, at = _answer(c, "sample_1", "empty")
    assert "auto_label" not in _meta(ddir, "sample_1")
    assert _answer(c, "sample_1", "undo", labeled_at=at)[0] == 200
    assert _meta(ddir, "sample_1") == before
    # And it is off the queue again, because the auto-label is back.
    assert c.get("/api/dataset/frames").json()["counts"]["unlabeled"] == 0


def test_undo_walks_back_one_answer_at_a_time(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    first = _answer(c, "sample_1", "dog")[1]
    second = _answer(c, "sample_1", "person")[1]
    assert _answer(c, "sample_1", "undo", labeled_at=first)[0] == 409  # not the newest
    assert _meta(ddir, "sample_1")["human_label"] == "person"
    assert _answer(c, "sample_1", "undo", labeled_at=second)[0] == 200
    assert _meta(ddir, "sample_1")["human_label"] == "dog"
    assert _answer(c, "sample_1", "undo", labeled_at=first)[0] == 200
    assert "human_label" not in _meta(ddir, "sample_1")
    assert _answer(c, "sample_1", "undo")[0] == 409  # nothing left


def test_undo_keeps_machine_boxes_that_arrived_since(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    _, at = _answer(c, "sample_1", "dog")
    c.post("/api/dataset/prelabels", json={"name": "sample_1", "model": "x", "boxes": []})
    _answer(c, "sample_1", "undo", labeled_at=at)
    assert _meta(ddir, "sample_1")["prelabels"] == {"model": "x", "boxes": []}


def _visit(store):
    return store.add(np.zeros((8, 8, 3), np.uint8), 0.9, 1.0, 1_700_000_000.0, 1.0).id


def test_not_a_dog_answers_the_photo_already_kept_for_the_visit(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    meta = {**_meta(ddir, "sample_1"), "event_id": event,
            "human_boxes": [{"label": "dog", "box": [0, 0, 4, 4]}]}
    (ddir / "sample_1.json").write_text(json.dumps(meta))
    c.post(f"/api/dataset/mark/{event}")
    c.post(f"/api/dataset/mark/{event}")  # twice is the same as once
    assert [p.name for p in ddir.glob("*.json")] == ["sample_1.json"]
    marked = _meta(ddir, "sample_1")
    assert marked["human_label"] == "no_dog" and marked["reasons"] == ["user_marked_fp"]
    assert "human_boxes" not in marked  # boxes outrank the answer in training
    assert store.get(event).not_dog is True
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    back = _meta(ddir, "sample_1")
    assert back["human_label"] == "dog" and back["reasons"] == ["fire"]
    assert back["human_boxes"] == meta["human_boxes"]
    assert store.get(event).not_dog is False


def test_it_was_a_dog_relabels_the_copy_the_first_tap_made(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    for not_dog in (True, False, True, False):
        c.post(f"/api/dataset/mark/{event}", json={"not_dog": not_dog})
    (side,) = ddir.glob("*.json")
    meta = json.loads(side.read_text())
    assert meta["human_label"] == "dog" and meta["reasons"] == ["fire"]


def test_it_was_a_dog_is_the_newest_word_after_an_answer_on_the_label_page(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    c.post(f"/api/dataset/mark/{event}")
    (side,) = ddir.glob("*.json")
    _answer(c, side.stem, "person")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    meta = json.loads(side.read_text())
    assert meta["human_label"] == "dog" and meta["reasons"] == ["fire"]


def test_it_was_a_dog_clears_the_mark_after_a_second_not_a_dog(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    c.post(f"/api/dataset/mark/{event}")
    (side,) = ddir.glob("*.json")
    _answer(c, side.stem, "no_dog")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    meta = json.loads(side.read_text())
    assert meta["human_label"] == "dog" and meta["reasons"] == ["fire"]


def test_it_was_a_dog_does_not_bring_back_an_older_empty(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    (ddir / "sample_1.json").write_text(json.dumps(
        {**_meta(ddir, "sample_1"), "event_id": event}))
    _answer(c, "sample_1", "empty")
    c.post(f"/api/dataset/mark/{event}")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    assert _meta(ddir, "sample_1")["human_label"] == "dog"


def test_not_a_cat_says_nothing_about_dogs(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    c.post(f"/api/dataset/mark/{event}", json={"asked_dog": False})
    assert store.get(event).not_dog is True
    assert not list(ddir.glob("*.json"))
    # Marked while it watched for dogs, taken back while it watches for cats.
    c.post(f"/api/dataset/mark/{event}")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False, "asked_dog": False})
    (side,) = ddir.glob("*.json")
    meta = json.loads(side.read_text())
    assert meta["human_label"] == "no_dog" and meta["reasons"] == ["fire"]
    assert store.get(event).not_dog is False
    # And the other way round: "it was a dog" always reaches the photo.
    c.post(f"/api/dataset/mark/{event}", json={"asked_dog": False})
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    assert json.loads(side.read_text())["human_label"] == "dog"


def test_undo_on_the_label_page_cannot_bring_the_false_alarm_back(tmp_path):
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    c.post(f"/api/dataset/mark/{event}")
    (side,) = ddir.glob("*.json")
    _, at = _answer(c, side.stem, "dog")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    assert _answer(c, side.stem, "undo", labeled_at=at)[0] == 409
    assert json.loads(side.read_text())["human_label"] == "dog"
    assert store.get(event).not_dog is False
    # The same when "dog" came first, and when it now watches for cats.
    _, at = _answer(c, side.stem, "dog")
    c.post(f"/api/dataset/mark/{event}")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False})
    assert _answer(c, side.stem, "undo", labeled_at=at)[0] == 409
    c.post(f"/api/dataset/mark/{event}")
    _, at = _answer(c, side.stem, "person")
    c.post(f"/api/dataset/mark/{event}", json={"not_dog": False, "asked_dog": False})
    assert _answer(c, side.stem, "undo", labeled_at=at)[0] == 409
    meta = json.loads(side.read_text())
    assert meta["human_label"] == "person" and meta["reasons"] == ["fire"]


def test_taps_at_the_same_moment_keep_one_photo(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    c, store, ddir = _client(tmp_path)
    event = _visit(store)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda _: c.post(f"/api/dataset/mark/{event}"), range(6)))
    assert len(list(ddir.glob("*.json"))) == 1


def test_undo_keeps_a_dispute_that_came_after_the_answer(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    _, at = _answer(c, "sample_1", "empty")
    late = {**_meta(ddir, "sample_1"), "disputed": {"model_says": "dog"}}
    (ddir / "sample_1.json").write_text(json.dumps(late))
    _answer(c, "sample_1", "undo", labeled_at=at)
    meta = _meta(ddir, "sample_1")
    assert "human_label" not in meta and meta["disputed"] == {"model_says": "dog"}


def test_an_answer_says_which_lists_changed(tmp_path):
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    (ddir / "sample_1.json").write_text(json.dumps(
        {**_meta(ddir, "sample_1"), "detections": {}}))

    def moved(verdict, **more):
        before = c.get("/api/dataset/frames").json()["counts"]
        got = c.post("/api/dataset/label", json={
            "name": "sample_1", "verdict": verdict, **more}).json()["moved"]
        after = c.get("/api/dataset/frames").json()["counts"]
        assert got == {k: after[k] - before[k] for k in after if after[k] != before[k]}
        return got

    first = moved("dog")
    assert first["unlabeled"] == -1 and first["needs_boxes"] == 1
    assert "needs_boxes" not in moved("dog")  # still has no box
    assert moved("dog", boxes=[{"label": "dog", "box": [0, 0, 4, 4]}])["needs_boxes"] == -1
    assert moved("person")["dog"] == -1


def test_old_false_alarms_are_marked_once_the_index_is_read(tmp_path):
    from doggy.web.routers.dataset.sidecars import false_alarms
    _, store, ddir = _client(tmp_path)
    event = _visit(store)
    ddir.mkdir(parents=True, exist_ok=True)

    def photo(verdict):
        return [("sample_1", {"reasons": ["user_marked_fp"], "event_id": event,
                              "human_label": verdict})]

    store.restore_not_dog(false_alarms(photo("dog")))  # changed on the label page
    assert store.get(event).not_dog is False
    store.restore_not_dog(false_alarms(photo("no_dog")))
    assert store.get(event).not_dog is True
    store.set_not_dog(event, False)  # a tap while the photos were being read
    store.restore_not_dog(false_alarms(photo("no_dog")))
    assert store.get(event).not_dog is False


def test_counts_survive_two_overlapping_requests(tmp_path, monkeypatch):
    from doggy.web.routers.dataset import browse
    c, _, ddir = _client(tmp_path)
    _seed_sample(ddir, "sample_1", ["fire"], 100)
    real, inner = browse._chip_counts, []

    def slow(sidecars):  # a second request lands while the first still counts
        if not inner:
            inner.append(None)
            inner.append(c.get("/api/dataset/frames").json()["counts"])
        return real(sidecars)

    monkeypatch.setattr(browse, "_chip_counts", slow)
    assert c.get("/api/dataset/frames").json()["counts"]["all"] == 1
    assert inner[1]["all"] == 1
