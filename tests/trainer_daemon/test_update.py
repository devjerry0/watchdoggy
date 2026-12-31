"""What an open page is told while a software update installs."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from trainer_daemon import update  # noqa: E402

from doggy.web.jobqueue import UPDATE_LIMIT_S, update_progress  # noqa: E402


@pytest.fixture
def appliance(tmp_path, monkeypatch):
    """A device with a new release waiting. Returns what pages saw during
    each root helper call; answers holds what /api/status says afterwards."""
    seen, answers = [], {"healthy": True, "picture": True}
    monkeypatch.setattr(update, "PROGRESS", tmp_path / "update-progress.json")
    monkeypatch.setattr(update, "CHECK_STAMP", tmp_path / "update-check.json")
    monkeypatch.setattr(update, "latest_release", lambda: {"tag": "v2", "tarball_url": "x"})
    monkeypatch.setattr(update, "installed_release", lambda: "v1")
    monkeypatch.setattr(update, "fetch_source", lambda url, tmp: tmp)
    monkeypatch.setattr(update, "_deps_changed", lambda source: False)
    monkeypatch.setattr(update, "_stage", lambda source, tag: None)
    monkeypatch.setattr(update.time, "sleep", lambda s: None)
    monkeypatch.setattr(update.subprocess, "run",
                        lambda *a, **k: seen.append(update_progress(tmp_path)))
    monkeypatch.setattr(update, "_answers", lambda seconds, ready=None:
                        answers["picture"] if ready else answers["healthy"])
    return tmp_path, seen, answers


def _expected(jobs_dir):
    return json.loads((jobs_dir / "update-progress.json").read_text())["expect_s"]


def test_pages_can_count_down_and_the_next_update_knows_the_time(appliance, monkeypatch):
    jobs_dir, seen, _ = appliance
    monkeypatch.setattr(update, "_write_check_stamp", lambda tag: None)
    real, waits = time.time, []
    monkeypatch.setattr(update.time, "sleep", waits.append)
    monkeypatch.setattr(update.subprocess, "run", lambda *a, **k: (
        waits.append("install"), seen.append(update_progress(jobs_dir)),
        monkeypatch.setattr(update.time, "time", lambda: real() + 75)))
    assert "healthy" in update.run_update_job({})
    assert seen[0]["to"] == "v2" and seen[0]["expect_s"] == update.EXPECTED_S
    assert 0 <= seen[0]["age_s"] < 5
    assert update_progress(jobs_dir) is None
    assert _expected(jobs_dir) == pytest.approx(75, abs=2)
    assert waits == [update.NOTICE_S, "install"]  # every page hears of it first
    update.run_update_job({})
    assert seen[1]["expect_s"] == pytest.approx(75, abs=2)


def test_a_folder_the_app_may_not_read_does_not_break_the_status(tmp_path):
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(mode=0)
    try:
        assert update_progress(jobs_dir) is None
    finally:
        jobs_dir.chmod(0o700)   # or pytest can't clean it up


def test_the_first_picture_gets_as_long_as_the_page_allows():
    page = Path(__file__).parents[2] / "src/doggy/web/static/js/state.js"
    assert f"const STARTING_S = {update.PICTURE_DEADLINE_S:.0f};" in page.read_text()


def test_a_rollback_ends_the_countdown_and_teaches_nothing(appliance):
    jobs_dir, seen, answers = appliance
    answers["healthy"] = False
    with pytest.raises(RuntimeError, match="rolled back"):
        update.run_update_job({})
    assert len(seen) == 2 and all(seen)  # still "Updating" while it goes back
    assert update_progress(jobs_dir) is None
    assert _expected(jobs_dir) == update.EXPECTED_S


def test_a_camera_that_is_off_does_not_fail_the_update(appliance):
    jobs_dir, _, answers = appliance
    answers["picture"] = False
    assert "healthy" in update.run_update_job({})
    assert _expected(jobs_dir) == update.EXPECTED_S


def test_a_countdown_that_cannot_be_written_does_not_stop_the_update(appliance, monkeypatch):
    jobs_dir, seen, _ = appliance
    monkeypatch.setattr(update, "PROGRESS", jobs_dir / "missing" / "x.json")
    assert "healthy" in update.run_update_job({})
    assert len(seen) == 1


def test_a_power_cut_in_the_middle_is_forgotten(tmp_path):
    path = tmp_path / "update-progress.json"
    run = {"to": "v2", "started_at": time.time() - UPDATE_LIMIT_S - 1, "expect_s": 90}
    path.write_text(json.dumps(run))
    assert update_progress(tmp_path) is None
    path.write_text(json.dumps({**run, "started_at": time.time() - 30}))
    assert update_progress(tmp_path)["age_s"] == pytest.approx(30, abs=2)
    # Half written, or odd: /api/status must answer, the rollback depends on it.
    for text in ("{", "[]", "null", json.dumps({"started_at": time.time()}), '{"started_at": "x"}'):
        path.write_text(text)
        assert update_progress(tmp_path) is None
