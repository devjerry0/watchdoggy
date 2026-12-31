"""The credit gate: cloud jobs must not start once Modal credits are spent.

The daemon lives in scripts/ (it ships to the Pi, not the wheel), so the
tests add scripts/ to the path themselves."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from trainer_daemon import billing, env  # noqa: E402


def _seed(tmp_path, monkeypatch, summary, budget=30):
    monkeypatch.setattr(env, "JOBS_DIR", tmp_path)
    if summary is not None:
        (tmp_path / "billing.json").write_text(json.dumps(summary))
    (tmp_path / "trainer-settings.json").write_text(
        json.dumps({"monthly_credits": budget}))


def test_refuses_cloud_kinds_when_credits_spent(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 30.0, "billed_cost": 0.0, "credits_used": 30.0})
    assert "no Modal credits left" in billing.credit_refusal("train")
    assert "no Modal credits left" in billing.credit_refusal("prelabel")
    assert "no Modal credits left" in billing.credit_refusal("labeler")


def test_update_jobs_never_refused(tmp_path, monkeypatch):
    # Self-updates come from GitHub, not Modal: they must run even broke.
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 99.0, "billed_cost": 5.0, "credits_used": 30.0})
    assert billing.credit_refusal("update") is None


def test_allows_while_credits_remain(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 4.2, "billed_cost": 0.0, "credits_used": 4.2})
    assert billing.credit_refusal("train") is None


def test_cash_billing_refuses_even_under_budget(tmp_path, monkeypatch):
    # billed_cost > 0 means Modal is charging real money right now; the
    # configured budget being higher changes nothing.
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 10.0, "billed_cost": 0.5, "credits_used": 9.5},
          budget=100)
    assert "billed beyond credits" in billing.credit_refusal("train")


def test_missing_billing_fails_open(tmp_path, monkeypatch):
    # A cost guard, not a lock: unknown billing must not kill autonomy.
    _seed(tmp_path, monkeypatch, summary=None)
    assert billing.credit_refusal("train") is None


def test_corrupt_billing_fails_open(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "JOBS_DIR", tmp_path)
    (tmp_path / "billing.json").write_text("{nope")
    assert billing.credit_refusal("train") is None


def test_zero_budget_means_no_cloud(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 0.0, "billed_cost": 0.0, "credits_used": 0.0},
          budget=0)
    assert billing.credit_refusal("train") is not None


def test_a_job_the_credits_cannot_finish_does_not_start(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 16.25, "billed_cost": 0.0, "credits_used": 16.25})
    refusal = billing.credit_refusal("train", 17.9)
    assert "about $17.90" in refusal and "$13.75" in refusal
    assert billing.credit_refusal("train", 13.75) is None


def _photos(monkeypatch, labeled, by_hand=0, unseen=0):
    from trainer_daemon import cloud, queue, runs
    for module in (cloud, queue, runs):
        monkeypatch.setattr(module, "sidecar_stats", lambda: (unseen, by_hand, 0.0))
    for module in (queue, runs):
        monkeypatch.setattr(module, "labels_since", lambda when: labeled)
    return runs


def test_estimates_cover_what_past_trainings_cost(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    for photos, paid in ((31851, 6.66), (58899, 10.66), (73593, 15.43), (79803, 15.21)):
        cost = _photos(monkeypatch, photos).job_cost({"kind": "train", "params": {"batch": 128}})
        assert paid < cost < paid * 1.3


def test_the_estimate_follows_the_recipe(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    runs = _photos(monkeypatch, 40000)
    full = runs.job_cost({"kind": "train"})
    assert runs.job_cost({"kind": "train", "params": {"epochs": 60}}) < full
    assert runs.job_cost({"kind": "train", "params": {"compare_init": True}}) > full
    assert runs.job_cost({"kind": "train", "params": {"augment": "one"}}) > full
    assert runs.job_cost({"kind": "train", "params": {"batch": 8}}) > full
    assert runs.job_cost({"kind": "train", "params": {"freeze": 0}}) > 1.4 * full
    assert runs.job_cost({"kind": "train", "params": {"freeze": 23}}) == full
    assert runs.job_cost({"kind": "update"}) == 0
    assert _photos(monkeypatch, 40000, unseen=2000).job_cost({"kind": "prelabel"}) < 1
    probe = _photos(monkeypatch, 40000, by_hand=732).job_cost(
        {"kind": "labeler", "params": {"epochs": 3}})
    assert 0.77 < probe < 2


def test_a_run_costs_no_more_than_the_epochs_that_fit(tmp_path, monkeypatch):
    # hygiene.fit_epochs cuts the epochs of a run that would pass the 10 h limit.
    _seed(tmp_path, monkeypatch, None)
    from kitchen_training import hygiene
    from trainer_daemon import runs
    millions = (env.CLOUD_JOB_CEILING - hygiene.OVERHEAD_SECONDS) / 1e6
    assert runs.TRAIN_COST.keys() == hygiene.TRAIN_IMAGES_PER_SECOND.keys()
    for gpu, (_, most) in runs.TRAIN_COST.items():
        assert abs(most - millions * hygiene.TRAIN_IMAGES_PER_SECOND[gpu]) < 0.1
    assert abs(runs.TRAIN_COST_UNMEASURED[1]
               - millions * hygiene.UNMEASURED_IMAGES_PER_SECOND) < 0.1
    assert runs.SMALL_BATCH == hygiene.MEASURED_BATCH
    assert runs.MIN_EPOCHS == hygiene.MIN_EPOCHS
    slow = {"kind": "train", "params": {"batch": 8}}           # 15 epochs whatever they take
    assert (_photos(monkeypatch, 240000).job_cost(slow)
            > 1.2 * _photos(monkeypatch, 170000).job_cost(slow))
    assert abs(runs.LABELER_MOST["L40S"]
               - millions * hygiene.LABELER_IMAGES_PER_SECOND["L40S"]) < 0.1
    assert abs(runs.LABELER_MOST_UNMEASURED
               - millions * hygiene.LABELER_UNMEASURED_IMAGES_PER_SECOND) < 0.1
    assert (_photos(monkeypatch, 170000).job_cost({"kind": "train"})
            == _photos(monkeypatch, 120000).job_cost({"kind": "train"}) < 20)


def test_a_big_labeler_run_still_fits_into_a_fresh_month(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    asked = {"kind": "labeler", "params": {"epochs": 100, "auto_sample": 50000}}
    assert _photos(monkeypatch, 90000, by_hand=1000).job_cost(asked) < 30
    # It never counts automatic labels that aren't there.
    assert _photos(monkeypatch, 100, by_hand=100).job_cost(asked) < 2


def test_only_a_recent_automatic_skip_holds_back_the_next_automatic_job():
    from trainer_daemon.queue import skipped_lately
    now = 1_800_000_000.0
    skipped = {"kind": "train", "status": "refused", "auto": True, "updated_at": now - 3600}
    assert skipped_lately([skipped], "train", now)
    assert not skipped_lately([skipped], "prelabel", now)
    assert not skipped_lately([{**skipped, "auto": False}], "train", now)
    assert not skipped_lately([{**skipped, "updated_at": now + 3e7}], "train", now)  # wrong clock


def test_a_training_that_does_not_fit_is_skipped_and_said_once(tmp_path, monkeypatch):
    from trainer_daemon import daemon, queue
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 16.25, "billed_cost": 0.0, "credits_used": 16.25})
    _photos(monkeypatch, 80000, by_hand=1700)
    for module in (queue, daemon):
        monkeypatch.setattr(module, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(queue, "update_due", lambda now: None)
    monkeypatch.setattr(daemon, "sync_clock", lambda: None)
    monkeypatch.setattr(daemon, "write_billing", lambda: None)
    ran = []
    monkeypatch.setitem(daemon.RUNNERS, "train", lambda job: ran.append(job) or "ok")
    assert daemon.main() == 0 and daemon.main() == 0
    skipped, = queue.jobs()
    assert skipped["status"] == "refused" and "would cost about" in skipped["detail"]
    assert not ran
    # A new month: the credit is back, and a day later it runs by itself.
    (tmp_path / "billing.json").write_text(json.dumps(
        {"metered_cost": 0.4, "billed_cost": 0.0, "credits_used": 0.4}))
    result = tmp_path / f"{skipped['id']}.result.json"
    result.write_text(json.dumps({**json.loads(result.read_text()),
                                  "updated_at": skipped["updated_at"] - 90000}))
    assert daemon.main() == 0
    assert len(ran) == 1


def test_augment_setting_maps_legacy_booleans_to_modes():
    from trainer_daemon import runs
    assert runs.augment_mode(True) == "auto"
    assert runs.augment_mode(False) == "off"
    assert runs.augment_mode("one") == "one"


def test_compare_flag_reaches_the_cloud_run(monkeypatch):
    from trainer_daemon import runs
    monkeypatch.setattr(runs, "batch", lambda job: 128)
    monkeypatch.setattr(runs, "runtime_confidence", lambda: 0.6)
    assert "--compare-init" in runs.recipe_arguments({"params": {"compare_init": True}})
    assert "--compare-init" not in runs.recipe_arguments({"params": {}})


def _fake_modal(monkeypatch, tmp_path, fail_first: bool, write_call: bool):
    import subprocess
    from trainer_daemon import cloud
    monkeypatch.setattr(cloud, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(cloud, "gpu", lambda: "L40S")
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "--call-file" in cmd and write_call:
            (tmp_path / "job_1.call").write_text("fc-123")
        if fail_first and len(calls) == 1:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(cloud.subprocess, "run", run)
    return cloud, calls


def test_dropped_connection_collects_the_result_by_call_id(monkeypatch, tmp_path):
    cloud, calls = _fake_modal(monkeypatch, tmp_path, fail_first=True, write_call=True)
    cloud.modal_run("kickoff", ["--out-dir", "/tmp/x"], "job_1")
    assert "--detach" in calls[0]
    assert calls[1][1:3] == ["run", f"{cloud.PIPELINE}::collect"]
    assert calls[1][calls[1].index("--call-id") + 1] == "fc-123"
    assert calls[1][calls[1].index("--kind") + 1] == "train"
    assert not (tmp_path / "job_1.call").exists()   # cleaned up after success


def test_failure_before_the_cloud_call_still_fails(monkeypatch, tmp_path):
    import subprocess
    cloud, calls = _fake_modal(monkeypatch, tmp_path, fail_first=True, write_call=False)
    with pytest.raises(subprocess.CalledProcessError):
        cloud.modal_run("kickoff_prelabels", ["--out-dir", "/tmp/x"], "job_1")
    assert len(calls) == 1                           # no collect attempt


def test_hung_client_timeout_also_collects(monkeypatch, tmp_path):
    import subprocess
    from trainer_daemon import cloud
    monkeypatch.setattr(cloud, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(cloud, "gpu", lambda: "L40S")
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            (tmp_path / "job_2.call").write_text("fc-9")
            raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(cloud.subprocess, "run", run)
    cloud.modal_run("kickoff_prelabels", ["--out-dir", "/tmp/y"], "job_2")
    assert calls[1][calls[1].index("--kind") + 1] == "label"


def test_dropped_labeler_run_collects_with_the_labeler_kind(monkeypatch, tmp_path):
    cloud, calls = _fake_modal(monkeypatch, tmp_path, fail_first=True, write_call=True)
    cloud.modal_run("kickoff_labeler", ["--out-dir", "/tmp/z"], "job_1")
    assert calls[1][calls[1].index("--call-id") + 1] == "fc-123"
    assert calls[1][calls[1].index("--kind") + 1] == "labeler"


def _one_job(tmp_path, monkeypatch, **job):
    from trainer_daemon import daemon, queue
    for module in (queue, daemon):
        monkeypatch.setattr(module, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(daemon, "synthesize_job", lambda existing: None)
    monkeypatch.setattr(daemon, "sync_clock", lambda: None)
    monkeypatch.setattr(daemon, "write_billing", lambda: None)
    (tmp_path / "job_1.json").write_text(json.dumps(
        {"id": "job_1", "kind": "train", "status": "queued", "requested_at": 1.0, **job}))
    return daemon, queue


def test_a_job_that_cannot_be_estimated_does_not_block_the_next_ones(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    daemon, queue = _one_job(tmp_path, monkeypatch)

    def broken(job):
        raise TypeError("odd label file")
    monkeypatch.setattr(daemon, "job_cost", broken)
    assert daemon.main() == 1
    job, = queue.jobs()
    assert job["status"] == "failed" and "odd label file" in job["detail"]


def test_a_job_you_started_says_to_start_it_again(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch,
          {"metered_cost": 16.25, "billed_cost": 0.0, "credits_used": 16.25})
    _photos(monkeypatch, 80000)
    daemon, queue = _one_job(tmp_path, monkeypatch)
    assert daemon.main() == 0
    assert queue.jobs()[0]["detail"].endswith("is left. Start it again once there is enough.")


def test_a_label_without_a_time_is_counted(tmp_path, monkeypatch):
    from trainer_daemon import queue
    monkeypatch.setattr(queue, "DATASET_DIR", tmp_path)
    (tmp_path / "sample_1.json").write_text('{"human_label": "dog", "labeled_at": null}')
    (tmp_path / "sample_2.json").write_text('{"auto_label": {"verdict": "dog", "labeled_at": null}}')
    (tmp_path / "sample_3.json").write_text('{"auto_label": null}')      # nobody judged it
    assert queue.sidecar_stats() == (3, 1, 0.0)
    assert queue.labels_since(1.0) == 0 and queue.labels_since(-1.0) == 2


def test_a_job_is_on_the_card_before_it_can_cost_money(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    daemon, queue = _one_job(tmp_path, monkeypatch)
    steps = []
    monkeypatch.setattr(queue.os, "sync", lambda: steps.append(queue.jobs()[0]["status"]))
    monkeypatch.setitem(daemon.RUNNERS, "train", lambda job: steps.append("costs money") or "ok")
    assert daemon.main() == 0
    assert steps == ["running", "costs money", "done"]


def test_a_failing_card_starts_nothing_that_costs_money(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    daemon, queue = _one_job(tmp_path, monkeypatch)

    def fail(file):
        raise OSError("input/output error")
    monkeypatch.setattr(queue.os, "fsync", fail)
    ran = []
    monkeypatch.setitem(daemon.RUNNERS, "train", lambda job: ran.append(job) or "ok")
    with pytest.raises(OSError):
        daemon.main()
    assert not ran


def test_an_empty_result_file_neither_stops_the_trainer_nor_runs_the_job_twice(tmp_path, monkeypatch):
    from trainer_daemon import daemon, queue
    _seed(tmp_path, monkeypatch, None)
    for module in (queue, daemon):
        monkeypatch.setattr(module, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(daemon, "synthesize_job", lambda existing: None)
    monkeypatch.setattr(daemon, "_pipeline_alive", lambda: False)
    monkeypatch.setattr(daemon, "sync_clock", lambda: None)
    monkeypatch.setattr(daemon, "write_billing", lambda: None)
    ran = []
    monkeypatch.setitem(daemon.RUNNERS, "train", lambda job: ran.append(job) or "ok")
    (tmp_path / "job_1.json").write_text(json.dumps(
        {"id": "job_1", "kind": "train", "status": "queued", "requested_at": 1.0}))
    (tmp_path / "job_1.result.json").write_text("")            # the power went
    assert daemon.main() == 0
    assert [j["status"] for j in queue.jobs()] == ["failed"]
    assert not ran and not list(tmp_path.glob("*.tmp"))
