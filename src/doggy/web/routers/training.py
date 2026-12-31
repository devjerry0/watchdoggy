from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse

from doggy.core.config import Settings
from doggy.core.priority import WEB_WORKER_NICE, lower_thread_priority
from doggy.web import jobqueue
from doggy.web.routers.dataset.sidecars import matches
from doggy.web.sidecar_index import SidecarIndex

# Job kinds the training page can request. "train" = full cloud pipeline run
# (prelabel + build + fine-tune + eval + gated deploy); "prelabel" = fresh
# big-model boxes only, so the label page is stocked before a labeling
# session; "update" = self-update from the latest GitHub release (health-
# gated install with rollback, run by the trainer daemon); "labeler" =
# fine-tune the big labeling model and swap it in on a clear exam win
# (by hand only, never scheduled).
_KINDS = {"train", "prelabel", "update", "labeler"}
_HISTORY_SHOWN = 10
_EXAMS_SHOWN = 6
_LOG_TAIL_LINES = 200
SECONDS_PER_HOUR = 3600.0


def _dataset_counts(sidecars: list[tuple[str, dict]]) -> tuple[int, int]:
    unlabeled = 0  # the label page's own queue: neither a human nor the jury
    missing_prelabels = 0
    for _, meta in sidecars:
        unlabeled += matches("unlabeled", meta.get("human_label"), meta)
        missing_prelabels += "prelabels" not in meta
    return unlabeled, missing_prelabels


def _model_summary(model_path: Path) -> dict:
    deployed_at = model_path.stat().st_mtime if model_path.exists() else None
    return {"path": str(model_path),
            "deployed_at": deployed_at,
            "rollback_available":
                model_path.with_name(model_path.name + ".prev").exists()}


# Mirrors trainer_daemon.queue.BACKOFF_AFTER (not importable here: the web
# app must not drag daemon code into the detector process). Shipped to the
# page so the banner threshold has one source per tree, carried on the wire.
_BACKOFF_AFTER = 3


def _cloud_failure_streak(jobs: list[dict]) -> int:
    """Longest per-kind run of consecutive failed cloud jobs (train,
    prelabel), newest first -- per kind, because the daemon's backoff is
    per kind (trainer_daemon.queue.failure_backoff): a nightly prelabel
    success must not hide three failed trains, and interleaved sub-threshold
    failures of both kinds must not read as one long streak. Statuses other
    than failed/done (queued, running, refused) don't affect a streak.
    Labeler jobs run by hand only and never back off, so their failures
    show on their own rows."""
    streaks = {"train": 0, "prelabel": 0}
    counting = {"train": True, "prelabel": True}
    for job in jobs:
        kind = job.get("kind")
        if kind not in streaks or not counting[kind]:
            continue
        status = job.get("status")
        if status == "failed":
            streaks[kind] += 1
        elif status == "done":
            counting[kind] = False
    return max(streaks.values())


def _exam(job: dict) -> dict | None:
    """What the run's model did on the held-out exam, at the level the
    detector ran with then. The gate block records that level; reports older
    than both fields were measured in the 0.7 era."""
    summary = job.get("summary") or {}
    gate = summary.get("gate") or {}
    level = str(gate.get("fire_conf") or summary.get("fire_conf") or 0.7)
    # The gate scored that exact level; ncnn_truth only has round ones.
    held = gate.get("new") or (
        (summary.get("ncnn_truth") or {}).get(level) or {}).get("heldout")
    if not held:
        return None
    return {"id": job.get("id"), "at": job.get("updated_at"),
            "caught": held["caught"], "dogs": held["caught"] + held["missed"],
            "false_alarms": held["false_fires"],
            "used": "DEPLOYED" in (job.get("detail") or "")}


def _exams(jobs: list[dict]) -> list[dict]:
    """The last scored trainings, oldest first. Weekly labeling and update
    jobs push trainings out of the history slice, so this looks further."""
    scored = (_exam(j) for j in jobs
              if j.get("kind") == "train" and j.get("status") == "done")
    return [e for e in scored if e][:_EXAMS_SHOWN][::-1]


def _billing(jobs_dir: Path) -> dict | None:
    path = jobs_dir / "billing.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _software(jobs_dir: Path) -> dict:
    """Installed release + the trainer's last GitHub check (both optional:
    the release file appears with the first self-update install)."""
    release_file = Path(".release")
    installed = None
    if release_file.is_file():
        installed = release_file.read_text().strip() or None
    check = None
    check_path = jobs_dir / "update-check.json"
    if check_path.is_file():
        try:
            check = json.loads(check_path.read_text())
        except (OSError, ValueError):
            check = None
    return {"installed": installed, "check": check}


def build_router(settings: Settings, index: SidecarIndex) -> APIRouter:
    router = APIRouter()
    # Dataset tallies recomputed only when the index generation moves; the
    # status endpoint is polled every few seconds by the training page.
    memo: tuple[int, tuple[int, int]] = (-1, (0, 0))

    def _counts() -> tuple[int, int]:
        nonlocal memo
        sidecars, gen = index.versioned()
        current = memo
        if current[0] != gen:
            lower_thread_priority(WEB_WORKER_NICE)  # 50k-row loop: never outrun NCNN
            current = memo = (gen, _dataset_counts(sidecars))
        return current[1]

    @router.get("/api/training/status")
    def api_status() -> JSONResponse:
        jobs = jobqueue.list_jobs(Path(settings.jobs_dir))
        unlabeled, missing_prelabels = _counts()
        last_train = next((j for j in jobs
                           if j.get("kind") == "train"
                           and j.get("status") == "done"), None)
        # The model card needs the last deploy even after nightly prelabel
        # and update jobs push it out of the history slice below.
        last_deploy = next((j for j in jobs
                            if j.get("kind") == "train"
                            and j.get("status") == "done"
                            and "DEPLOYED" in (j.get("detail") or "")), None)
        trainer = jobqueue.trainer_settings(Path(settings.jobs_dir))
        next_auto = None
        if last_train:
            next_auto = (last_train.get("updated_at", 0)
                         + trainer["train_interval_hours"] * SECONDS_PER_HOUR)
        def scored(job: dict | None) -> dict | None:
            return job and {**job, "exam": _exam(job)}

        # Direct JSONResponse: the jobs carry fat _summary blobs and the
        # jsonable_encoder pass over them per poll is pure overhead.
        return JSONResponse(
            {"unlabeled": unlabeled,
             "missing_prelabels": missing_prelabels,
             "jobs": [scored(j) for j in jobs[:_HISTORY_SHOWN]],
             "last_train": last_train,
             "last_deploy": scored(last_deploy),
             "exams": _exams(jobs),
             "next_auto_train": next_auto,
             "cloud_failure_streak": _cloud_failure_streak(jobs),
             "cloud_backoff_after": _BACKOFF_AFTER,
             "settings": trainer,
             "billing": _billing(Path(settings.jobs_dir)),
             "model": _model_summary(Path(settings.model_path)),
             "software": _software(Path(settings.jobs_dir))})

    @router.get("/api/training/settings")
    def api_get_settings() -> dict:
        return jobqueue.trainer_settings(Path(settings.jobs_dir))

    @router.post("/api/training/settings")
    def api_save_settings(body: dict) -> dict:
        merged = jobqueue.save_trainer_settings(Path(settings.jobs_dir),
                                                jobqueue.validated(body))
        return {"ok": True, "settings": merged}

    @router.post("/api/training/request")
    def api_request(body: dict) -> dict:
        kind = body.get("kind")
        if kind not in _KINDS:
            raise HTTPException(status_code=422,
                                detail=f"kind must be one of {sorted(_KINDS)}")
        if kind == "labeler":
            params = jobqueue.labeler_params(body.get("params") or {})
        else:
            params = jobqueue.validated(body.get("params") or {})
        # One-off experiment flag, accepted on a train JOB only and never as a
        # saved setting (it doubles that run's training): train a fresh model
        # beside the warm start and keep the better one.
        if kind == "train" and (body.get("params") or {}).get("compare_init") is True:
            params["compare_init"] = True
        pending = [j for j in jobqueue.list_jobs(Path(settings.jobs_dir))
                   if j.get("kind") == kind
                   and j.get("status") in ("queued", "running")]
        if pending:
            return {"ok": True, "job": pending[0], "already_pending": True}
        job = jobqueue.queue_job(Path(settings.jobs_dir), kind, params)
        return {"ok": True, "job": job, "already_pending": False}

    @router.get("/api/training/log/{job_id}", response_class=PlainTextResponse)
    def api_log(job_id: str) -> str:
        """Tail of a job's cloud-run log (written live by the daemon)."""
        safe = Path(job_id).name  # traversal guard
        path = Path(settings.jobs_dir) / f"{safe}.log"
        if not safe.startswith("job_") or not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        lines = path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-_LOG_TAIL_LINES:])

    @router.get("/api/training/report/{job_id}", response_class=PlainTextResponse)
    def api_report(job_id: str) -> str:
        """The full markdown report a train job produced (written by the
        trainer daemon next to the job file)."""
        safe = Path(job_id).name  # traversal guard
        path = Path(settings.jobs_dir) / f"{safe}.report.md"
        if not safe.startswith("job_") or not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return path.read_text()

    return router
