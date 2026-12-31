"""The web side of the cross-user training job queue (files under jobs_dir).

The trainer daemon -- a separate user with the one firewall exception --
consumes job_*.json requests and, unable to edit the web's files, reports
progress in sibling *.result.json files that overlay the original on read.
Trainer settings (recipe knobs + auto-schedule) live beside the jobs in
trainer-settings.json; bounds keep a fat-fingered form from queueing a
10-hour GPU burn."""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import HTTPException

SETTINGS_DEFAULTS = {"epochs": 120, "batch": "auto", "freeze": 10,
                     "augment": "auto",  # auto | all | one | off (build.py)
                     "train_interval_hours": 336, "label_interval_hours": 168,
                     "min_new_labels": 1000, "nightly_prelabel_hour": 2,
                     "monthly_credits": 30,  # Modal starter free tier
                     "gpu": "auto",  # auto = trainer_daemon.env.AUTO_GPU (L40S)
                     "auto_update": True}  # daily GitHub release check
UPDATE_LIMIT_S = 600  # the page gives up after the same time (state.js)
_GPU_CHOICES = {"auto", "T4", "L4", "L40S", "A10G", "A100"}
_BATCH_CHOICES = {"auto", 8, 16, 32, 64, 128}
# auto = all 3 photometric copies per frame while the dataset is small, none
# once it's big; legacy booleans (pre-modes settings files) still validate.
_AUGMENT_MODES = ("auto", "all", "one", "off")
_INT_BOUNDS = {"epochs": (10, 500), "freeze": (0, 23),
               "train_interval_hours": (6, 720), "label_interval_hours": (24, 720),
               "min_new_labels": (1, 100000),
               "nightly_prelabel_hour": (0, 23), "monthly_credits": (0, 100000)}
# A labeler job's own knobs, job params only (never saved settings). Epochs
# reach down to 1 so a probe run checks the whole path cheaply; the agreed
# auto-labels number in the tens of thousands, so a bigger sample means little.
_LABELER_BOUNDS = {"epochs": (1, 500), "auto_sample": (1, 50000)}


def list_jobs(jobs_dir: Path) -> list[dict]:
    """Every job, newest first, with the daemon's result overlay applied."""
    if not jobs_dir.is_dir():
        return []
    jobs = []
    for path in sorted(jobs_dir.glob("job_*.json"), reverse=True):
        if path.name.endswith(".result.json"):
            continue
        job = _read_json(path)
        if job is None:
            continue
        result = _read_json(path.with_name(f"{path.stem}.result.json"))
        job.update(result or {})
        jobs.append(job)
    return jobs


def queue_job(jobs_dir: Path, kind: str, params: dict) -> dict:
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job = {"id": f"job_{int(time.time() * 1000)}", "kind": kind,
           "status": "queued", "requested_at": time.time(),
           "updated_at": time.time(), "detail": "", "auto": False,
           "params": params}
    (jobs_dir / f"{job['id']}.json").write_text(json.dumps(job))
    return job


def update_progress(jobs_dir: Path) -> dict | None:
    """The software update being installed right now, for the page's countdown.
    One small file, because every open page asks each second. After
    UPDATE_LIMIT_S it counts as over: a power cut can leave the file behind."""
    run = _read_json(jobs_dir / "update-progress.json")
    try:
        age = time.time() - run["started_at"]
        found = {"to": run["to"], "age_s": round(age, 1), "expect_s": run["expect_s"]}
    except (KeyError, TypeError):  # no install, or not a file the trainer wrote
        return None
    return found if 0 <= age < UPDATE_LIMIT_S else None


def settings_path(jobs_dir: Path) -> Path:
    return jobs_dir / "trainer-settings.json"


def trainer_settings(jobs_dir: Path) -> dict:
    merged = dict(SETTINGS_DEFAULTS)
    saved = _read_json(settings_path(jobs_dir))
    merged.update(saved or {})
    return merged


def save_trainer_settings(jobs_dir: Path, updates: dict) -> dict:
    merged = {**trainer_settings(jobs_dir), **updates}
    jobs_dir.mkdir(parents=True, exist_ok=True)
    settings_path(jobs_dir).write_text(json.dumps(merged))
    return merged


def validated(body: dict) -> dict:
    """The subset of a settings body that is known and in bounds (422 on
    anything out of range); unknown keys are dropped."""
    clean = _bounded_ints(body, _INT_BOUNDS)
    if "auto_update" in body:
        if not isinstance(body["auto_update"], bool):
            raise HTTPException(status_code=422, detail="auto_update must be bool")
        clean["auto_update"] = body["auto_update"]
    if "augment" in body:
        value = body["augment"]
        if not (isinstance(value, bool) or value in _AUGMENT_MODES):
            raise HTTPException(status_code=422,
                                detail="augment must be auto, all, one, or off")
        clean["augment"] = body["augment"]
    if "gpu" in body:
        if body["gpu"] not in _GPU_CHOICES:
            raise HTTPException(status_code=422,
                                detail=f"gpu must be one of {sorted(_GPU_CHOICES)}")
        clean["gpu"] = body["gpu"]
    if "batch" in body:
        if body["batch"] not in _BATCH_CHOICES:
            raise HTTPException(status_code=422,
                                detail="batch must be auto, 8, 16, 32, 64, or 128")
        clean["batch"] = body["batch"]
    return clean


def labeler_params(body: dict) -> dict:
    """A labeler job's params (epochs, auto_sample), 422 when out of range;
    everything else is dropped."""
    return _bounded_ints(body, _LABELER_BOUNDS)


def _bounded_ints(body: dict, bounds: dict) -> dict:
    clean = {}
    for key, (low, high) in bounds.items():
        if key not in body:
            continue
        value = body[key]
        if not isinstance(value, int) or not low <= value <= high:
            raise HTTPException(status_code=422,
                                detail=f"{key} must be {low}..{high}")
        clean[key] = value
    return clean


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
