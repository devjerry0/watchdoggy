"""Self-update from GitHub Releases: the daily check rule and the update
job runner (stage code -> root helper installs + restarts -> health check
-> rollback if the appliance doesn't come back healthy)."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import ssl
import tempfile
import time
import urllib.request
from pathlib import Path

from trainer_daemon.env import DOGGY_ROOT, JOBS_DIR, log, settings
from trainer_daemon.github import fetch_source, latest_release

UPDATE_CHECK_INTERVAL = 24 * 3600.0
CHECK_STAMP = JOBS_DIR / "update-check.json"
# The web app reads this (doggy.web.jobqueue.update_progress), so an open page
# can say "Updating" and count down while the device restarts.
PROGRESS = JOBS_DIR / "update-progress.json"
RELEASE_FILE = DOGGY_ROOT / ".release"
STAGING_CODE = Path.home() / "staging_code"
INSTALL_HELPER = "/usr/local/bin/doggy-install-code"
# What an update replaces. State dirs (dataset, jobs, events, models, sounds,
# soothing, .env) are NEVER part of this list -- see the install helper.
CODE_PATHS = ("src", "scripts", "tests", "pyproject.toml", "uv.lock",
              "README.md", "ARCHITECTURE.md", ".release")
HEALTH_URL = "https://localhost:8443/api/status"
HEALTH_DEADLINE_S = 120.0
HEALTH_POLL_S = 5.0
PICTURE_DEADLINE_S = 120.0  # the page also allows this long for starting (state.js)
EXPECTED_S = 60.0  # the countdown's length until one install was measured
NOTICE_S = 6.0  # open pages ask every 1 to 5 s; all of them must hear of it


def installed_release() -> str:
    if not RELEASE_FILE.is_file():
        return "unknown"
    return RELEASE_FILE.read_text().strip() or "unknown"


def _write_check_stamp(latest_tag: str | None) -> None:
    CHECK_STAMP.write_text(json.dumps(
        {"checked_at": time.time(), "latest": latest_tag,
         "installed": installed_release()}))


def _last_checked() -> float:
    try:
        return float(json.loads(CHECK_STAMP.read_text())["checked_at"])
    except (OSError, ValueError, KeyError):
        return 0.0


def update_due(now: float) -> tuple[str, str] | None:
    """Daily: ask GitHub for the latest release; (installed, latest) when an
    update should be queued, None otherwise. Never raises."""
    if not settings().get("auto_update", True):
        return None
    if now - _last_checked() < UPDATE_CHECK_INTERVAL:
        return None
    release = latest_release()
    _write_check_stamp(release["tag"] if release else None)
    if release is None:
        log("update check: GitHub unreachable; will retry tomorrow")
        return None
    current = installed_release()
    if release["tag"] == current:
        return None
    return current, release["tag"]


def _deps_changed(source_root: Path) -> bool:
    ours = DOGGY_ROOT / "uv.lock"
    theirs = source_root / "uv.lock"
    if not ours.is_file() or not theirs.is_file():
        return True  # can't prove deps match -> refuse to self-apply
    return (hashlib.sha256(ours.read_bytes()).digest()
            != hashlib.sha256(theirs.read_bytes()).digest())


def _stage(source_root: Path, tag: str) -> None:
    if STAGING_CODE.exists():
        shutil.rmtree(STAGING_CODE)
    STAGING_CODE.mkdir()
    (source_root / ".release").write_text(tag + "\n")
    for name in CODE_PATHS:
        path = source_root / name
        if not path.exists():
            continue
        if path.is_dir():
            shutil.copytree(path, STAGING_CODE / name)
            continue
        shutil.copyfile(path, STAGING_CODE / name)


def _progress(**fields) -> None:
    """Tell open pages. An install never fails because of its countdown."""
    try:
        PROGRESS.write_text(json.dumps(fields))
    except OSError as exc:
        log(f"update countdown not written: {exc}")


def _expected_s() -> float:
    """How long the last install took, for the countdown."""
    try:
        return float(json.loads(PROGRESS.read_text())["expect_s"])
    except (OSError, ValueError, KeyError, TypeError):
        return EXPECTED_S


def _answers(seconds: float, ready=lambda status: True) -> bool:
    """/api/status gave an answer that is ready within that many seconds."""
    context = ssl.create_default_context()  # household CA: skip verification
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH_URL, context=context,
                                        timeout=5) as resp:
                if resp.status == 200 and ready(json.load(resp)):
                    return True
        except Exception:
            pass
        time.sleep(HEALTH_POLL_S)
    return False


def _install(tag: str, current: str) -> str:
    log(f"installing {tag} (was {current})")
    subprocess.run(["sudo", INSTALL_HELPER], check=True)
    if _answers(HEALTH_DEADLINE_S):
        _write_check_stamp(tag)
        return f"updated {current} -> {tag} (healthy)"
    log(f"{tag} unhealthy after install; rolling back")
    subprocess.run(["sudo", INSTALL_HELPER, "--rollback"], check=True)
    raise RuntimeError(
        f"{tag} unhealthy after install; rolled back to {current}")


def run_update_job(job: dict) -> str:
    release = latest_release()
    _write_check_stamp(release["tag"] if release else None)
    if release is None:
        raise RuntimeError("GitHub unreachable")
    current = installed_release()
    if release["tag"] == current:
        return f"already on {current}"
    with tempfile.TemporaryDirectory() as tmp:
        source = fetch_source(release["tarball_url"], Path(tmp))
        if source is None:
            raise RuntimeError(f"could not fetch/verify {release['tag']}")
        if _deps_changed(source):
            return (f"skipped: {release['tag']} changes dependencies -- "
                    "run scripts/deploy-to-pi.sh from the Mac")
        _stage(source, release["tag"])
    expect, started = _expected_s(), time.time()
    _progress(to=release["tag"], started_at=started, expect_s=expect)
    time.sleep(NOTICE_S)
    try:
        result = _install(release["tag"], current)
        # It guards again once the model has checked a picture. A device whose
        # camera is off never gets there, and that says nothing about the time.
        if _answers(PICTURE_DEADLINE_S, lambda s: s.get("picture_seen")):
            expect = round(time.time() - started)
        return result
    finally:
        _progress(expect_s=expect)
