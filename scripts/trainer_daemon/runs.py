"""The job runners: a prelabel pass, a full gated training run, and a
labeler run (self-updates live in trainer_daemon.update)."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from trainer_daemon.apply import (
    apply_cloud_results,
    apply_exam_suspects,
    install_bundle,
    labeler_tag,
)
from trainer_daemon.billing import CLOUD_KINDS, billing_summary, run_cost
from trainer_daemon.cloud import batch, gpu, modal_run
from trainer_daemon.env import DEPLOYED_BUNDLE, DOGGY_ROOT, JOBS_DIR, log, settings
from trainer_daemon.queue import jobs, labels_since, queue_auto, sidecar_stats
from trainer_daemon.update import run_update_job

FALLBACK_FIRE_CONF = 0.7
# kitchen_training.labeler's defaults (the trainer venv cannot import it).
# The cloud trains the labeler at its own LABELER_BATCH.
LABELER_EPOCHS = 100
LABELER_AUTO_SAMPLE = 8000
LABELER_HAND_WEIGHT = 3  # each hand-labeled photo counts three times

# What cloud jobs cost, in dollars. For the five L40S trainings from Oct 12 to
# Dec 29 2026 this comes out 8 to 27% above what Modal charged.
COST_MARGIN = 1.1
TRAIN_COST_FIXED = 1.0  # start, photo set, exam
# Per GPU: the price of a million photos trained (photos x epochs), and how
# many million fit into a run before kitchen_training.hygiene.fit_epochs cuts
# its epochs. Only the L40S and L4 prices are measured; the others are high.
TRAIN_COST = {"L40S": (1.60, 10.7), "L4": (2.02, 4.6), "A100": (4.0, 4.6)}
TRAIN_COST_UNMEASURED = (4.0, 1.8)
MIN_EPOCHS = 15  # hygiene never cuts below this
USUAL_FREEZE = 10  # the prices are for this many frozen layers or more
UNFROZEN_FACTOR = 1.6  # fewer: 1.3 to 1.55 times the work on a Mac, not measured on an L40S
SMALL_BATCH = 32  # below this, hygiene counts on proportionally slower training
LABELER_COST_FACTOR = 5  # the big model learns about five times slower
LABELER_MOST = {"L40S": 2.7}  # like the limits above
LABELER_MOST_UNMEASURED = 1.2
LABEL_COST_FIXED = 0.5
LABEL_COST_PER_PHOTO = 0.00002
# kitchen_training.build: copies per photo, and "auto" below 3,000 photos.
AUGMENT_COPIES = {"all": 3, "one": 1, "off": 0}
AUTO_ALL_VARIANTS_BELOW = 3000


def job_cost(job: dict) -> float:
    """What this job will cost in the cloud, from the photos on the device
    now. A labeling pass that has to redo every photo after a labeler swap
    costs more than this says; it saves its work as it goes."""
    if job["kind"] not in CLOUD_KINDS:
        return 0.0
    unseen, by_hand, _ = sidecar_stats()
    if job["kind"] == "prelabel":
        return (LABEL_COST_FIXED + unseen * LABEL_COST_PER_PHOTO) * COST_MARGIN
    params = job.get("params") or {}
    price, most = TRAIN_COST.get(gpu(), TRAIN_COST_UNMEASURED)
    labeled = labels_since(-1.0)  # also those without a time
    if job["kind"] == "labeler":
        price *= LABELER_COST_FACTOR
        most = LABELER_MOST.get(gpu(), LABELER_MOST_UNMEASURED)
        photos = (min(params.get("auto_sample", LABELER_AUTO_SAMPLE), labeled - by_hand)
                  + by_hand * LABELER_HAND_WEIGHT)
        epochs = params.get("epochs", LABELER_EPOCHS)
    else:
        recipe = {**settings(), **params}
        speed = min(1.0, batch(job) / SMALL_BATCH)
        price, most = price / speed, most * speed
        if recipe["freeze"] < USUAL_FREEZE:
            price *= UNFROZEN_FACTOR
        copies = AUGMENT_COPIES.get(augment_mode(recipe["augment"]),
                                    3 if labeled < AUTO_ALL_VARIANTS_BELOW else 0)
        photos = labeled * (1 + copies) + by_hand
        epochs = recipe["epochs"] * (2 if recipe.get("compare_init") is True else 1)
    millions = min(photos * epochs / 1e6, max(most, photos * MIN_EPOCHS / 1e6))
    return (TRAIN_COST_FIXED + millions * price) * COST_MARGIN


def run_prelabel_job(job: dict) -> str:
    before = billing_summary()
    with tempfile.TemporaryDirectory() as tmp:
        arguments = ["--out-dir", tmp]
        if DEPLOYED_BUNDLE.is_dir():
            arguments += ["--deployed-dir", str(DEPLOYED_BUNDLE)]
        modal_run("kickoff_prelabels", arguments, job["id"])
        merged, autos, disputes, cleared = apply_cloud_results(
            Path(tmp) / "prelabels.json",
            Path(tmp) / "auto_verdicts.json",
            Path(tmp) / "disputes.json", Path(tmp) / "clear_auto.json",
            model=labeler_tag(Path(tmp)))
    cost = run_cost(before)
    return (f"{merged} frames prelabeled, {autos} auto-labeled, "
            f"{disputes} labels disputed, {cleared} auto-labels cleared"
            + (f" (${cost:.2f})" if cost is not None else ""))


def runtime_confidence() -> float:
    """The appliance's live alarm threshold: the gate must judge there.
    settings.json is the tunables' home (doggy.core.settings_store); the
    .env line is the pre-migration fallback. Read directly, not via the
    doggy package: the trainer venv has no doggy install."""
    settings_file = DOGGY_ROOT / "settings.json"
    try:
        return float(json.loads(settings_file.read_text())["tunables"]["confidence"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    env_file = DOGGY_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.startswith("DOGGY_CONFIDENCE="):
                try:
                    return float(line.split("=", 1)[1].strip())
                except ValueError:
                    break
    return FALLBACK_FIRE_CONF


def recipe_arguments(job: dict) -> list[str]:
    recipe = {**settings(), **(job.get("params") or {})}
    return ["--epochs", str(recipe["epochs"]), "--batch", str(batch(job)),
            "--freeze", str(recipe["freeze"]),
            "--fire-conf", str(runtime_confidence()),
            "--augment", augment_mode(recipe["augment"])] + (
                ["--compare-init"] if recipe.get("compare_init") is True else [])


def augment_mode(value: bool | str) -> str:
    """Settings files written before the modes existed hold a boolean."""
    if value is True:
        return "auto"
    if value is False:
        return "off"
    return value


def _scorecard(summary: dict, started: float, before: dict | None) -> dict:
    # The scorecard the training page renders: gate compare, threshold
    # curve, robustness, dataset shape, recipe, duration.
    card = {key: summary.get(key) for key in
            ("gate", "dataset", "recipe", "fire_conf",
             "ncnn_truth", "robustness", "robustness_deployed",
             "slices", "calibration")}
    card["duration_s"] = round(time.time() - started)
    card["cost_usd"] = run_cost(before)
    return card


def run_train_job(job: dict) -> str:
    started = time.time()
    before = billing_summary()
    with tempfile.TemporaryDirectory() as tmp:
        arguments = ["--out-dir", tmp] + recipe_arguments(job)
        if DEPLOYED_BUNDLE.is_dir():
            arguments += ["--deployed-dir", str(DEPLOYED_BUNDLE)]
        modal_run("kickoff", arguments, job["id"])
        out = Path(tmp)
        merged = apply_cloud_results(out / "prelabels.json",
                                     model=labeler_tag(out))[0]
        summary = json.loads((out / "summary.json").read_text())
        apply_exam_suspects(summary)
        (JOBS_DIR / f"{job['id']}.report.md").write_text(
            (out / "report.md").read_text())
        job["_summary"] = _scorecard(summary, started, before)
        gate = summary["gate"]
        heldout = summary["ncnn_heldout"]
        verdict = (f"held-out {heldout['caught']}/"
                   f"{heldout['caught'] + heldout['missed']} catches, "
                   f"{heldout['false_fires']} FP")
        if not gate["deploy"]:
            return f"kept current model ({gate['reason']}; new: {verdict})"
        install_bundle(out / "kitchen_ncnn_model")
    if merged:
        log(f"merged prelabels for {merged} frames")
    return f"DEPLOYED new model ({verdict})"


def run_labeler_job(job: dict) -> str:
    """Fine-tune the labeler in the cloud. Its recipe is its own: the small
    model's saved epochs and batch never apply. On a swap the cloud has
    already written labeler.pt, so this queues the labeling pass that
    relabels every frame and re-judges the auto-labels (the weekly
    schedule would not queue it on its own)."""
    before = billing_summary()
    params = job.get("params") or {}
    with tempfile.TemporaryDirectory() as tmp:
        arguments = ["--out-dir", tmp,
                     "--epochs", str(params.get("epochs", LABELER_EPOCHS)),
                     "--auto-sample",
                     str(params.get("auto_sample", LABELER_AUTO_SAMPLE))]
        if DEPLOYED_BUNDLE.is_dir():
            arguments += ["--deployed-dir", str(DEPLOYED_BUNDLE)]
        modal_run("kickoff_labeler", arguments, job["id"])
        out = Path(tmp)
        results = json.loads((out / "labeler-run.json").read_text())
        apply_exam_suspects(results)
        # Queue the relabel first: everything after it is bookkeeping.
        if results["promoted"]:
            relabel = _queue_relabel()
        (JOBS_DIR / f"{job['id']}.report.md").write_text(
            (out / "report.md").read_text())
    if results["decision"] == "failed":
        raise RuntimeError(f"labeler run failed: {results['reason']}")
    cost = run_cost(before)
    detail = (f"SWAPPED in the fine-tuned labeler ({results['reason']}); {relabel}"
              if results["promoted"]
              else f"kept the active labeler ({results['reason']})")
    return detail + (f" (${cost:.2f})" if cost is not None else "")


def _queue_relabel() -> str:
    """One labeling pass after a swap, reusing one already waiting."""
    if any(j.get("kind") == "prelabel" and j.get("status") in ("queued", "running")
           for j in jobs()):
        return "a labeling pass was already queued"
    queue_auto("prelabel", "labeler swapped: relabel every frame")
    return "labeling pass queued"


RUNNERS = {"prelabel": run_prelabel_job, "train": run_train_job,
           "labeler": run_labeler_job, "update": run_update_job}
