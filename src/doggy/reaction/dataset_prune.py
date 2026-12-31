"""Clean-up of the training photos: labels are sacred.

Oldest UNLABELED samples go first; the limit never deletes a labeled one
(dataset_duplicates removes repeats of photos the jury labeled). The
old blind oldest-first prune silently ate months of human labels when
capture outgrew the cap (found 2026-08-25 as a collapsing exam count;
restored from backups). If labeled frames alone exceed the limit, log
loudly and stop rather than eat them.

What is labeled and how big the files are comes from the SidecarIndex, so
the only sidecars opened are those of photos about to go."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from doggy.web.sidecar_index import SidecarIndex

log = logging.getLogger("doggy")

_MB = 1_048_576
# Always left free, whatever the share says: a full card stops updates, the
# event log and the system itself. In bytes, because an update needs the same
# room on every card.
KEEP_FREE_BYTES = 3 * 1024 ** 3

# Held for one sidecar edit (sidecars.editing) or one deletion, so a label
# can't arrive between the last look at a photo and its removal.
sidecar_writes = threading.Lock()
# A thread that frees a lock and takes it again at once keeps everyone else
# out: a label being saved would wait for the whole clean-up.
LET_OTHERS_IN = 0.002


def _has_label(meta: dict) -> bool:
    return bool(meta.get("human_label") or meta.get("auto_label"))


def _may_delete(sidecar: Path) -> bool:
    """The last look at a photo's own file. No sidecar means nobody ever
    judged the photo. One that can't be read may have held a label (a power
    cut during a write leaves it empty), so its photo stays."""
    try:
        return not _has_label(json.loads(sidecar.read_text()))
    except FileNotFoundError:
        return True
    except (OSError, ValueError, AttributeError):
        return False


def delete_sample(image: Path) -> int:
    """Remove one sample (frame + sidecar); returns the bytes freed. The
    sidecar goes first: if the power goes in between, the frame left behind
    is an unlabeled one, and the limit removes it some day."""
    freed = 0
    for p in (image.with_suffix(".json"), image):
        if p.is_file():
            freed += p.stat().st_size
            p.unlink()
    return freed


def storage_limit(dataset_dir: Path, card_percent: int, used: int) -> tuple[int, str]:
    """How many bytes the photos may take up now, and what decides that."""
    card = shutil.disk_usage(dataset_dir)
    return min((card.total * card_percent // 100,
                f"{card_percent}% of the card (DOGGY_DATASET_CARD_PERCENT)"),
               (max(0, used + card.free - KEEP_FREE_BYTES),
                f"what the card holds with {KEEP_FREE_BYTES // _MB} MB left free"))


def prune(dataset_dir: Path, card_percent: int, index: SidecarIndex, before: str) -> None:
    """Only photos older than the stem ``before`` go: a newer one may still
    be waiting for its sidecar or its label."""
    started = time.monotonic()
    rows, sizes = index.snapshot(), index.sizes()
    total = sum(sizes.values())
    limit, reason = storage_limit(dataset_dir, card_percent, total)
    if total <= limit:
        return
    labeled = {stem for stem, meta in rows if _has_label(meta)}
    unlabeled = sorted(name for name in sizes if name.endswith(".jpg")
                       and name[:-4] not in labeled and name[:-4] < before)
    deleted = 0
    for name in unlabeled:
        if total <= limit:
            break
        image = dataset_dir / name
        with sidecar_writes:
            if _may_delete(image.with_suffix(".json")):
                total -= delete_sample(image)
                deleted += 1
        time.sleep(LET_OTHERS_IN)
    log.info("dataset: clean-up deleted %d unlabeled photos in %.1fs; the limit is %s",
             deleted, time.monotonic() - started, reason)
    if total > limit:
        log.warning(
            "dataset: %d labeled frames left and still %d MB over %s -- refusing to delete labels",
            len(labeled), (total - limit) // _MB, reason)
