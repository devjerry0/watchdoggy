"""Read-only dataset views: stats, the filmstrip, one frame, the queue.
All listings come from the shared SidecarIndex -- per-request re-parsing
of thousands of sidecars is what made these pages crawl on the Pi."""
from __future__ import annotations

import heapq
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from doggy.core.config import Settings
from doggy.core.priority import WEB_WORKER_NICE, lower_thread_priority
from doggy.reaction.dataset_prune import sidecar_writes, storage_limit
from doggy.web.routers.dataset.sidecars import (
    FRAME_FILTERS,
    matches,
    reason_priority,
    sidecar_or_404,
)
from doggy.web.sidecar_index import SidecarIndex

# The filmstrip and history rails cap their payloads: listings are unbounded
# as the dataset grows, and the Pi serves these over WiFi.
# Hot endpoints return JSONResponse directly: FastAPI's jsonable_encoder
# pass over thousands of rows is pure overhead for already-JSON-ready dicts.
FRAME_PAGE_LIMIT = 400
LABELED_PAGE_LIMIT = 200


# The only chips a frame no person has judged can be on. Nearly every frame is
# one, so the counts skip the other chips for them.
_UNJUDGED_CHIPS = ("unlabeled", "auto", "disputed", "no_prelabels")


def _chip_counts(sidecars: list[tuple[str, dict]]) -> dict:
    counts = dict.fromkeys(FRAME_FILTERS, 0)
    for stem, meta in sidecars:
        verdict = meta.get("human_label")
        for chip in FRAME_FILTERS if verdict else _UNJUDGED_CHIPS:
            counts[chip] += matches(chip, verdict, meta, stem)
    counts["all"] = len(sidecars)
    return counts


def _sort_key(filter_name: str, meta: dict) -> tuple:
    """Unlabeled sorts highest-signal first (like the queue); disputed puts
    challenged human labels first; everything else newest first."""
    if filter_name == "unlabeled":
        return (reason_priority(meta), -meta.get("wall_time", 0))
    newest = -meta.get("labeled_at", meta.get("wall_time", 0))
    if filter_name == "disputed":
        # Unlabeled solo-dog disputes run to thousands (Oct 2026: 5,668) and
        # pushed every disputed human label past FRAME_PAGE_LIMIT.
        return (not meta.get("human_label"), newest)
    return (newest,)


def _frame_row(stem: str, verdict: str | None, meta: dict) -> dict:
    auto = meta.get("auto_label") or {}
    return {"name": stem,
            "image": f"/dataset/{stem}.jpg",
            "verdict": verdict or auto.get("verdict"),
            "auto": not verdict and bool(auto),
            "disputed": bool(meta.get("disputed")),
            "hand_boxes": isinstance(meta.get("human_boxes"), list)}


def build_router(settings: Settings, index: SidecarIndex) -> APIRouter:
    router = APIRouter()
    # Derived aggregates, recomputed only when the index generation moves.
    # Replaced whole: two requests can overlap, and a reader must never see
    # the new generation with the old (or no) numbers.
    memo: dict = {"gen": -1}

    def _refreshed(sidecars: list[tuple[str, dict]], gen: int) -> dict:
        nonlocal memo
        current = memo
        if current["gen"] == gen:
            return current
        lower_thread_priority(WEB_WORKER_NICE)  # 50k-row loops: never outrun NCNN
        by_reason: dict[str, int] = {}
        for _, meta in sidecars:
            for r in meta.get("reasons", []):
                by_reason[r] = by_reason.get(r, 0) + 1
        used, cap = index.sample_bytes(), 0
        if used:  # there may be no folder yet
            cap, _ = storage_limit(settings.dataset_dir, settings.dataset_card_percent, used)
        fresh = {"gen": gen,
                 "stats": {"samples": len(sidecars),
                           "bytes": used,
                           "cap_bytes": cap,
                           "by_reason": by_reason},
                 "counts": _chip_counts(sidecars)}
        memo = fresh
        return fresh

    @router.get("/api/dataset")
    def api_dataset() -> JSONResponse:
        """Sample count, byte usage, and per-reason tallies for the dashboard."""
        return JSONResponse(_refreshed(*index.versioned())["stats"])

    @router.get("/api/dataset/frames")
    def api_frames(filter: str = "unlabeled") -> JSONResponse:
        """The filmstrip: light rows for one filter + counts for every chip."""
        if filter not in FRAME_FILTERS:
            raise HTTPException(status_code=422,
                                detail=f"filter must be one of {sorted(FRAME_FILTERS)}")
        sidecars, gen = index.versioned()
        first = heapq.nsmallest(
            FRAME_PAGE_LIMIT,
            ((stem, meta) for stem, meta in sidecars
             if matches(filter, meta.get("human_label"), meta, stem)),
            key=lambda row: _sort_key(filter, row[1]))
        return JSONResponse(
            {"frames": [_frame_row(stem, meta.get("human_label"), meta)
                        for stem, meta in first],
             "counts": _refreshed(sidecars, gen)["counts"]})

    @router.get("/api/dataset/sample/{name}")
    def api_sample(name: str) -> dict:
        """Everything the stage needs to show one frame. Read directly (not
        via the index): the editor must always see its own last write."""
        safe, side = sidecar_or_404(settings.dataset_dir, name)
        meta = json.loads(side.read_text())
        return {"name": safe, "image": f"/dataset/{safe}.jpg",
                "auto_label": meta.get("auto_label"),
                "disputed": meta.get("disputed"),
                "verdict": meta.get("human_label"),
                "reasons": meta.get("reasons", []),
                "suggested": meta.get("suggested_label"),
                "detections": meta.get("detections", {}),
                "human_boxes": meta.get("human_boxes"),
                "prelabels": meta.get("prelabels")}

    @router.get("/api/dataset/next")
    def api_next_unlabeled() -> JSONResponse:
        """The next frame to review: unlabeled, highest-signal reason first."""
        pending = []
        labeled = 0
        for stem, meta in index.snapshot():
            if meta.get("human_label"):
                labeled += 1
                continue
            pending.append((reason_priority(meta), -meta.get("wall_time", 0),
                            stem, meta))
        pending.sort()
        if not pending:
            return JSONResponse({"remaining": 0, "labeled": labeled,
                                 "sample": None})
        # Read directly: the index keeps no boxes for an unjudged frame.
        with sidecar_writes:  # a write in progress leaves half a file
            stem, side = sidecar_or_404(settings.dataset_dir, pending[0][2])
            meta = json.loads(side.read_text())
        return JSONResponse(
            {"remaining": len(pending), "labeled": labeled,
             "sample": {"name": stem, "image": f"/dataset/{stem}.jpg",
                        "reasons": meta.get("reasons", []),
                        "suggested": meta.get("suggested_label"),
                        "detections": meta.get("detections", {}),
                        "human_boxes": meta.get("human_boxes"),
                        "prelabels": meta.get("prelabels")}})

    @router.get("/api/dataset/labeled")
    def api_labeled() -> JSONResponse:
        """Already-judged frames, most recently labeled first, so verdicts can
        be reviewed and corrected (mislabels happen -- ours included)."""
        rows = []
        for stem, meta in index.snapshot():
            if not meta.get("human_label"):
                continue
            rows.append({"name": stem, "image": f"/dataset/{stem}.jpg",
                         "verdict": meta["human_label"],
                         "labeled_at": meta.get("labeled_at", 0),
                         "reasons": meta.get("reasons", []),
                         "detections": meta.get("detections", {}),
                         "human_boxes": meta.get("human_boxes"),
                         "prelabels": meta.get("prelabels")})
        rows.sort(key=lambda r: -r["labeled_at"])
        return JSONResponse({"labeled": rows[:LABELED_PAGE_LIMIT]})

    return router
