from __future__ import annotations

import threading
from typing import Callable

from fastapi import APIRouter, HTTPException, Request
from fastapi import status as http_status
from pydantic import ValidationError

from doggy.core.config import TunableSettings
from doggy.core.runtime import RuntimeSettings
from doggy.core.settings_store import read_changelog
from doggy.events.store import EventStore

# Starlette renamed HTTP_422_UNPROCESSABLE_ENTITY -> _CONTENT (0.47); accept either
# (prefer the new name so current Starlette doesn't emit a deprecation warning).
_HTTP_422 = getattr(http_status, "HTTP_422_UNPROCESSABLE_CONTENT", None) or getattr(
    http_status, "HTTP_422_UNPROCESSABLE_ENTITY", 422
)


def build_router(runtime: RuntimeSettings, save_env: Callable[..., object],
                 event_store: EventStore) -> APIRouter:
    """``save_env(tunable, changed_by=..., old=...)`` persists tunables --
    settings_store.save_tunables in production (settings.json + change log);
    the keyword name is historical, from when this rewrote .env."""
    router = APIRouter()
    # Two changes at once must not start from the same old settings.
    changing = threading.Lock()

    @router.patch("/api/settings")
    def api_patch(patch: dict, request: Request) -> dict:
        who = request.client.host if request.client else "unknown"
        with changing:
            current = runtime.get()
            merged = {**current.model_dump(), **patch}
            try:
                updated = TunableSettings(**merged)
            except ValidationError as exc:
                raise HTTPException(status_code=_HTTP_422, detail=str(exc)) from exc
            # Persist immediately: the appliance restarts ITSELF now (self-
            # updates), and a live-only change was silently reverted by the
            # next restart. A toggle the user flipped must survive the
            # machine's own maintenance. Attributed to the client so "who slid
            # certainty to 0.95" is answerable (Sep 2026: it wasn't). Saved
            # BEFORE it goes live: a full disk must not leave the detector on
            # settings the page reports as refused.
            save_env(updated, changed_by=who, old=current)
            runtime.update(updated)
            event_store.set_retention(updated.event_retention_max,
                                      updated.event_retention_days,
                                      updated.clip_retention)
        return updated.model_dump(mode="json")

    @router.get("/api/settings/history")
    def api_history(limit: int = 50) -> list[dict]:
        """Recent settings changes, newest first: ts, key, old, new, by."""
        return read_changelog(limit=max(1, min(limit, 500)))

    return router
