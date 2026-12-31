from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.websockets import WebSocketClose

from doggy.reaction.dataset import DatasetCapture
from doggy.reaction.sound import Alerter
from doggy.core.config import Settings
from doggy.events.store import EventStore
from doggy.decision.gate import FireGate
from doggy.core.runtime import RuntimeSettings
from doggy.core.status import FrameBuffer, StatusStore
from doggy.web.door import STATIC_DIR, create_door_app
from doggy.core.settings_store import save_tunables
from doggy.web.sidecar_index import SidecarIndex
from doggy.web.routers import dataset as dataset_router
from doggy.web.routers.dataset.sidecars import false_alarms
from doggy.web.routers import events, snooze, soothing, sounds, speaker, talk, wifi
from doggy.web.routers import settings as settings_router
from doggy.web.routers import status as status_router
from doggy.web.routers import training as training_router

# A browser runs a module only when its type is right, and the type table
# comes from the host system.
mimetypes.add_type("text/javascript", ".js")
# Ask every time (a 304 is tiny): a page from one release with scripts from
# another, after a self-update, breaks in ways nobody can debug.
_REVALIDATE = {"Cache-Control": "no-cache"}


class _Static(StaticFiles):
    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(_REVALIDATE)
        return response


class _OwnPageOnly:
    """Refuses a change, or a talk socket, that another website sends.

    A browser names the page behind both in `Origin`. The trainer and other
    scripts send no `Origin` and pass. Nothing here may be shown inside another
    website either: a click there would count as the user's.
    """
    # ponytail: trusts Host, so on plain http a site that points its own name at
    # the Pi (DNS rebinding) still passes; https refuses the wrong name. A list
    # of allowed host names would close it.

    def __init__(self, app) -> None:
        self._app = app

    async def __call__(self, scope, receive, send) -> None:
        # A websocket has no method, so it is checked too.
        if scope["type"] != "lifespan" and scope.get("method") not in ("GET", "HEAD", "OPTIONS"):
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if origin is not None and origin.partition("://")[2] != headers.get("host"):
                refuse = (WebSocketClose(1008) if scope["type"] == "websocket"
                          else JSONResponse({"detail": "sent by another website"}, 403))
                return await refuse(scope, receive, send)

        async def unframed(message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Content-Security-Policy"] = "frame-ancestors 'none'"
            await send(message)

        await self._app(scope, receive, unframed)


def create_app(settings: Settings, runtime: RuntimeSettings,
               annotated_buffer: FrameBuffer, status: StatusStore, alerter: Alerter,
               event_store: EventStore, gate: FireGate,
               dataset: DatasetCapture | None = None,
               save_env: Callable[..., object] = save_tunables,
               index_refresh: bool = True) -> FastAPI:
    # `dataset` is unused since the web layer reads sidecars via the shared
    # SidecarIndex; the parameter stays so the composition root's (and the
    # tests') call shape is stable.
    _ = dataset
    # One index for every dataset/training view: per-request re-parsing of
    # thousands of sidecars is what made those pages take ~10s on the Pi.
    sidecar_index = SidecarIndex(settings.dataset_dir)
    if index_refresh:
        # Cold build (~15s at 50k sidecars) and the daily re-stat happen on
        # a low-priority thread, never on a request; tests pass False so a
        # write is visible to the very next request.
        sidecar_index.start(lambda rows: event_store.restore_not_dog(false_alarms(rows)))
    app = FastAPI(title="doggy")
    app.add_middleware(_OwnPageOnly)

    # The dashboard is one page; the browser reads the address to pick a view.
    @app.get("/")
    @app.get("/visits")
    @app.get("/visits/{id}")
    @app.get("/label")
    @app.get("/review")  # legacy alias: old bookmarks keep working
    @app.get("/training")
    @app.get("/settings")
    @app.get("/settings/{group}")
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers=_REVALIDATE)

    app.mount("/static", _Static(directory=STATIC_DIR), name="static")

    @app.get("/ca.pem")
    def ca_cert() -> FileResponse:
        # Public material: lets each device trust the home CA once, after
        # which the dashboard shows a normal padlock (no warnings).
        if settings.ca_cert and Path(settings.ca_cert).is_file():
            return FileResponse(settings.ca_cert, media_type="application/x-pem-file",
                                filename="watchdoggy-ca.pem")
        raise HTTPException(status_code=404, detail="not set up")

    @app.get("/ping")
    def ping() -> Response:
        # Cross-origin trust probe target for the onboarding door (web/door.py):
        # an http door page fetches this over https to test whether the CA is
        # trusted, so it needs the same CORS header the door's own /ping carries.
        return Response(status_code=204, headers={"Access-Control-Allow-Origin": "*"})

    app.include_router(
        status_router.build_router(runtime, annotated_buffer, status, event_store,
                                   settings.jobs_dir))
    app.include_router(settings_router.build_router(runtime, save_env, event_store))
    app.include_router(events.build_router(settings, event_store))
    app.include_router(sounds.build_router(settings, runtime, alerter))
    app.include_router(soothing.build_router(settings))
    app.include_router(snooze.build_router(gate))
    app.include_router(talk.build_router(runtime))
    app.include_router(speaker.build_router())
    app.include_router(wifi.build_router())
    app.include_router(dataset_router.build_router(settings, event_store,
                                                   sidecar_index))
    app.include_router(training_router.build_router(settings, sidecar_index))

    return app


def serve(settings: Settings, runtime: RuntimeSettings,
          annotated_buffer: FrameBuffer, status: StatusStore, alerter: Alerter,
          event_store: EventStore, gate: FireGate,
          dataset: DatasetCapture | None = None) -> None:
    import logging
    import threading

    import uvicorn

    app = create_app(settings, runtime, annotated_buffer, status, alerter, event_store,
                     gate, dataset)
    # TLS is all-or-nothing: with only one of cert/key set we serve plain http.
    if not (settings.ssl_cert and settings.ssl_key):
        uvicorn.run(app, host=settings.web_host, port=settings.web_port,
                    log_level="warning")
        return

    # TLS configured: the dashboard moves to https on ssl_port, and the plain
    # web_port keeps serving the onboarding door so old bookmarks still land
    # somewhere useful. The door is intentionally unauthenticated -- it only
    # serves public material and a trust probe (see web/door.py).
    door = create_door_app(settings)
    threading.Thread(
        target=lambda: uvicorn.run(door, host=settings.web_host,
                                   port=settings.web_port, log_level="warning"),
        daemon=True,
    ).start()
    logging.getLogger("doggy").info(
        "dashboard https on port %d; onboarding door http on port %d",
        settings.ssl_port, settings.web_port)
    uvicorn.run(app, host=settings.web_host, port=settings.ssl_port,
                log_level="warning", ssl_certfile=str(settings.ssl_cert),
                ssl_keyfile=str(settings.ssl_key))
