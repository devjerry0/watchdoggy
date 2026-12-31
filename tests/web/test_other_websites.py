import pytest
from fastapi import WebSocketDisconnect

from doggy.web.routers import talk

from .conftest import client

OTHER = ["https://evil.example", "http://testserver:9000", "http://testserver.evil.example",
         "null", ""]


@pytest.mark.parametrize("origin", OTHER)
def test_another_website_cannot_change_anything(tmp_path, origin):
    c, _, alerter = client(tmp_path)
    changing = [(method, path) for path, methods in c.app.openapi()["paths"].items()
                for method in methods if method != "get"]
    assert ("post", "/api/events/clear") in changing and len(changing) > 15
    for method, path in changing:
        assert c.request(method, path, headers={"Origin": origin}).status_code == 403, path
    assert alerter.calls == 0


def test_the_app_and_scripts_can(tmp_path):
    c, _, _ = client(tmp_path)
    for headers in ({"Origin": "http://testserver"}, {}):  # the trainer sends no Origin
        assert c.post("/api/events/clear", headers=headers).status_code == 200


def test_reading_stays_open(tmp_path):
    # The onboarding door lives on another port and probes /ping from there.
    c, _, _ = client(tmp_path)
    assert c.get("/ping", headers={"Origin": "http://testserver:8000"}).status_code == 204


def test_another_website_cannot_show_the_app_inside_its_own_page(tmp_path):
    c, _, _ = client(tmp_path)
    for path in ("/", "/settings/schedule", "/static/index.html", "/docs", "/api/status"):
        assert c.get(path).headers["content-security-policy"] == "frame-ancestors 'none'"


def test_another_website_cannot_talk(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(talk, "_spawn_player", spawned.append)
    c, _, _ = client(tmp_path)
    with pytest.raises(WebSocketDisconnect) as refused:
        with c.websocket_connect("/ws/talk", headers={"Origin": "https://evil.example"}):
            pass
    assert refused.value.code == 1008 and not spawned
    with c.websocket_connect("/ws/talk", headers={"Origin": "http://testserver"}):
        pass
    assert len(spawned) == 1
