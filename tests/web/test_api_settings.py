from doggy.core.config import Settings
from doggy.core.runtime import RuntimeSettings
from doggy.core.status import FrameBuffer, StatusStore
from doggy.decision.gate import FireGate
from doggy.events.store import EventStore
from doggy.reaction.sound import FakeAlerter
from doggy.web import create_app
from fastapi.testclient import TestClient

from .conftest import _app_with_store, _seeded_store, client


def test_status_returns_settings_and_state(tmp_path):
    c, _, _ = client(tmp_path)
    r = c.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["state"] == "IDLE"
    assert body["settings"]["confidence"] == 0.55


def test_patch_updates_runtime(tmp_path):
    c, runtime, _ = client(tmp_path)
    r = c.patch("/api/settings", json={"confidence": 0.8})
    assert r.status_code == 200
    assert runtime.get().confidence == 0.8
    assert c.get("/api/status").json()["settings"]["confidence"] == 0.8


def test_patch_rejects_invalid(tmp_path):
    c, _, _ = client(tmp_path)
    r = c.patch("/api/settings", json={"window_m": 9, "window_n": 3})
    assert r.status_code == 422


def test_status_exposes_armed_fields(tmp_path):
    c, _, _ = client(tmp_path)
    body = c.get("/api/status").json()
    assert body["armed"] is True             # default: no schedule -> always armed
    assert body["next_change_seconds"] is None
    assert body["settings"]["schedule_enabled"] is False
    assert body["settings"]["armed_windows"] == []


def test_patch_armed_windows_round_trips(tmp_path):
    c, runtime, _ = client(tmp_path)
    win = [{"days": [0, 1, 2, 3, 4], "start": "21:00", "end": "07:00"}]
    r = c.patch("/api/settings", json={"schedule_enabled": True, "armed_windows": win})
    assert r.status_code == 200
    assert runtime.get().schedule_enabled is True
    assert c.get("/api/status").json()["settings"]["armed_windows"] == win


def test_patch_rejects_bad_armed_window(tmp_path):
    c, _, _ = client(tmp_path)
    bad = [{"days": [0], "start": "24:61", "end": "07:00"}]
    assert c.patch("/api/settings", json={"armed_windows": bad}).status_code == 422


def test_test_sound_triggers_alerter(tmp_path):
    c, _, alerter = client(tmp_path)
    assert c.post("/api/test-sound").status_code == 200
    assert alerter.calls == 1


def test_save_persists(tmp_path):
    saved = {}
    c, _, _ = client(tmp_path, saved=saved)
    c.patch("/api/settings", json={"confidence": 0.65})
    assert saved["confidence"] == 0.65


def test_new_limits_reach_the_visits_at_once(tmp_path):
    store, ids = _seeded_store(tmp_path, 3)
    c = _app_with_store(tmp_path, store)
    assert c.patch("/api/settings", json={"event_retention_max": 2,
                                          "event_retention_days": 0}).status_code == 200
    store.prune()
    assert [e.id for e in store.list()] == ids[:0:-1]


def test_patch_alone_persists(tmp_path):
    # The appliance restarts itself for self-updates: a live-only change
    # would be silently reverted, so every patch persists on the spot.
    saved = {}
    c, _, _ = client(tmp_path, saved=saved)
    c.patch("/api/settings", json={"soothing_enabled": True})
    assert saved["soothing_enabled"] is True


def test_write_env_preserves_structural_keys(tmp_path):
    from doggy.web.envfile import _write_env
    from doggy.core.config import TunableSettings
    env = tmp_path / ".env"
    env.write_text("DOGGY_CAMERA_INDEX=1\nDOGGY_CONFIDENCE=0.55\n# comment\n")
    _write_env(TunableSettings(confidence=0.7), path=env)
    text = env.read_text()
    assert "DOGGY_CAMERA_INDEX=1" in text
    assert "DOGGY_CONFIDENCE=0.7" in text
    assert "# comment" in text


def test_write_env_roundtrips_zone_points(tmp_path, monkeypatch):
    from doggy.web.envfile import _write_env
    from doggy.core.config import Settings, TunableSettings
    env = tmp_path / ".env"
    env.write_text("DOGGY_CAMERA_INDEX=0\n")
    _write_env(TunableSettings(zone_enabled=True,
                               zone_points=[(0.1, 0.2), (0.3, 0.4), (0.5, 0.1)]), env)
    text = env.read_text()
    assert "DOGGY_ZONE_POINTS=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.1]]" in text
    assert "DOGGY_CAMERA_INDEX=0" in text            # structural key preserved
    # and it re-parses:
    monkeypatch.chdir(tmp_path)
    s = Settings(_env_file=str(env))
    assert s.zone_points == [(0.1, 0.2), (0.3, 0.4), (0.5, 0.1)]


def test_patch_rejects_disarming_confidence(tmp_path):
    c, runtime, _ = client(tmp_path)
    r = c.patch("/api/settings", json={"confidence": 0.95})
    assert r.status_code == 422 and "never fire" in r.text
    assert runtime.get().confidence == 0.55          # unchanged, not persisted


def test_patch_persists_to_settings_json_with_attribution_and_leaves_env_alone(tmp_path, monkeypatch):
    # The real saver: settings.json + one change-log line per changed key,
    # attributed to the client; .env is structural-only and untouched.
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("DOGGY_CAMERA_INDEX=0\nDOGGY_CONFIDENCE=0.55\n")
    from doggy.core.settings_store import save_tunables
    settings = Settings(event_log_dir=tmp_path)
    runtime = RuntimeSettings(settings.tunable())
    store = EventStore(tmp_path, 100, 0)
    app = create_app(settings, runtime, FrameBuffer(), StatusStore(), FakeAlerter(),
                     store, FireGate(runtime), save_env=save_tunables, index_refresh=False)
    c = TestClient(app)
    assert c.patch("/api/settings", json={"confidence": 0.7}).status_code == 200
    import json
    assert json.loads((tmp_path / "settings.json").read_text())["tunables"]["confidence"] == 0.7
    assert (tmp_path / ".env").read_text() == "DOGGY_CAMERA_INDEX=0\nDOGGY_CONFIDENCE=0.55\n"
    hist = c.get("/api/settings/history?limit=5").json()
    assert hist[0]["key"] == "confidence" and hist[0]["old"] == 0.55 and hist[0]["new"] == 0.7
    assert hist[0]["by"] == "testclient"
    assert len(c.get("/api/settings/history?limit=50").json()) == 1


def test_a_change_that_cannot_be_saved_does_not_go_live(tmp_path):
    from fastapi.testclient import TestClient
    from doggy.core.config import Settings
    from doggy.core.runtime import RuntimeSettings
    from doggy.core.status import FrameBuffer, StatusStore
    from doggy.decision.gate import FireGate
    from doggy.events.store import EventStore
    from doggy.reaction.sound import FakeAlerter
    from doggy.web import create_app

    def full_disk(*a, **k):
        raise OSError("no space left on device")

    settings = Settings(event_log_dir=tmp_path, confidence=0.6)
    runtime = RuntimeSettings(settings.tunable())
    app = create_app(settings, runtime, FrameBuffer(), StatusStore(), FakeAlerter(),
                     EventStore(tmp_path, 100, 0), FireGate(runtime),
                     save_env=full_disk, index_refresh=False)
    c = TestClient(app, raise_server_exceptions=False)
    assert c.patch("/api/settings", json={"confidence": 0.8}).status_code == 500
    assert runtime.get().confidence == 0.6


def test_status_says_how_old_the_picture_is(tmp_path):
    c, _, _ = client(tmp_path)
    s = c.get("/api/status").json()
    assert s["picture_seen"] is False and s["picture_age_s"] >= 0
    assert s["events_rev"] > 0 and s["boot"] > 0 and s["limit_seconds"] == 0.0
