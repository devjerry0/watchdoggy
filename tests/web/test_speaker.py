
from doggy.web.routers import speaker


class _Done:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout


def test_get_parses_wpctl_volume(monkeypatch):
    monkeypatch.setattr(speaker.subprocess, "run",
                        lambda *a, **k: _Done(0, "Volume: 0.75\n"))
    assert speaker._get() == 0.75


def test_get_handles_muted_suffix(monkeypatch):
    monkeypatch.setattr(speaker.subprocess, "run",
                        lambda *a, **k: _Done(0, "Volume: 1.00 [MUTED]\n"))
    assert speaker._get() == 1.0


def test_get_returns_none_when_wpctl_absent(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("wpctl")
    monkeypatch.setattr(speaker.subprocess, "run", boom)
    assert speaker._get() is None


def test_set_clamps_and_reports_success(monkeypatch):
    calls = {}

    def fake_run(cmd, **k):
        calls["cmd"] = cmd
        return _Done(0)

    monkeypatch.setattr(speaker.subprocess, "run", fake_run)
    assert speaker._set(1.5) is True                 # clamped, still succeeds
    assert calls["cmd"][:3] == ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@"]
    assert calls["cmd"][3] == "1.000"


def test_set_returns_false_on_error(monkeypatch):
    monkeypatch.setattr(speaker.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert speaker._set(0.5) is False


INFO = """Device 74:68:59:84:A9:D3 (public)
\tName: JBL Go 5
\tPaired: yes
\tTrusted: yes
\tConnected: %s
"""


def _bluez(monkeypatch, tmp_path, stdout, unit="Environment=DOGGY_BT_MAC=74:68:59:84:A9:D3\n"):
    (tmp_path / "doggy-bt.service").write_text(unit)
    monkeypatch.setattr(speaker, "_BT_UNIT", tmp_path / "doggy-bt.service")
    calls = []
    monkeypatch.setattr(speaker.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd) or _Done(0, stdout))
    return calls


def test_bluetooth_reports_the_configured_speaker(monkeypatch, tmp_path):
    calls = _bluez(monkeypatch, tmp_path, INFO % "no")
    assert speaker._bluetooth() == {"name": "JBL Go 5", "connected": False}
    assert calls == [["bluetoothctl", "info", "74:68:59:84:A9:D3"]]
    _bluez(monkeypatch, tmp_path, INFO % "yes")
    assert speaker._bluetooth() == {"name": "JBL Go 5", "connected": True}


def test_no_warning_without_a_bluetooth_speaker(monkeypatch, tmp_path):
    monkeypatch.setattr(speaker, "_BT_UNIT", tmp_path / "missing.service")
    assert speaker._bluetooth() is None


def test_a_failed_bluez_query_is_unknown_not_disconnected(monkeypatch, tmp_path):
    _bluez(monkeypatch, tmp_path, "Failed to connect to bluetoothd\n")
    assert speaker._bluetooth() is None

    def hang(*a, **k):
        raise speaker.subprocess.TimeoutExpired("bluetoothctl", 3)
    monkeypatch.setattr(speaker.subprocess, "run", hang)
    assert speaker._bluetooth() is None
