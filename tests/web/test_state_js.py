"""The rules for what the dashboard says the device is doing (static/js/state.js),
run in Node. A wrong answer here is a dead device that reads "On guard"."""
import json
import shutil
import subprocess

import pytest

from doggy.web.door import STATIC_DIR

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

SETTINGS = {"safety_enabled": True, "alert_labels": ["dog"], "cooldown_max_seconds": 30,
            "max_volume": 0.8}
CALM = {"state": "IDLE", "picture_seen": True, "picture_age_s": 0.4, "armed": True,
        "snoozed_until_seconds": 0, "limit_seconds": 0, "dog_box": None,
        "boot": 4000, "settings": SETTINGS, "events": []}
BOX = [0.4, 0.4, 0.6, 0.6]


def visit(age, *, clear=None, measured=False, not_dog=False, at=5000.0):
    return {"age_seconds": age, "clear_seconds": clear, "not_dog": not_dog,
            "outcome_at": 1.0 if measured else None, "wall_time": at}


def settings(**change):
    return {"settings": {**SETTINGS, **change}}


# (name, status or None, link, expected)
CASES = [
    ("quiet kitchen", {}, {}, "guard"),
    ("no answer yet", None, {}, "loading"),
    ("a short gap keeps the last state", {}, {"silentMs": 9000}, "guard"),
    ("no answer for 11 s", {}, {"silentMs": 11000}, "dead"),
    ("never answered", None, {"silentMs": 11000}, "dead"),
    ("a dead device is never 'dog'", {"state": "CONFIRMING"}, {"silentMs": 11000}, "dead"),
    ("an update that still guards", {}, {"updateMs": 5000}, "guard"),
    ("a dog while an update is prepared", {"state": "CONFIRMING"}, {"updateMs": 5000}, "dog"),
    ("one lost request while an update is prepared", {}, {"updateMs": 5000, "silentMs": 4000, "lost": 1}, "guard"),
    ("restarting for an update", {}, {"updateMs": 30000, "silentMs": 2000, "lost": 2}, "updating"),
    ("a phone that wakes up during the restart", {}, {"updateMs": 30000, "silentMs": 11000, "lost": 1}, "updating"),
    ("shutting down for an update", {"picture_age_s": 20}, {"updateMs": 30000}, "updating"),
    ("updated, and still loading the model", {"picture_seen": False, "picture_age_s": 5}, {"updateMs": 60000}, "updating"),
    ("an update that never came back", {}, {"updateMs": 601000, "silentMs": 560000, "lost": 99}, "dead"),
    ("model still loading", {"picture_seen": False, "picture_age_s": 20}, {}, "starting"),
    ("never got a picture", {"picture_seen": False, "picture_age_s": 300}, {}, "camera"),
    ("camera froze", {"picture_age_s": 40}, {}, "camera"),
    ("frozen camera beats snoozed", {"picture_age_s": 40, "snoozed_until_seconds": 60}, {}, "camera"),
    ("snoozed", {"snoozed_until_seconds": 60, "state": "CONFIRMING"}, {}, "snoozed"),
    ("outside the schedule", {"armed": False}, {}, "offduty"),
    ("switched off", settings(safety_enabled=False), {}, "off"),
    ("switched off and snoozed", {**settings(safety_enabled=False), "snoozed_until_seconds": 60}, {}, "off"),
    ("a sound nobody can hear", settings(max_volume=0), {}, "silent"),
    ("silent at first, then louder", settings(max_volume=0, escalation_enabled=True), {}, "guard"),
    ("no animal chosen", settings(alert_labels=[]), {}, "watchonly"),
    ("speaker gone", {"state": "CONFIRMING"}, {"speaker": {"connected": False}}, "speaker"),
    ("speaker unknown", {}, {"speaker": None}, "guard"),
    ("making sure", {"state": "CONFIRMING", "dog_box": BOX}, {}, "dog"),
    ("played, dog still there", {"state": "COOLDOWN", "events": [visit(5)]}, {}, "dog"),
    ("dog left", {"state": "COOLDOWN", "events": [visit(9, clear=3, measured=True)]}, {}, "reacted"),
    ("dog left, waiting is over", {"events": [visit(9, clear=3, measured=True)]}, {}, "reacted"),
    ("restarted during a visit", {"events": [visit(40, at=3990.0)]}, {}, "guard"),
    ("left, then calm", {"events": [visit(60, clear=3, measured=True)]}, {}, "guard"),
    ("limit blocked the sound", {"state": "COOLDOWN", "limit_seconds": 900,
                                 "events": [visit(900, clear=3, measured=True)]}, {}, "limit"),
    ("limit set to 0", {"limit_seconds": None}, {}, "limit"),
    ("a false alarm is not a visit", {"events": [visit(5, not_dog=True)]}, {}, "guard"),
    ("an outcome that never came", {"events": [visit(400)]}, {}, "guard"),
]


def node(tmp_path, module, script, *args):
    """Run a script that sees the module's exports as `it`."""
    copy = tmp_path / "it.mjs"  # .mjs: Node needs no flag to load it as a module
    shutil.copyfile(STATIC_DIR / "js" / module, copy)
    out = subprocess.run(["node", "--input-type=module", "-e",
                          f"import * as it from {json.dumps(copy.as_uri())};{script}", *args],
                         capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_every_situation_gets_the_right_word(tmp_path):
    payload = [[None if s is None else {**CALM, **s}, {"silentMs": 0, "speaker": None, **link}]
               for _, s, link, _ in CASES]
    got = node(tmp_path, "state.js",
               "const got = JSON.parse(process.argv[1]).map(a => it.stateOf(...a));"
               "if (got.some(k => !it.LOOK[k])) throw new Error('a state without a look');"
               "console.log(JSON.stringify(got));", json.dumps(payload))
    wrong = {name: g for (name, _, _, want), g in zip(CASES, got) if g != want}
    assert not wrong


def test_the_stream_gives_the_same_pictures_however_it_is_cut(tmp_path):
    from doggy.web.routers.status import mjpeg_part
    # A picture may hold the boundary's own bytes.
    pictures = [b"\xff\xd8" + b"--frame\r\n" * n + bytes([n]) for n in (0, 3, 40)]
    data = b"".join(mjpeg_part(p) for p in pictures)
    got = node(tmp_path, "stream.js",
               "const data = Buffer.from(process.argv[1], 'hex'), all = [1, 7, 199, data.length].map(size => {"
               "  const feed = it.jpegs(), out = [];"
               "  for (let i = 0; i < data.length; i += size) out.push(...feed(new Uint8Array(data.subarray(i, i + size))));"
               "  return out.map(p => Buffer.from(p).toString('hex')); });"
               "let gaveUp = false; try { it.jpegs()(new Uint8Array(3e6)); } catch { gaveUp = true; }"
               "console.log(JSON.stringify({all, gaveUp}));", data.hex())
    assert got["all"] == [[p.hex() for p in pictures]] * 4
    assert got["gaveUp"]  # another kind of stream must not fill the memory
