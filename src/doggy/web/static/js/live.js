// The connection to the device: status, settings, speaker, the live picture,
// notifications, snooze and hold to talk.
import {$, $$, api, list, plural, put, say, time, toast, why} from "./core.js";
import {LOOK, SILENT_MS, stateOf} from "./state.js";
import {jpegs} from "./stream.js";

// moved: a newer page took the live picture over
// updateAt: when the update that is being installed began, on this phone's clock
export const live = {s: null, key: "loading", speaker: null, lastSeen: null, moved: false, updateAt: null};
export const hasPicture = () => !!picture.src;
const listeners = new Set();
export const onStatus = fn => listeners.add(fn);

// ---- status ----
let asking = false, turn = 0, lost = 0, heard = Date.now(), saves = 0, timer, home = true, stale = false, wake;

function tell(fresh) {
  const key = stale ? "loading" : stateOf(live.s, {silentMs: lost ? Date.now() - heard : 0, speaker: live.speaker,
    lost, updateMs: live.updateAt && Date.now() - live.updateAt});
  const was = live.key;
  live.key = key;
  if (LOOK[was].gone && !LOOK[key].gone) startPicture();
  // A connection can die without a word. Pictures come every few seconds.
  else if (stream && !live.moved && Date.now() - shownAt > STALLED_MS && !LOOK[key].stopped) startPicture();
  if (fresh || key !== was) listeners.forEach(fn => fn(live.s, key, was));
}
export async function poll(anew) {
  clearTimeout(timer);
  if (asking && !anew) return;
  asking = true;
  const before = saves, mine = ++turn;
  try {
    const s = await api("/api/status", undefined, {wait: 4000});
    if (mine !== turn) return;
    // A setting saved while this was on its way is newer than the answer.
    if (live.s && saves !== before) s.settings = live.s.settings;
    live.s = s;
    lost = 0;
    heard = Date.now();
    live.lastSeen = heard;
    live.updateAt = s.updating ? heard - s.updating.age_s * 1000 : null;
    noticeVisits(s);
  } catch {
    if (mine !== turn) return;
    lost++;
  }
  asking = stale = false;
  clearTimeout(wake);
  tell(true);
  if (Date.now() - speakerAt > 30000 && !lost) pollSpeaker();
  if (document.hidden && !notifying()) return;
  timer = setTimeout(poll, document.hidden ? 5000 : home ? 1000 : 3000);
}
/** Home shows a dog within a second; the other pages can wait a little. */
export function watchClosely(on) { home = on; if (on) poll(); }

document.addEventListener("visibilitychange", () => {
  showPicture(spot);
  if (document.hidden) { if (!notifying()) clearTimeout(timer); return; }
  // Waking up: the silence so far was this phone sleeping. What the page says
  // is from before that, so it counts for a moment only, and one failed
  // question is enough to call the device silent.
  if (live.key !== "dead") {
    const slept = live.lastSeen && Date.now() - live.lastSeen > SILENT_MS;
    heard = Date.now() - (slept ? SILENT_MS : 0);
    clearTimeout(wake);
    if (slept) wake = setTimeout(() => { stale = true; tell(true); }, 700);
  }
  poll(true);   // an answer to a question from before the sleep is old news
});

// ---- settings ----
/** Save settings. The page changes only when the device says it has them. */
export async function patch(change) {
  const settings = await api("/api/settings", change, {method: "PATCH", keepalive: true});
  saves++;
  if (live.s) live.s.settings = settings;
  tell(true);
  return settings;
}

const NOUN = {dog: "dog", cat: "cat", bird: "bird"};
/** What it reacts to: "dog", or "animal" when that is more than one kind. */
export function noun() {
  const c = live.s?.settings, l = c ? (c.alert_labels.length ? c.alert_labels : c.target_labels) : ["dog"];
  return l.length === 1 ? NOUN[l[0]] || l[0] : "animal";
}
export const aNoun = () => (noun() === "animal" ? "an " : "a ") + noun();
export const Noun = () => noun()[0].toUpperCase() + noun().slice(1);

// ---- speaker ----
let speakerAt = 0, misses = 0;
export async function pollSpeaker() {
  speakerAt = Date.now();
  let bt;
  try { bt = (await api("/api/speaker")).bluetooth; } catch { return; }
  if (!bt) return;   // a wired speaker, or Bluetooth didn't answer this time
  live.speaker = bt;
  misses = bt.connected ? 0 : misses + 1;
  // Two in a row: a speaker that wakes up reconnects within one check.
  if (misses === 2) notify("Speaker disconnected", `${bt.name} is off, so no sound can play. Turn it on and it reconnects by itself.`, "watchdoggy-speaker");
  tell();
}

// ---- notifications: each device opts in for itself ----
export const notifying = () => localStorage.doggy_notify === "1" && "Notification" in window && Notification.permission === "granted";
function notify(title, body, tag) {
  if (!notifying()) return;
  // Some browsers throw here; a failed nudge must not stop the checks.
  try { new Notification(title, {body, tag}); } catch { /* nothing to do */ }
}
let known = null;
function noticeVisits(s) {
  const ids = s.events.map(e => e.id);
  const fresh = known && s.events.find(e => !known.has(e.id) && !e.not_dog && e.age_seconds < 120);
  known = new Set(ids);
  if (fresh) notify(`${Noun()} at the counter`, `The sound played. It was ${Math.round(fresh.confidence * 100)}% sure.`, "watchdoggy-catch");
}

// ---- the live picture: one <img> that moves between places, because every
// open stream costs the detector time and the device allows four. The page
// reads the stream itself: Safari keeps a stream open for good once an <img>
// has loaded it, whatever happens to that <img> ----
const picture = new Image();
picture.alt = "Live picture of the counter";
picture.draggable = false;
const STALLED_MS = 15000;
let spot = null, stream = null, shownAt = 0, pictureAt = 0;   // shownAt also moves when a stream starts
function stopPicture() { stream?.abort(); stream = null; }
async function startPicture() {
  stopPicture();
  if (!spot || document.hidden) return;
  const mine = stream = new AbortController();
  live.moved = false;
  shownAt = Date.now();
  try {
    const r = await fetch("/stream.mjpg?raw=1", {signal: mine.signal});
    if (!r.ok) throw new Error(r.status);
    const reader = r.body.getReader(), feed = jpegs();
    for (let r; !(r = await reader.read()).done;) feed(r.value).forEach(show);
    live.moved = true;   // a newer page took it; opening the picture takes it back
  } catch {
    // Broke off, or was stopped by the page. Only the first tries again, and
    // a device that doesn't answer is tried once it does (see tell).
    if (mine === stream) setTimeout(() => { if (mine === stream && !LOOK[live.key].gone) startPicture(); }, 3000);
  }
}
function show(jpeg) {
  shownAt = pictureAt = Date.now();
  const old = picture.src;
  picture.src = URL.createObjectURL(new Blob([jpeg], {type: "image/jpeg"}));
  if (old) URL.revokeObjectURL(old);
}
export function showPicture(el) {
  const running = stream && spot && !document.hidden;
  spot = el;
  if (!el || document.hidden) return stopPicture();
  if (picture.parentNode !== el) el.prepend(picture);
  if (!running) startPicture();
}

const full = $("#full"), poly = $(".poly", full);
export const area = () => { const c = live.s?.settings; return c?.zone_enabled && c.zone_points.length > 2 ? c.zone_points : null; };
export const corners = a => a.map(p => p[0] * 640 + "," + p[1] * 480).join(" ");
let back = null;
export function openFull() {
  back = spot;
  showPicture($("#fpic"));
  if (live.moved) startPicture();
  $("#farea").hidden = !area();
  if (area()) $("polygon", poly).setAttribute("points", corners(area()));
  poly.toggleAttribute("hidden", true);
  $("#farea").setAttribute("aria-pressed", "false");
  $("#fkiosk").hidden = !$("#fall").requestFullscreen;
  count();
  full.showModal();
}
full.addEventListener("close", () => {
  hush();
  if (document.fullscreenElement) document.exitFullscreen();
  showPicture(back?.closest("[hidden]") ? null : back);
});
$("#farea").onclick = () => $("#farea").setAttribute("aria-pressed", String(!poly.toggleAttribute("hidden")));
$("#fkiosk").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("#fall").requestFullscreen();   // a <dialog> itself may not

const PLURALS = {sandwich: "sandwiches", "wine glass": "wine glasses", knife: "knives", broccoli: "broccoli"};
function count() {
  const s = live.s;
  if (!s) return;
  const speakerOff = live.speaker?.connected === false, dead = LOOK[live.key].gone;
  if (dead || speakerOff) hush();   // a disabled button never hears that it was let go
  $("#talk").disabled = dead || speakerOff;
  if (!talking) $("#talk").lastElementChild.textContent = speakerOff ? "Speaker is off" : "Hold to talk";
  if (dead) { $("#fcount").textContent = live.key === "updating" ? "Paused for the update" : `Last picture, ${time(live.lastSeen)}`; return; }
  const kinds = s.settings.target_labels, animal = kinds.length === 1 ? kinds[0] : "animal";
  const seen = [s.targets ? plural(s.targets, animal) + (s.confidence ? ` (${Math.round(s.confidence * 100)}% sure)` : "") : "", s.people ? plural(s.people, "person", "people") : ""].filter(Boolean);
  const things = (s.on_counter || []).map(i => i.count > 1 ? `${i.count} ${PLURALS[i.label] || i.label + "s"}` : `a ${i.label}`.replace(/^a (?=[aeiou])/, "an "));
  $("#fcount").textContent = [seen.length ? `In the picture: ${list(seen)}.` : "",
    s.settings.inventory_enabled && things.length ? `On the counter: ${list(things)}.` : "",
    s.fires_this_hour ? `${plural(s.fires_this_hour, "sound")} this hour.` : ""].filter(Boolean).join(" ") || "Nobody in the picture.";
}
onStatus(() => { if (full.open) count(); });

/** Temperature and speed on the picture, for whoever turned them on in
 *  Settings. A picture that is not live has no numbers. */
export function numbers() {
  const s = live.s, now = Date.now(), fresh = now - pictureAt < SILENT_MS && now - live.lastSeen < 6000;   // "Reconnecting" after 6 s
  const on = localStorage.doggy_numbers === "1" && s && fresh && !live.moved && !LOOK[live.key].stopped, fps = on && (s.fps_avg || s.fps);
  $$(".nums").forEach(e => {
    e.hidden = !on;
    put(e, on ? [s.undervolt_now ? "Low power" : "", s.temp_c == null ? "" : `${Math.round(s.temp_c)}°C`, `${fps || 0} FPS`].filter(Boolean).map(t => `<span>${t}</span>`).join("") : "");
  });
}
onStatus(numbers);

// ---- hold to talk: open only while the button is held ----
const talk = $("#talk");
let press = 0, talking = false, stopSound = () => {};
/** Every press gets a number, and letting go moves it on. So a microphone
 *  question answered after the button was released opens nothing. */
async function speak() {
  if (talking || talk.disabled) return;
  const mine = ++press;
  talking = true;
  talk.lastElementChild.textContent = "Connecting";
  let mic;
  try {
    mic = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true}});
  } catch {
    if (mine === press) hush();
    return toast(isSecureContext ? "The browser is not allowed to use the microphone" : "Talking needs the secure address, which starts with https");
  }
  const drop = () => mic.getTracks().forEach(t => t.stop());
  if (mine !== press) return drop();
  const ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws/talk");
  const audio = new (window.AudioContext || window.webkitAudioContext)();
  const source = audio.createMediaStreamSource(mic);
  // ScriptProcessorNode is deprecated but needs no extra file, and one
  // listener is all this has.
  const node = audio.createScriptProcessor(4096, 1, 1), ratio = audio.sampleRate / 16000;
  node.onaudioprocess = e => {
    if (ws.readyState !== WebSocket.OPEN) return;
    const input = e.inputBuffer.getChannelData(0), out = new Int16Array(Math.floor(input.length / ratio));
    for (let i = 0; i < out.length; i++) {
      const v = Math.max(-1, Math.min(1, input[Math.floor(i * ratio)]));
      out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    ws.send(out.buffer);
  };
  source.connect(node);
  node.connect(audio.destination);
  stopSound = () => { node.onaudioprocess = null; node.disconnect(); audio.close(); drop(); ws.onclose = null; ws.close(); };
  ws.onopen = () => {
    if (mine !== press) return;
    talk.classList.add("talking");
    talk.firstElementChild.hidden = false;
    talk.lastElementChild.textContent = "Let go to stop";
    say("Talking");
  };
  ws.onclose = e => {
    if (mine !== press) return;
    hush();
    toast(e.code === 1013 ? "Someone else is talking" : "The voice connection stopped");
  };
}
function hush() {
  press++;
  if (!talking) return;
  talking = false;
  stopSound();
  stopSound = () => {};
  talk.classList.remove("talking");
  talk.firstElementChild.hidden = true;
  talk.lastElementChild.textContent = "Hold to talk";
  say("");
}
talk.onpointerdown = e => { talk.setPointerCapture(e.pointerId); speak(); };
talk.onpointerup = talk.onpointercancel = talk.onlostpointercapture = talk.onblur = hush;
talk.oncontextmenu = e => e.preventDefault();
talk.onkeydown = e => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); if (!e.repeat) speak(); } };
talk.onkeyup = e => { if (e.key === " " || e.key === "Enter") hush(); };
document.addEventListener("visibilitychange", () => { if (document.hidden) hush(); });

// ---- snooze ----
const at = (hour, day = 0) => { const d = new Date(); d.setDate(d.getDate() + day); d.setHours(hour, 0, 0, 0); return +d; };
export function openSnooze() {
  const now = Date.now(), evening = at(18);
  const rows = [["15 minutes", now + 9e5], ["1 hour", now + 36e5],
    ...(evening - now > 45 * 6e4 ? [["Until this evening", evening]] : []),
    ["Until tomorrow morning", at(7, new Date().getHours() < 4 ? 0 : 1)]];
  $("#sn-rows").innerHTML = rows.map(([l, t]) => `<button class="row" data-until="${t}"><span class="l">${l}</span><span class="v num">${time(t)}</span></button>`).join("");
  $("#snooze").showModal();
}
$("#sn-rows").onclick = async e => {
  const b = e.target.closest("[data-until]");
  if (!b) return;
  $("#snooze").close();
  try { await api("/api/snooze", {minutes: (b.dataset.until - Date.now()) / 6e4}); poll(); }
  catch (error) { toast(`Not snoozed. ${why(error)}`); }
};
export async function endSnooze() {
  try { await api("/api/snooze/cancel", {}); poll(); }
  catch (error) { toast(`Still snoozed. ${why(error)}`); }
}

setInterval(() => { tell(false); numbers(); }, 1000);   // the silence keeps growing between answers
