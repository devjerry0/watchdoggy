// Settings: groups of rows, the schedules and the watch area.
import {$, $$, api, ask, CHEV, cropped, esc, plural, put, size, time, toast, wide, why} from "./core.js";
import {aNoun, area, corners, live, noun, notifying, numbers, onStatus, patch, pollSpeaker, showPicture} from "./live.js";
import {deleteAllVisits, lab, onVisits, soundName, visits} from "./home.js";
import {bindRows, drawRows} from "./rows.js";
import {LOOK} from "./state.js";

const S = () => live.s.settings, AN = () => aNoun().replace("a", "A");
const x = {};   // answers this page alone needs: volume, wifi, sounds, tracks, photos, training
const load = (key, path) => api(path).then(d => { x[key] = d; refresh(); }).catch(() => {});

// ---- values that are more than one stored setting ----
const LEVELS = {Careful: .7, Balanced: .6, Quick: .5}, ANIMALS = ["dog", "cat", "bird"];
const doing = a => S().alert_labels.includes(a) ? "play" : S().target_labels.includes(a) ? "show" : "ignore";
const VIRTUAL = {
  level: () => Object.keys(LEVELS).find(n => LEVELS[n] === S().confidence) || "",
  dog: () => doing("dog"), cat: () => doing("cat"), bird: () => doing("bird"),
  volume: () => x.volume?.volume ?? 0,
  notify: notifying,
  update: () => x.training?.settings?.auto_update !== false,
  numbers: () => localStorage.doggy_numbers === "1",
};
const val = k => VIRTUAL[k] ? VIRTUAL[k]() : S()[k];

// One at a time: a change starts from what the one before it saved.
// A page that closes can't wait, so what the steppers still hold goes at once.
let line = Promise.resolve(), closing = false;
const inTurn = fn => closing ? fn() : line = line.catch(() => {}).then(fn);
addEventListener("pagehide", () => { closing = true; });
addEventListener("pageshow", () => { closing = false; });
// The browser's question about notifications has to follow the tap directly.
const save = (k, v) => k === "notify" ? setNotify(v) : inTurn(() => store(k, v));
async function store(k, v) {
  const c = S();
  if (k === "level") return patch({confidence: LEVELS[v]});
  if (ANIMALS.includes(k)) {
    const now = Object.fromEntries(ANIMALS.map(a => [a, a === k ? v : doing(a)]));
    const watched = ANIMALS.filter(a => now[a] !== "ignore");
    if (!watched.length) throw Object.assign(new Error("It has to look for at least one animal"), {status: 422});
    return patch({target_labels: watched, alert_labels: ANIMALS.filter(a => now[a] === "play")});
  }
  if (k === "volume") {
    const r = await api("/api/speaker-volume", {volume: v});
    if (!r.ok) throw Object.assign(new Error("The speaker did not take it"), {status: 500});
    x.volume = {volume: v};
    return;
  }
  if (k === "update") { x.training = {...x.training, ...await api("/api/training/settings", {auto_update: v})}; return; }
  if (k === "numbers") { localStorage.doggy_numbers = v ? "1" : ""; return numbers(); }
  // Pairs that only make sense in order move together.
  const change = {[k]: v};
  if (k === "cooldown_min_seconds" && v > c.cooldown_max_seconds) change.cooldown_max_seconds = v;
  if (k === "cooldown_max_seconds" && v < c.cooldown_min_seconds) change.cooldown_min_seconds = v;
  if (k === "window_m" && v > c.window_n) change.window_n = v;
  if (k === "window_n" && v < c.window_m) change.window_m = v;
  return patch(change);
}
async function setNotify(on) {
  const no = text => { throw Object.assign(new Error(text), {status: 400}); };
  if (!on) { localStorage.removeItem("doggy_notify"); return; }
  if (!window.isSecureContext) no("Notifications need the secure address, which starts with https");
  if (!("Notification" in window)) no("This browser has no notifications for web pages");
  if (await Notification.requestPermission() !== "granted") no("The browser is not allowed to show notifications");
  localStorage.doggy_notify = "1";
}

// ---- what the levels would have done ----
const recent = () => visits.filter(v => !v.not_dog).slice(0, 14);
const pc = v => Math.round(v * 100);
function verdict(level) {
  const l = recent(), missed = l.filter(v => pc(v.confidence) < pc(level)).length;
  return !l.length ? "No visits are saved to compare with."
    : missed ? `At this level it would have missed ${missed} of your last ${plural(l.length, "visit")}, shown in gray.`
    : `At this level it would have caught all ${l.length} of your last visits.`;
}
const strip = () => `<div class="row strip"><div class="ps" aria-hidden="true">${recent().map(v => `<span class="crop ${pc(v.confidence) < pc(S().confidence) ? "miss" : ""}" data-sure="${pc(v.confidence)}">${cropped(v.photo, v.box, 1, .5)}</span>`).join("")}</div><p id="verdict" role="status">${verdict(S().confidence)}</p></div>`;
function lastTest() {
  const c = S().confidence, h = x.training?.last_deploy?.summary?.ncnn_truth?.[c]?.heldout;
  if (!h) return `It reacts when it is at least ${pc(c)}% sure.`;
  return `At ${pc(c)}% it caught ${h.caught} of ${h.caught + h.missed} dogs in the last test, with ${plural(h.false_fires, "false alarm")}.`;
}

// ---- schedules ----
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], clock = t => time(new Date(`2000-01-01T${t}`));
const schedule = key => S()[key].map((w, i) => ({html: `<div class="gap"></div><div class="rows" data-window="${key}" data-i="${i}">
  <div class="daychips" role="group" aria-label="Days">${DAYS.map((d, n) => `<button type="button" data-day="${n}" aria-pressed="${w.days.includes(n)}">${d}</button>`).join("")}</div>
  <div class="row"><label class="l" for="${key}${i}a">From</label><input type="time" id="${key}${i}a" data-edge="start" value="${w.start}"></div>
  <div class="row"><label class="l" for="${key}${i}b">Until<small data-next ${w.end <= w.start ? "" : "hidden"}>The next day</small></label><input type="time" id="${key}${i}b" data-edge="end" value="${w.end}"></div>
  <button class="row act" data-remove>Remove these times</button></div>`}));
const add = key => ({rows: [{is: "act", k: "add:" + key, l: "Add times"}]});
function sayTimes(on, windows) {
  if (!on || !windows.length) return "";
  if (windows.length > 1) return plural(windows.length, "set") + " of times";
  return `${clock(windows[0].start)} to ${clock(windows[0].end)}`;
}
const storeWindows = (key, edit, el) => inTurn(async () => {
  const windows = S()[key].map(w => ({...w, days: [...w.days]}));
  const rest = () => JSON.stringify([{...S(), [key]: 0}, x]), was = rest(), drawn = html() === last;
  let redraw = !el;
  if (edit(windows) === false) return;
  own = true;
  try { await patch({[key]: windows}); } catch (e) { toast(`Not saved. ${why(e)}`); redraw = true; } finally { own = false; }
  if (redraw || !el.isConnected) return refresh(true);
  drawBar();
  last = drawn && rest() === was ? html() : "";   // something else changed too: draw it at the next quiet moment
});
/** Add or remove times. The others get new numbers, so no tap counts until
 *  they are drawn again. */
const changeWindows = async (key, edit) => {
  body.inert = true;
  try { await storeWindows(key, edit); } finally { body.inert = false; }
};
/** Change one window, `w`, and leave its fields as they are: the browser
 *  reports each typed part of a time as a change, and a fresh field would
 *  take the minutes as hours. */
const changeWindow = (w, edit) => storeWindows(w.dataset.window, l => {
  const on = l[w.dataset.i];
  if (edit(on) === false) return false;
  $("[data-next]", w).hidden = on.end > on.start;
  $$("[data-day]", w).forEach(b => b.setAttribute("aria-pressed", on.days.includes(+b.dataset.day)));
}, w);

// ---- the groups ----
const ACT = [["play", "Play the sound"], ["show", "Show it only"], ["ignore", "Ignore"]];
const signal = d => d >= -60 ? "Strong" : d >= -70 ? "Good" : d >= -78 ? "Weak" : "Very weak";
const GROUPS = [
  {id: "dogs", t: () => noun() === "dog" ? "Dogs and sensitivity" : "Animals and sensitivity", v: () => VIRTUAL.level() || pc(S().confidence) + "%", b: () => [
    {rows: [{is: "seg", k: "level", l: "Sensitivity", o: Object.keys(LEVELS)}, {html: strip()},
      // Above 85% real dogs never score high enough, so the server refuses it.
      {is: "range", k: "confidence", l: "How sure it must be", min: 30, max: 85}], f: lastTest()},
    {h: "When it sees", rows: ANIMALS.map(a => ({is: "select", k: a, l: "A " + a, o: ACT}))},
    {h: "Timing", rows: [
      {is: "step", k: "confirm_seconds", l: "How long it must stay", unit: " s", by: .1, min: 0, max: 5},
      {is: "step", k: "cooldown_min_seconds", l: "Shortest wait between sounds", unit: " s", by: 1, min: 0, max: 60},
      {is: "step", k: "cooldown_max_seconds", l: "Longest wait between sounds", unit: " s", by: 1, min: 0, max: 120},
      {is: "step", k: "max_fires_per_hour", l: "Most sounds in an hour", by: 1, min: 0, max: 60}],
     f: "After the last sound of the hour it stays quiet, and Home says until when. At 0 it never plays."},
    {rows: [{is: "switch", k: "person_suppression_enabled", l: "Ignore people", d: "A person mistaken for a dog sets nothing off."},
      {is: "more", l: "Fine-tuning", rows: [
        {is: "range", k: "zone_overlap", l: "How much of the animal must be in the watch area", min: 0, max: 100},
        {is: "step", k: "window_m", l: "Checks that must agree", by: 1, min: 1, max: 10},
        {is: "step", k: "window_n", l: "Out of the last checks", by: 1, min: 1, max: 10},
        {is: "step", k: "detect_interval_seconds", l: "Time between checks", unit: " s", by: .1, min: 0, max: 3},
        {is: "range", k: "person_iou_threshold", l: "Overlap that makes a dog count as a person", min: 0, max: 100},
        {is: "step", k: "person_memory_seconds", l: "Remember where people stood", unit: " s", by: .5, min: 0, max: 10},
        {is: "switch", k: "oversize_suppression_enabled", l: "Ignore very large shapes", d: "They are people bending over."},
        {is: "range", k: "oversize_area_ceiling", l: "Largest believable dog, share of the picture", min: 5, max: 50}]}]}]},
  {id: "sounds", t: () => "Sounds", load: () => load("sounds", "/api/sounds"),
   v: () => `${S().selected_sound === "random" ? "Random" : soundName(S().selected_sound)}, ${pc(S().max_volume)}%`, b: () => [
    {rows: [{is: "pick", k: "selected_sound", v: "random", l: "Random", d: "A different one each time"},
      ...(x.sounds?.sounds || []).map(f => ({is: "pick", k: "selected_sound", v: f, l: esc(soundName(f)), d: result(f)}))],
     f: "It worked when the dog left within 15 seconds and took nothing."},
    {rows: [{is: "range", k: "max_volume", l: "Loudness", min: 0, max: 100},
      {is: "switch", k: "escalation_enabled", l: "Louder each time", d: "Plays again, louder, while the dog stays."},
      {is: "act", k: "test", l: "Play a test", d: "On the speaker, at this loudness"}]},
    {rows: [{is: "file", k: "sound", l: "Add a sound", d: "WAV, MP3 or OGG", accept: ".wav,.mp3,.ogg,audio/*"}]}]},
  {id: "speaker", t: () => "Speaker and voice", load: () => { pollSpeaker(); return load("volume", "/api/speaker-volume"); },
   v: () => [live.speaker ? live.speaker.connected ? "Connected" : "Disconnected" : "", x.volume?.volume != null ? pc(x.volume.volume) + "%" : ""].filter(Boolean).join(", "), b: () => [
    {rows: [live.speaker && {is: "value", l: esc(live.speaker.name), v: live.speaker.connected ? "Connected" : "Disconnected"},
      x.volume?.volume != null && {is: "range", k: "volume", l: "Speaker volume", min: 0, max: 100},
      {is: "range", k: "talk_volume", l: "Your voice", min: 0, max: 100}],
     f: "Speaker volume changes everything the speaker plays. Your voice changes only Hold to talk, which is in the full-screen live picture."}]},
  {id: "schedule", t: () => "Schedule", v: () => sayTimes(S().schedule_enabled, S().armed_windows) || "Always on guard", b: () => [
    {rows: [{is: "switch", k: "schedule_enabled", l: "Only at set times"}],
     f: S().schedule_enabled && !S().armed_windows.length ? "No times are set yet, so it stays on guard all day." : "Outside these times it still watches and plays no sound."},
    ...(S().schedule_enabled ? [...schedule("armed_windows"), add("armed_windows")] : [])]},
  {id: "calm", t: () => "Calm music", load: () => load("tracks", "/api/soothing"), v: () => !S().soothing_enabled ? "Off" : live.s.soothing_track ? "Playing" : "On", b: () => [
    {rows: [{is: "switch", k: "soothing_enabled", l: "Play calm music", d: S().soothing_enabled ? live.s.soothing_track ? `Now playing: ${esc(soundName(live.s.soothing_track))}` : "Nothing is playing right now." : `The sound for the ${noun()} still interrupts it.`},
      {is: "range", k: "soothing_volume", l: "Loudness", min: 0, max: 100},
      {is: "step", k: "soothing_resume_seconds", l: `Start again after ${aNoun()}`, unit: " s", by: 5, min: 0, max: 300},
      {is: "switch", k: "soothing_schedule_enabled", l: "Only at set times"}],
     f: S().soothing_schedule_enabled && !S().soothing_windows.length ? "No times are set yet, so it can play all day." : ""},
    ...(S().soothing_schedule_enabled ? [...schedule("soothing_windows"), add("soothing_windows")] : []),
    {h: "Tracks", rows: [...(x.tracks?.tracks || []).map(t => ({html: `<div class="row"><span class="l">${esc(soundName(t.name))}<small>${size(t.size)}</small></span><button class="del" data-track="${esc(t.name)}" aria-label="Delete ${esc(soundName(t.name))}">Delete</button></div>`})),
      {is: "file", k: "track", l: "Add a track", d: "MP3, WAV, FLAC or OGG", accept: ".mp3,.wav,.flac,.ogg,audio/*"}],
     f: x.tracks ? `${size(x.tracks.total_bytes)} of ${size(x.tracks.limit_bytes)} used.` : ""}]},
  {gap: 1, id: "area", t: () => "Watch area", v: () => area() ? "Part of the picture" : "Whole picture"},
  {id: "visits", t: () => "Visits and alerts", load: () => load("photos", "/api/dataset"), v: () => S().event_retention_days ? `Kept ${plural(S().event_retention_days, "day")}` : "Kept", b: () => [
    {rows: [{is: "switch", k: "notify", l: "Notify this device", d: `When ${aNoun()} comes or the speaker disconnects. This page must stay open.`}]},
    {h: "Visits", rows: [{is: "switch", k: "clips_enabled", l: "Save a short clip"},
      {is: "step", k: "clip_postroll_seconds", l: "Keep filming after the sound", unit: " s", by: .5, min: 0, max: 12},
      {is: "step", k: "event_retention_days", l: "Keep visits for", unit: " days", words: {0: "No limit", 1: "1 day"}, by: 1, min: 0, max: 365},
      {is: "switch", k: "show_inventory_boxes", l: "Outline things on the counter"}],
     f: [S().event_retention_max ? `It keeps the newest ${plural(S().event_retention_max, "visit")} at most.` : "", S().clip_retention ? `Clips take the most space, so it keeps the newest ${S().clip_retention}.` : ""].filter(Boolean).join(" ")},
    {h: "Training", rows: [{is: "switch", k: "dataset_enabled", l: "Save photos for training", d: "They stay on this device until a training starts."},
      x.photos?.samples ? {is: "act", k: "clearPhotos", l: "Delete all training photos"} : null], f: photosText()},
    {rows: [{is: "link", href: "/api/export", download: 1, l: "Download all visits"}, {is: "act", k: "clearVisits", l: "Delete all visits"}]}]},
  {id: "device", t: () => "Device and WiFi", load: () => Promise.all([load("wifi", "/api/wifi"), load("training", "/api/training/status")]),
   v: () => live.key === "updating" ? "Updating" : live.key === "dead" ? `Last seen ${time(live.lastSeen)}` : live.key === "camera" ? "No picture" : live.s.undervolt_now ? "Low power" : live.s.temp_c >= 80 ? "Hot" : "Working", b: () => {
    const s = live.s, l = x.wifi?.link, sw = x.training?.software, cooling = s.detect_interval_effective > S().detect_interval_seconds;
    return [
      {h: live.key === "dead" ? `At ${time(live.lastSeen)}, when it last answered` : "", rows: [
        {is: "value", l: "Temperature", v: s.temp_c == null ? "Unknown" : `${Math.round(s.temp_c)}°C, ${s.temp_c >= 80 ? "hot" : s.temp_c >= 74 ? "warm" : "normal"}${cooling ? ". It checks less often to cool down" : ""}`},
        {is: "value", l: "Power", v: s.undervolt_now ? "Too low. Use the supply it came with" : s.undervolt_since_boot ? "Good now, but it dipped earlier" : s.undervolt_now === false ? "Good" : "Unknown"},
        {is: "value", l: "Pictures checked", v: s.fps_avg || s.fps ? `${s.fps_avg || s.fps} a second` : "None yet"},
        {is: "switch", k: "numbers", l: "Show on the live picture", d: "Temperature and pictures per second (FPS). Only on this phone or computer."}]},
      l && {h: "WiFi", rows: [
        {is: "value", l: "Connection", v: x.wifi.repick_pending ? "Looking for a better one" : !l.node ? "Not connected" : `${signal(l.signal_dbm)}, ${l.freq_mhz > 4000 ? "5" : "2.4"} GHz`, d: l.node ? `${l.signal_dbm} dBm, access point ${l.node.slice(-5)}` : ""},
        !x.wifi.repick_pending && {is: "act", k: "repick", l: "Find a better connection"}], f: "Use this after you move the device or the router."},
      {h: "Software", rows: [{is: "value", l: "Version", v: version(sw)}, {is: "switch", k: "update", l: "Update by itself"}, {is: "act", k: "updateNow", l: "Check for an update now"}]}];
  }},
];
function result(file) {
  const r = lab.sounds.find(s => s.sound === file);
  if (!r) return "Not played yet";
  if (!r.completed) return `Played ${plural(r.plays, "time")}`;
  return `Worked ${Math.round(r.deterred_rate * r.completed)} of ${plural(r.completed, "time")}${r.wearing_off ? ". It is wearing off" : ""}`;
}
const REASONS = {fire: "a sound", suppressed: "an ignored shape", borderline: "unsure", periodic: "empty counter", user_marked_fp: "marked by you", person_activity: "people nearby", fire_context: "just before a sound", flicker: "a flicker"};
const photosText = () => x.photos?.samples ? `${plural(x.photos.samples, "photo")}, ${size(x.photos.bytes)} of ${size(x.photos.cap_bytes)}. Why it saved them: ${Object.entries(x.photos.by_reason).map(([k, n]) => `${esc(REASONS[k] || k)} (${n.toLocaleString()})`).join(", ")}.` : x.photos ? "No photos are saved yet." : "";
const version = sw => !sw ? "" : esc(`${(sw.installed || "Unknown").replace(/^v/, "")}${sw.check?.latest ? sw.installed === sw.check.latest ? ", up to date" : `. ${sw.check.latest.replace(/^v/, "")} is ready` : ""}`);

const ACTS = {
  test: async () => { try { await api("/api/test-sound", {}); toast(live.speaker?.connected === false ? "The speaker is disconnected" : "Playing on the speaker"); } catch (e) { toast(`Not played. ${why(e)}`); } },
  "add:armed_windows": () => changeWindows("armed_windows", w => { w.push({days: [0, 1, 2, 3, 4], start: "21:00", end: "07:00"}); }),
  "add:soothing_windows": () => changeWindows("soothing_windows", w => { w.push({days: [0, 1, 2, 3, 4], start: "09:00", end: "17:00"}); }),
  repick: () => ask("Find a better connection?", "It leaves this access point and joins the strongest one near it. This page reconnects in about a minute.", "Find it", async () => {
    try { await api("/api/wifi/repick", {}); await load("wifi", "/api/wifi"); } catch (e) { toast(`Not started. ${why(e)}`); }
  }),
  updateNow: async () => { try { const r = await api("/api/training/request", {kind: "update"}); toast(r.already_pending ? "An update check is already waiting" : "It checks within 30 minutes"); } catch (e) { toast(`Not started. ${why(e)}`); } },
  clearVisits: () => ask("Delete all visits?", `${plural(visits.length, "photo")} and every clip are deleted. You can’t get them back.`, "Delete all", async () => {
    try { await deleteAllVisits(); toast("All visits are deleted"); } catch (e) { toast(`Not deleted. ${why(e)}`); }
  }),
  clearPhotos: () => ask("Delete all training photos?", `${plural(x.photos.samples, "photo")} and your answers about them are deleted from this device. You can’t get them back.`, "Delete all", async () => {
    try { await api("/api/dataset/clear", {}, {wait: 60000}); toast("The training photos are deleted"); await load("photos", "/api/dataset"); } catch (e) { toast(`Not deleted. ${why(e)}`); }
  }),
};
const upload = (path, after) => async (file, note) => {
  const was = note.textContent, form = new FormData();
  form.append("file", file);
  note.textContent = "Uploading. A big file can take a minute.";
  try { const r = await api(path, form, {wait: 0}); toast(`${soundName(r.name)} is added`); await after(); }
  catch (e) { toast(`Not added. ${why(e)}`); }
  if (note.isConnected) note.textContent = was;
};
const FILES = {sound: upload("/api/sounds", () => load("sounds", "/api/sounds").then(() => refresh(true))), track: upload("/api/soothing", () => load("tracks", "/api/soothing").then(() => refresh(true)))};

// ---- drawing ----
const body = $("#sbody"), view = $("[data-view=settings]");
let open = null, last = "", own = false;   // own: the page already shows the change being saved
const group = () => GROUPS.find(g => g.id === open);
bindRows(body, () => ({blocks: group()?.b?.() || [], val, save, acts: ACTS, files: FILES, redraw: () => refresh(true), input: (k, v) => {
  if (k !== "confidence") return;
  $$(".ps .crop").forEach(c => c.classList.toggle("miss", +c.dataset.sure < pc(v)));
  $("#verdict").textContent = verdict(v);
}}));
// Rows that decide what other rows show are drawn again once saved.
const REDRAWS = ["level", "confidence", "schedule_enabled", "soothing_schedule_enabled", "soothing_enabled", "cooldown_min_seconds", "cooldown_max_seconds", "window_m", "window_n", ...ANIMALS];
body.addEventListener("saved", e => { drawBar(); if (REDRAWS.includes(e.detail) && !body.pending()) refresh(true); else last = html(); });
body.addEventListener("click", async e => {
  const w = e.target.closest("[data-window]"), t = e.target.closest("[data-track]"), d = e.target.closest("[data-day]");
  if (t) return ask(`Delete ${soundName(t.dataset.track)}?`, "You can add the file again later.", "Delete", async () => {
    try { await api("/api/soothing/" + encodeURIComponent(t.dataset.track), undefined, {method: "DELETE"}); await load("tracks", "/api/soothing"); } catch (error) { toast(`Not deleted. ${why(error)}`); }
  });
  if (!w) return;
  if (e.target.closest("[data-remove]")) return changeWindows(w.dataset.window, l => { l.splice(w.dataset.i, 1); });
  if (d) changeWindow(w, on => {
    const n = +d.dataset.day;
    if (on.days.length === 1 && on.days[0] === n) { toast("Keep at least one day, or remove these times"); return false; }
    on.days = on.days.includes(n) ? on.days.filter(z => z !== n) : [...on.days, n].sort();
  });
});
body.addEventListener("change", e => {
  const w = e.target.closest("[data-window]"), {value, dataset: {edge}} = e.target;
  if (!w || !edge || !value) return;
  body.touched = Date.now();
  changeWindow(w, on => { on[edge] = value; });
});

function drawBar() {
  put($("#sbar"), GROUPS.map((g, i) => `${!i ? '<div class="rows">' : g.gap ? '</div><div class="gap"></div><div class="rows">' : ""}<a class="row" href="/settings/${g.id}" ${g.id === open ? 'aria-current="page"' : ""}><span class="l">${g.t()}</span><span class="v num">${esc(g.v())}</span>${CHEV}</a>`).join("") + "</div>");
}
const html = () => JSON.stringify([group()?.b?.(), S(), x.volume]);
/** Redraw the open group when something in it changed. Never under the
 *  user's finger, unless the change was theirs. */
function refresh(force) {
  if (view.hidden || !live.s) return;
  drawBar();
  const g = group();
  body.disabled = !!LOOK[live.key].gone;
  if (!g) return;
  if (g.id === "area") return drawArea();
  const now = html();
  if (!force && (now === last || own || body.busy() || (body.contains(document.activeElement) && document.activeElement.type === "time"))) return;
  drawRows(body, g.b(), val);
  last = html();
}
let asked = 0;
export function enter(id) {
  if (!live.s) return;   // the first status draws it
  const deep = GROUPS.some(g => g.id === id), g = deep ? id : wide() ? GROUPS[0].id : null;
  view.classList.toggle("was", view.classList.contains("deep"));
  view.classList.toggle("deep", deep);
  if (Date.now() - asked > 5000) { asked = Date.now(); load("volume", "/api/speaker-volume"); load("training", "/api/training/status"); }
  if (g !== open) { edit = null; open = g; last = ""; body.replaceChildren(); group()?.load?.(); }
  if (g !== "area") showPicture(null);
  if (group()) for (const t of ["#sbig", "#stit", "#stop"]) $(t).textContent = group().t();
  refresh(true);
}
export function leave() { open = null; edit = null; body.replaceChildren(); last = ""; }
onStatus(() => refresh());
onVisits(() => refresh());
/** True while leaving would lose corners the user has moved. */
export const editing = () => !!edit?.undo.length;

// ---- the watch area: drag a corner, or tap it and then tap where it goes ----
const ALL = [[0, 0], [1, 0], [1, 1], [0, 1]];
let edit = null, drawnArea = "";   // edit: {a: corners, i: picked, undo: []}
const hole = a => `M0 0H640V480H0Z M${a.map(p => p[0] * 640 + " " + p[1] * 480).join("L")}Z`;
function drawArea(force) {
  const a = edit ? edit.a : area() || ALL, key = JSON.stringify([a, edit?.i, !!edit, edit?.undo.length]);
  if (!force && key === drawnArea && $("#ed")) return showPicture($("#ed .area"));
  drawnArea = key;
  if (!$("#ed")) body.innerHTML = `<div id="ed"><div class="pic area live"><svg viewBox="0 0 640 480" preserveAspectRatio="none" aria-hidden="true"><path fill="rgba(0,0,0,.5)" fill-rule="evenodd" stroke="none"/><polygon stroke="#fff" stroke-width="3"/></svg><div id="pts"></div></div><div id="edtext"></div></div>`;
  $("#ed path").setAttribute("d", hole(a));
  $("#ed polygon").setAttribute("points", corners(a));
  $("#pts").innerHTML = edit ? a.map((p, i) => `<button class="pt" data-p="${i}" aria-label="Corner ${i + 1}" aria-pressed="${i === edit.i}" style="left:${p[0] * 100}%;top:${p[1] * 100}%"></button>`).join("") : "";
  const none = edit?.i < 0 ? "disabled" : "";
  $("#edtext").innerHTML = edit ? `<p style="margin-top:14px">${edit.i < 0 ? "Tap a corner to pick it." : "Tap the picture where this corner should go, or drag it."}</p>
    <div class="nudge">${[["Left", -1, 0], ["Right", 1, 0], ["Up", 0, -1], ["Down", 0, 1]].map(([l, h, v]) => `<button class="pill slim" data-nudge="${h},${v}" ${none}>${l}</button>`).join("")}
    <button class="pill slim" data-ed="add" ${none}>Add corner</button><button class="pill slim" data-ed="remove" ${none || (a.length < 4 ? "disabled" : "")}>Remove corner</button><button class="pill slim" data-ed="undo" ${edit.undo.length ? "" : "disabled"}>Undo</button></div>
    <div class="pills" style="margin-top:16px"><button class="pill" data-ed="cancel">Cancel</button><button class="pill go" data-ed="save">Save</button></div><p class="foot" style="padding-left:0">The old area stays in use until you save.</p>`
    : `<p style="margin-top:14px">${area() ? `${AN()} sets off the sound only inside the bright part.` : `${AN()} anywhere in the picture sets off the sound.`}</p>
    <div class="pills" style="margin-top:16px;flex-wrap:wrap"><button class="pill go" data-ed="edit">${area() ? "Edit the area" : "Draw an area"}</button>${area() ? '<button class="pill" data-ed="all">Watch the whole picture</button>' : ""}</div>`;
  showPicture($("#ed .area"));
}
const remember = () => edit.undo.push(JSON.stringify(edit.a));
const moveTo = (i, h, v) => { edit.a[i] = [h, v].map(n => Math.round(Math.max(0, Math.min(1, n)) * 1000) / 1000); };
const focusPoint = () => $(`[data-p="${edit.i}"]`)?.focus({preventScroll: true});
const storeArea = async (points, text, undo) => {
  const ed = $("#ed") || {};
  ed.inert = true;   // a corner moved now would be lost
  try { await patch({zone_enabled: !!points, zone_points: points || []}); } catch (e) { return toast(`Not saved. ${why(e)}`); } finally { ed.inert = false; }
  if (edit?.a === points) edit = null;   // not a drawing begun since
  if (open === "area" && !view.hidden) drawArea(true);
  drawBar();
  toast(text, undo);
};
const ED = {
  edit: () => { edit = {a: (area() || [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]).map(p => [...p]), i: -1, undo: []}; },
  cancel: () => { edit = null; },
  undo: () => { edit.a = JSON.parse(edit.undo.pop()); edit.i = Math.min(edit.i, edit.a.length - 1); },
  remove: () => { remember(); edit.a.splice(edit.i, 1); edit.i = -1; },
  add: () => { remember(); const p = edit.a[edit.i], n = edit.a[(edit.i + 1) % edit.a.length]; edit.a.splice(++edit.i, 0, [(p[0] + n[0]) / 2, (p[1] + n[1]) / 2]); },
  save: () => { storeArea(edit.a, "New watch area in use"); return true; },
  all: () => { const was = area(); storeArea(null, "Watching the whole picture", {act: "Undo", fn: () => storeArea(was, "The old area is back")}); return true; },
};
body.addEventListener("click", e => {
  const b = e.target.closest("[data-ed]"), n = e.target.closest("[data-nudge]"), p = e.target.closest("[data-p]");
  if (b) { if (!ED[b.dataset.ed]()) { drawArea(); ($(`[data-ed="${b.dataset.ed}"]:not(:disabled)`) || $("#edtext button:not(:disabled)"))?.focus({preventScroll: true}); } return; }
  if (n) {
    const [h, v] = n.dataset.nudge.split(",");
    remember();
    moveTo(edit.i, edit.a[edit.i][0] + h * .01, edit.a[edit.i][1] + v * .01);
    drawArea();
    return $(`[data-nudge="${n.dataset.nudge}"]`).focus();
  }
  if (p && e.detail === 0) { edit.i = +p.dataset.p; drawArea(); focusPoint(); }   // from the keyboard
});
body.addEventListener("keydown", e => {
  const k = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key], p = e.target.closest("[data-p]");
  if (!k || !p) return;
  e.preventDefault();
  edit.i = +p.dataset.p;
  remember();
  moveTo(edit.i, edit.a[edit.i][0] + k[0] * .01, edit.a[edit.i][1] + k[1] * .01);
  drawArea();
  focusPoint();
});
let drag = null;   // {i, from, moved}
const where = e => { const r = $("#ed .area").getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
body.addEventListener("pointerdown", e => {
  const box = edit && e.target.closest(".area");
  if (!box) return;
  const p = e.target.closest("[data-p]");
  if (p) { drag = {i: +p.dataset.p, from: [e.clientX, e.clientY], moved: false}; box.setPointerCapture(e.pointerId); }
  else if (edit.i >= 0) { remember(); moveTo(edit.i, ...where(e)); drawArea(); }
});
body.addEventListener("pointermove", e => {
  if (!drag) return;
  if (!drag.moved) { if (Math.hypot(e.clientX - drag.from[0], e.clientY - drag.from[1]) < 5) return; drag.moved = true; remember(); }
  moveTo(drag.i, ...where(e));
  const p = $(`[data-p="${drag.i}"]`), [h, v] = edit.a[drag.i];
  p.style.left = h * 100 + "%";
  p.style.top = v * 100 + "%";
  $("#ed polygon").setAttribute("points", corners(edit.a));
  $("#ed path").setAttribute("d", hole(edit.a));
});
for (const end of ["pointerup", "pointercancel"]) body.addEventListener(end, () => {
  if (!drag) return;
  edit.i = !drag.moved && edit.i === drag.i ? -1 : drag.i;
  drag = null;
  drawArea();
  focusPoint();
});
