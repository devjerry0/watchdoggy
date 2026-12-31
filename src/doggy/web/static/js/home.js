// Home, the list of visits, and one visit.
import {$, $$, api, cropped, dayName, daysAgo, DONE, esc, list, nav, PLAYING, plural, put, seconds, still, time, toast, until, why} from "./core.js";
import {aNoun, endSnooze, live, noun, Noun, onStatus, openFull, openSnooze, patch, poll, pollSpeaker} from "./live.js";
import {fit} from "./eye.js";
import {measuring, newest} from "./state.js";

// ---- the visits ----
export let visits = [];
export let lab = {sounds: [], thefts_this_week: 0};
let stats = null, rev = null, day = "", loading = false;
const deleted = new Set();   // gone from the page, waiting for the device
const drawn = new Set();
export const onVisits = fn => drawn.add(fn);
const redraw = () => drawn.forEach(fn => fn());

/** Fetch them again only when the device saved, changed or deleted one, or a
 *  new day started ("today" moved). */
export async function loadVisits() {
  const s = live.s, today = new Date().toDateString();
  if (!s || loading || (rev === s.events_rev && day === today)) return;
  loading = true;
  const want = s.events_rev;
  try {
    const [e, t, l] = await Promise.all([api("/api/events"), api("/api/stats"), api("/api/lab")]);
    visits = e.events.map(v => ({...v, at: new Date(v.wall_time ? v.wall_time * 1000 : Date.now() - v.age_seconds * 1000), photo: "/events/" + v.thumb}))
      .filter(v => !deleted.has(v.id));
    [stats, lab, rev, day] = [t, l, want, today];
    redraw();
  } catch { /* the next status asks again */ }
  loading = false;
}
export const soundName = file => {
  const s = (file || "").replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ").trim();
  return s ? s[0].toUpperCase() + s.slice(1) : "A sound";
};
export function outcome(v) {
  if (v.not_dog) return `Not ${aNoun()}`;
  if (v.outcome_at == null) return measuring(v, live.s?.boot, Math.max(v.age_seconds, (Date.now() - v.at) / 1000)) ? "Still here" : "Not measured";
  if (v.taken.length) return `Took the ${list(v.taken)}`;
  if (v.clear_seconds == null) return "Stayed";
  if (v.sent_away && v.strikes > 1) return `Needed ${v.strikes} sounds`;
  return `Left after ${seconds(v.clear_seconds < 10 ? v.clear_seconds : Math.round(v.clear_seconds))}`;
}
const real = () => visits.filter(v => !v.not_dog);
const week = () => real().filter(v => daysAgo(v.at) < 7);
const caption = (v, tag, withDay) => `<${tag} class="num ${!v.not_dog && v.taken.length ? "took" : ""}">${esc(outcome(v))}</${tag}><span class="q num">${withDay && daysAgo(v.at) ? dayName(v.at) + ", " : ""}${time(v.at)}</span>`;

// "New" marks what came in since this device last looked.
const seen = +(localStorage.doggy_seen || Date.now());
const markSeen = () => { localStorage.doggy_seen = Date.now(); };
addEventListener("pagehide", markSeen);
document.addEventListener("visibilitychange", () => { if (document.hidden) markSeen(); });

const SHELF = 24;
function drawHome() {
  const w = week(), today = w.filter(v => !daysAgo(v.at)).length;
  $("#h-vis").textContent = today ? plural(today, "visit") + " today" : "No visits today";
  put($("#shelf"), visits.slice(0, SHELF).map(v => `<button class="shot" data-visit="${esc(v.id)}"><span class="crop">${cropped(v.photo, v.box, .8)}${v.at > seen ? '<span class="new">New</span>' : ""}</span>${caption(v, "b", true)}</button>`).join("")
    || '<p class="empty" style="padding:0">Each time the sound plays, a photo shows up here.</p>');
  $("#arrows").hidden = !visits.length;
  ends();

  const sent = w.filter(v => v.sent_away), measured = w.filter(v => v.outcome_at != null), rest = w.filter(v => !v.sent_away);
  $("#h-week").textContent = `${w.length ? plural(w.length, "visit") : "No visits"} in 7 days`;
  const card = stats?.report_card, hour = stats?.busiest_hour;
  const best = lab.sounds.filter(s => s.completed > 1).sort((a, b) => b.deterred_rate - a.deterred_rate)[0];
  put($("#wkfacts"), [["The 7 days before", card ? plural(card.attempts_prev, "visit") : ""],
    ["Grade<small>Fewer visits and quick exits score high</small>", card && w.length ? card.grade : ""],
    ["Busiest time", hour != null ? "Around " + time(new Date().setHours(hour, 0)).replace(":00", "") : ""],
    ["Sound plays after", stats?.avg_latency_s != null ? seconds(stats.avg_latency_s) : ""],
    ["Best sound", best ? `${soundName(best.sound)}, worked ${Math.round(best.deterred_rate * best.completed)} of ${plural(best.completed, "time")}` : ""]]
    .filter(f => f[1]).map(([a, b]) => `<div><dt>${a}</dt><dd>${esc(b)}</dd></div>`).join(""));
  $("#wkbox").hidden = !w.length;
  $("#wkup").textContent = `${sent.length} sent away`;
  const missed = measured.length - sent.length, unknown = rest.length - missed, took = [...new Set(w.flatMap(v => v.taken))].map(t => "the " + esc(t));
  $("#wkdown").innerHTML = [missed ? `${missed} not sent away` : "", unknown ? `${unknown} not measured` : ""].filter(Boolean).join(", ")
    + (took.length ? `<span class="quiet">. Took ${list(took)}.</span>` : "");
  const tile = v => `<button class="crop" data-visit="${esc(v.id)}" aria-label="${esc(outcome(v))}. ${dayName(v.at)}, ${time(v.at)}">${cropped(v.photo, v.box, 1, .5)}</button>`;
  const pile = l => l.slice(0, 4).map(tile).join("") + (l.length > 4 ? `<span class="more">${l.length - 4} more</span>` : "");
  put($("#wk"), [6, 5, 4, 3, 2, 1, 0].map(n => {
    const d = new Date(); d.setDate(d.getDate() - n);
    const on = l => pile(l.filter(v => daysAgo(v.at) === n));
    return `<li><div class="up">${on(sent)}</div><p>${n ? d.toLocaleDateString([], {weekday: "short"}) : "Today"}</p><div class="down">${on(rest)}</div></li>`;
  }).join(""));
}
const shelf = $("#shelf");
const page = d => shelf.scrollBy({left: d * shelf.clientWidth * .75, behavior: still() ? "auto" : "smooth"});
$("#prev").onclick = () => page(-1);
$("#next").onclick = () => page(1);
function ends() {
  $("#prev").disabled = shelf.scrollLeft < 4;
  $("#next").disabled = shelf.scrollLeft + shelf.clientWidth > shelf.scrollWidth - 4;
}
shelf.addEventListener("scroll", ends, {passive: true});

// ---- the headline's phrase, and the words under it ----
const steadied = {};
/** "Until 1:20 pm" is worked out from seconds left, so it would flicker
 *  between two minutes. Keep the first answer while it is close enough. */
function clock(key, left) {
  const t = Date.now() + left * 1000;
  if (!(Math.abs(t - steadied[key]) < 45000)) steadied[key] = t;
  return until(steadied[key]);
}
export function headline(s, key) {
  switch (key) {
    case "loading": return s ? "Checking" : "";
    case "dead": return "Not responding";
    case "updating": return "Updating now";
    case "camera": return "Not watching";
    case "starting": return "Starting up";
    case "snoozed": return `Snoozed until ${clock("snooze", s.snoozed_until_seconds)}`;
    case "offduty": return s.next_change_seconds == null ? "Off\u00a0duty" : `Off\u00a0duty until ${clock("duty", s.next_change_seconds)}`;
    case "off": return "Switched off";
    case "watchonly": return "Only watching";
    case "silent": return "Sound is at 0%";
    case "speaker": return "Speaker disconnected";
    case "dog": return `${Noun()} at the counter`;
    case "reacted": return "Just reacted";
    case "limit": return s.limit_seconds == null ? "No sounds allowed" : `Quiet until ${clock("limit", s.limit_seconds)}`;
    default: return "On guard";
  }
}
const SNOOZE = '<button class="pill slim" data-do="snooze">Snooze</button>';
const step = (now, text) => `<li ${now ? 'class="now"' : ""}>${now ? PLAYING : DONE}<span>${text}</span></li>`;
const plain = (text, buttons = "", extra = "") => `<p>${text}</p>${extra}${buttons && `<div class="${buttons.includes("pill go") ? "pills" : "one"}">${buttons}</div>`}`;
const loud = (what, text) => `<button class="pill go" data-do="${what}">${text}</button>`;
const link = (href, text) => `<a class="pill slim" href="${href}">${text}</a>`;

function didWhat(s, key) {
  const e = newest(s.events), played = `Played ${e?.strikes > 1 ? `${e.strikes} sounds` : `“${esc(soundName(e?.sound))}”`}`;
  if (key === "reacted") return step(0, played) + step(0, `<b>${esc(outcome(e))}</b>`);
  if (measuring(e, s.boot)) return step(0, played) + step(1, `Waiting for the ${noun()} to leave`);
  if (s.limit_seconds == null) return step(1, "Your settings allow no sounds");
  if (s.limit_seconds > 0) return step(1, `It stays quiet until ${clock("limit", s.limit_seconds)}, your hourly limit`);
  return step(1, s.state === "COOLDOWN" ? "Waiting before it plays again" : `Making sure it is ${aNoun()}`);
}
function updateWords({to, expect_s}) {
  const gone = (Date.now() - live.updateAt) / 1000, left = expect_s - gone;
  return plain(`It installs ${esc(to)} and comes back by itself. Until then nothing guards the counter. Leave it plugged in.`, "",
    `<div class="eta"><progress aria-label="Update" max="100" value="${Math.min(97, Math.round(gone / expect_s * 100))}"></progress><p>${
      left > 90 ? `About ${Math.round(left / 60)} minutes left` : left > 45 ? "About a minute left" : left > 0 ? "Less than a minute left"
      : left > -60 ? "Almost done" : "This takes longer than last time. If the new version doesn’t start, the old one comes back"}</p></div>`);
}
function words(s, key) {
  const last = live.lastSeen ? time(live.lastSeen) : "";
  switch (key) {
    case "loading": return "";
    case "dead": return plain(`${last ? `No answer since ${last}. ` : ""}Nothing may be guarding the counter.`, loud("retry", "Try again"),
      '<ol class="steps"><li>Check that you are on the home WiFi.</li><li>Wait five minutes. It may be installing an update or repairing its connection.</li><li>Only if it still doesn’t answer: unplug it, count to ten and plug it back in.</li></ol>');
    case "updating": return updateWords(s.updating);
    case "camera": return plain((s.picture_seen ? `The last picture it checked came in at ${clock("picture", -s.picture_age_s)}.` : "No picture has come in since it started.")
      + " Unplug the camera and plug it back in. If that doesn’t help, unplug the device too.", loud("retry", "Check again"));
    case "starting": return plain("It takes about a minute. No sound plays until it is ready.");
    case "snoozed": return plain("No sound will play, and visits are not saved.", loud("resume", "Go back on guard"));
    case "offduty": return plain("Your schedule sets the hours. No sound will play.", link("/settings/schedule", "Change the hours"));
    case "off": return plain("It still watches, but no sound will play and visits are not saved.", loud("on", "Turn it on"));
    case "watchonly": return plain("You chose no animal to play the sound for, so it only shows what it sees.", link("/settings/dogs", "Choose an animal"));
    case "silent": return plain(`It still sees the ${noun()}, but nobody can hear the sound.`, link("/settings/sounds", "Turn it up"));
    case "speaker": return plain(`It still sees the ${noun()}, but no sound can play. Turn ${esc(live.speaker?.name || "the speaker")} on. It reconnects within a minute.`,
      loud("speaker", "Check again") + '<a class="pill" href="/settings/speaker">Speaker settings</a>');
    case "limit": return plain(s.limit_seconds == null ? "The most sounds in an hour is set to 0, so it only watches."
      : `It played ${plural(s.fires_this_hour, "sound")} this hour. That is the most you allow.`, link("/settings/dogs", "Change the limit"));
    case "dog": case "reacted":
      return `<div class="lead"><ol class="did">${didWhat(s, key)}</ol>${SNOOZE}</div>${key === "dog" && s.limit_seconds === 0 ? '<p class="quiet">You don’t need to do anything.</p>' : ""}`;
  }
  const v = real()[0], w = week().filter(x => x.outcome_at != null);
  const text = v ? `The last ${noun()} ${esc(outcome(v)[0].toLowerCase() + outcome(v).slice(1)).replace("not measured", "came by")}, ${daysAgo(v.at) ? dayName(v.at).replace("Yesterday", "yesterday") + " " : ""}at ${time(v.at)}.`
    : rev == null ? "" : `No ${noun()} has come by yet.`;
  return `<div class="lead"><p>${text}</p>${SNOOZE}</div>` + (w.length ? `<p class="proof"><b class="num">${w.filter(x => x.sent_away).length} of ${w.length}</b> <span>sent away in the last 7 days</span></p>` : "");
}
const drawWords = () => { if (live.key !== "loading") put($("#words"), words(live.s, live.key)); };

const DO = {
  resume: endSnooze,
  retry: poll,
  speaker: pollSpeaker,
  on: () => patch({safety_enabled: true}),
};
$("#words").onclick = async e => {
  const b = e.target.closest("[data-do]");
  if (!b) return;
  const key = live.key, what = b.dataset.do;
  if (what === "snooze") return openSnooze();
  b.disabled = true;
  try { await DO[what](); } catch (error) { toast(`Not changed. ${why(error)}`); }
  b.disabled = false;
  if (live.key === key && (what === "retry" || what === "speaker"))
    toast({dead: "Still no answer", camera: "Still no new picture", speaker: "The speaker is still off"}[key] || "Checked");
};
$("#open").onclick = openFull;

onStatus(() => { loadVisits(); drawWords(); });
onVisits(() => { drawHome(); drawWords(); if (!$("[data-view=visits]").hidden) drawDays(); if (current) drawVisit(); });

// ---- every visit ----
export function drawDays() {
  const days = new Map();
  for (const v of visits) days.set(dayName(v.at), [...(days.get(dayName(v.at)) || []), v]);
  put($("#days"), [...days].map(([d, l]) => `<h2>${d}</h2><div class="grid">${l.map(v => `<button data-visit="${esc(v.id)}"><span class="crop">${cropped(v.photo, v.box, 1)}</span>${caption(v, "b")}</button>`).join("")}</div>`).join("")
    || `<p class="empty">${rev == null ? "" : "No visits are saved yet."}</p>`);
}

// ---- one visit ----
let current = null, show = "Photo", asked = "";   // asked: the animal the button names
export function openVisit(id) { if (current !== id) show = "Photo"; current = id; drawVisit(); }
export const closeVisit = () => { current = null; $("#cpic").replaceChildren(); $("#cpic")._html = null; };
function drawVisit() {
  const i = visits.findIndex(v => v.id === current), v = visits[i];
  $("[data-view=visit] .duo").hidden = !v;
  $("#newer").disabled = !v || i < 1;
  $("#older").disabled = !v || i >= visits.length - 1;
  if (!v) { if (rev != null) { toast("That visit is no longer saved"); nav.go("/visits", {replace: true}); } return; }
  const clip = v.clip && "/clips/" + encodeURIComponent(v.clip), when = `${dayName(v.at)}, ${time(v.at)}`;
  if (!clip && show === "Clip" || !v.box && show === "Close up") show = "Photo";
  put($("#cpic"), show === "Close up" ? `<div class="crop" style="aspect-ratio:auto;height:100%">${cropped(v.photo, v.box, 4 / 3)}</div>`
    : show === "Clip" && /\.mp4$/.test(clip) ? `<video src="${clip}" controls playsinline autoplay muted loop></video>`
    : `<img src="${esc(show === "Clip" ? clip : v.photo)}" alt="${show} from ${when}">`);
  put($("#cseg"), ["Photo", ...(clip ? ["Clip"] : []), ...(v.box ? ["Close up"] : [])].map(m => `<label><input type="radio" name="cm" value="${m}">${m}</label>`).join(""));
  $$("#cseg input").forEach(r => { r.checked = r.value === show; });
  $("#cseg").hidden = $$("#cseg input").length < 2;
  if ($("#chead").dataset.text !== outcome(v)) fit($("#chead"), outcome(v));
  $("#cwhen").textContent = v.not_dog ? `It no longer counts as a visit.${noun() === "dog" ? " The next training learns from it." : ""}`
    : `${dayName(v.at)} at ${time(v.at)}.${v.outcome_at == null ? "" : v.sent_away ? " Sent away." : " Not sent away."}`;
  const facts = [["Sound", v.sound ? soundName(v.sound) + (v.strikes > 1 ? `, ${v.strikes} times` : "") : ""],
    ["Played after", v.latency_s == null ? "" : seconds(v.latency_s)],
    ["Left after", v.clear_seconds == null || outcome(v).startsWith("Left") ? "" : seconds(v.clear_seconds)],
    ["How sure it was", Math.round(v.confidence * 100) + "%"]];
  put($("#cfacts"), facts.filter(f => f[1]).map(([a, b]) => `<div><dt>${a}</dt><dd>${esc(b)}</dd></div>`).join(""));
  $("#cdown").href = show === "Clip" ? clip : v.photo;
  $("#cdown").download = "watchdoggy-" + (show === "Clip" ? v.clip : v.thumb);
  $("#cdown").textContent = show === "Clip" ? "Download clip" : "Download photo";
  asked = noun();
  $("#notdog").textContent = v.not_dog ? `It was ${aNoun()}` : `Not ${aNoun()}`;
}
$("#cseg").onchange = e => { show = e.target.value; drawVisit(); };
const move = d => { const v = visits[visits.findIndex(x => x.id === current) + d]; if (v) nav.go("/visits/" + v.id, {replace: true}); };
$("#newer").onclick = () => move(-1);
$("#older").onclick = () => move(1);
$("#catchback").onclick = () => history.state?.inside ? history.back() : nav.go("/");
$("#notdog").onclick = async () => {
  const v = visits.find(x => x.id === current), b = $("#notdog");
  if (!v) return;
  b.disabled = true;
  try {
    await api("/api/dataset/mark/" + encodeURIComponent(v.id), {not_dog: !v.not_dog, asked_dog: asked === "dog"});
    v.not_dog = !v.not_dog;
    redraw();
  } catch (error) { toast(`Not changed. ${why(error)}`); }
  b.disabled = false;
};
$("#cdel").onclick = () => {
  const i = visits.findIndex(x => x.id === current);
  if (i < 0) return;   // a second tap, before the page has gone back
  const [v] = visits.splice(i, 1);
  deleted.add(v.id);
  const restore = () => { deleted.delete(v.id); if (!visits.includes(v)) visits.push(v); visits.sort((a, b) => b.at - a.at); redraw(); };
  current = null;
  redraw();
  $("#catchback").click();
  toast("Visit deleted", {act: "Undo", fn: () => { restore(); nav.go("/visits/" + v.id); }, after: async () => {
    // Failing keeps the visit, which is the safe way round. 404 means it is gone.
    try { await api("/api/events/" + encodeURIComponent(v.id), undefined, {method: "DELETE", keepalive: true}); }
    catch (error) { if (error.status !== 404) { restore(); toast(`Not deleted. ${why(error)}`); } }
  }});
};
export async function deleteAllVisits() {
  await api("/api/events/clear", {});
  visits = [];
  redraw();
}

document.addEventListener("click", e => {
  const b = e.target.closest("[data-visit]");
  if (!b) return;
  const img = b.querySelector(".crop") || b, open = () => nav.go("/visits/" + b.dataset.visit);
  if (!document.startViewTransition || still()) return open();
  img.style.viewTransitionName = "photo";
  const t = document.startViewTransition(() => { img.style.viewTransitionName = ""; $("#cpic").style.viewTransitionName = "photo"; open(); });
  t.finished.finally(() => { $("#cpic").style.viewTransitionName = ""; });
});
