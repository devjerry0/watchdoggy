// Training: how good the model is, what is running, and the knobs.
import {$, ago, api, ask, CHEV, DONE, esc, HALFWAY, paper, plural, put, toast, WAITING, why} from "./core.js";
import {bindRows, drawRows} from "./rows.js";

let d = null, counts = null, log = "", here = false, timer, countedAt = 0;
const controls = $("#controls");

export function enter() { here = true; tick(); }
export function leave() { here = false; clearTimeout(timer); }
async function tick() {
  clearTimeout(timer);
  if (!here) return;
  if (!document.hidden) {
    try {
      d = await api("/api/training/status");
      const job = active();
      log = job?.status === "running" ? await api("/api/training/log/" + job.id).catch(() => "") : "";
      draw();
    } catch (e) { if (!d) $("#score").innerHTML = `<p class="err">Training didn’t load. ${esc(why(e))}</p>`; }
    if (Date.now() - countedAt > 60000) {
      countedAt = Date.now();
      api("/api/dataset/frames?filter=needs_boxes", undefined, {wait: 30000}).then(r => { counts = r.counts; if (here) drawPhotos(); }).catch(() => {});
    }
  }
  clearTimeout(timer);
  timer = setTimeout(tick, 8000);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(); });
const active = () => d.jobs.find(j => j.status === "running") || d.jobs.find(j => j.status === "queued");
const date = (ts, o = {day: "numeric", month: "short"}) => new Date(ts * 1000).toLocaleDateString([], o);

function draw() { drawScore(); drawNow(); drawSpend(); drawPhotos(); drawHistory(); drawControls(); }

function drawScore() {
  const used = d.exams.filter(e => e.used).at(-1), g = d.last_deploy?.summary?.gate, now = d.last_deploy?.exam || used;
  // Both scores come from the same test, so the difference means something.
  const more = g?.new && g?.deployed ? g.new.caught - g.deployed.caught : 0;
  put($("#score"), now ? `<h1><span class="giant num" style="display:block">${now.caught}</span><span style="display:block;margin-top:20px;font-weight:400;font-size:17px;max-width:30em">of ${now.dogs} dogs caught in the last test${more ? `, ${Math.abs(more)} ${more > 0 ? "more" : "fewer"} than the version before` : ""}. It raised ${now.false_alarms ? plural(now.false_alarms, "false alarm") : "no false alarms"}.</span></h1>
    <p class="quiet small" style="margin-top:12px">The test photos are never used for learning. ${d.model.deployed_at ? `In use since ${date(d.model.deployed_at)}.` : ""}${d.model.rollback_available ? " The version before is still on the device." : ""}</p>`
    : `<h1 class="big">Training</h1><p style="max-width:30em">The detector gets better by learning from photos of your own kitchen. The first result shows up here after the first training.</p>`);
  const top = Math.max(1, ...d.exams.map(e => e.dogs));
  $("#runs").setAttribute("aria-label", "Dogs caught in each test");
  $("#runs").hidden = d.exams.length < 2;
  put($("#runs"), d.exams.map(e => `<li class="${e === used ? "use" : e.used ? "" : "no"}"><div class="col"><b>${e.caught}</b><i style="height:${e.caught / top * 88}%"></i></div><p>${date(e.at)}${e === used ? "<br>in use" : e.used ? "" : "<br>not used"}${e.dogs !== top ? `<br>of ${e.dogs}` : ""}</p></li>`).join(""));
}

const STAGES = [["Photos sent", /uploading /], ["Photos labeled by the models", /prelabeling /], ["Photos prepared", /train \d+ imgs/], ["Learning", /training from /], ["Take the test", /evaluating \d+ models|exporting NCNN|stress-testing/], ["Go into use if it beats the version you have", /results ->/]];
const KIND = {train: "Training", prelabel: "Labeling photos", labeler: "Training the labeling model", update: "Updating the software"};
function drawNow() {
  const job = active(), stuck = d.cloud_failure_streak >= d.cloud_backoff_after;
  const alarm = stuck ? `<p class="notice" style="margin-bottom:16px">${d.cloud_failure_streak} cloud jobs failed in a row, so it waits longer between tries. The newest one below says why.</p>` : "";
  if (!job) return put($("#now"), alarm + `<h2 class="title">Next training</h2><p style="margin-top:16px">${next()}</p>`);
  if (job.status === "queued") return put($("#now"), alarm + `<h2 class="title">${KIND[job.kind] || job.kind}</h2><p style="margin-top:16px">Waiting to start. It begins within 30 minutes.</p>`);
  let body = "";
  if (job.kind === "train") {
    // The device sends the end of the log. In a long training that is rounds only.
    const rounds = [...log.matchAll(/^\s{4,}(\d+)\/(\d+)\s/gm)].at(-1), reached = Math.max(STAGES.findLastIndex(s => s[1].test(log)), rounds ? 3 : -1);
    body = `<ul class="todo num" style="margin-top:8px">${STAGES.map(([t], i) => i < reached ? `<li>${DONE}<span>${t}</span></li>`
      : i > reached ? `<li>${WAITING}<span>${t}</span></li>`
      : `<li class="now">${HALFWAY}<span style="flex:1">${t}${i === 3 && rounds ? `, round ${rounds[1]} of ${rounds[2]}<span class="meter" style="display:block"><i style="width:${rounds[1] / rounds[2] * 100}%"></i></span>` : ""}</span></li>`).join("")}</ul>`;
  } else body = `<p style="margin-top:16px">Started ${ago(job.updated_at || job.requested_at)}.</p>`;
  const el = $("#now"), was = $("details", el)?.open, pre = $("pre", el), stick = !pre || pre.scrollTop + pre.clientHeight > pre.scrollHeight - 24, y = pre?.scrollTop;
  if (!put(el, alarm + `<h2 class="title">${KIND[job.kind] || job.kind} now</h2>${body}<details class="live-log" ${was ? "open" : ""}><summary class="row" style="padding-left:0">See the log ${CHEV}</summary><pre tabindex="0">${esc(log.split("\n").slice(-60).join("\n") || "Nothing yet.")}</pre></details>`)) return;
  if ($("pre", el)) $("pre", el).scrollTop = stick ? 1e9 : y;
}
function next() {
  const s = d.settings, need = `if there are ${s.min_new_labels.toLocaleString()} new labels by then`;
  if (!d.next_auto_train) return "The first training hasn’t run yet. Label some photos, then start it below.";
  return d.next_auto_train < Date.now() / 1000 ? `Right after the next labeling, ${need}.` : `After the first labeling from ${date(d.next_auto_train, {weekday: "long", day: "numeric", month: "long"})}, ${need}.`;
}

function drawSpend() {
  const b = d.billing, credit = d.settings.monthly_credits;
  if (!b) return put($("#spend"), `<h2 class="title">Cost</h2><p style="margin-top:16px">The cost shows up after the next cloud job.</p>`);
  const out = b.billed_cost > 0 || b.metered_cost >= credit, share = credit ? Math.min(100, b.metered_cost / credit * 100) : 100;
  put($("#spend"), `<h2 class="title num">$${b.metered_cost.toFixed(2)} this month</h2>
    <div class="meter" role="img" aria-label="$${b.metered_cost.toFixed(2)} of $${credit} used" style="margin:16px 0"><i style="width:${share}%"></i></div>
    <p>${b.billed_cost > 0 ? `$${b.billed_cost.toFixed(2)} of it was billed to you.` : `It comes out of $${credit} of free credit, so you have paid nothing.`} ${out ? "Cloud jobs are stopped: no credit is left." : "A job is skipped when the credit left doesn’t cover it."}</p>
    <p class="quiet small" style="margin-top:8px">Checked ${ago(b.fetched_at)}.</p>`);
}

function drawPhotos() {
  if (!d) return;
  const c = counts, parts = c ? [["with a dog", c.dog + c.dog_mixed], ["only people", c.person], ["nothing", c.empty], ["answered by the models", c.auto]] : [], all = parts.reduce((n, p) => n + p[1], 0) || 1;
  put($("#photos"), `<h2 class="title num">${c ? plural(c.all, "photo") : "Photos"}</h2>
    ${c && all > 1 ? `<div class="split" aria-hidden="true">${parts.filter(p => p[1]).map(p => `<i style="width:${p[1] / all * 100}%"></i>`).join("")}</div>` : '<div style="height:16px"></div>'}
    <p class="num">${c ? parts.filter(p => p[1]).map(p => `${p[1].toLocaleString()} ${p[0]}`).join(", ") + "." : ""} Your answers help the next training most.</p>
    ${c?.needs_boxes ? `<p style="margin-top:8px"><a href="/label?filter=needs_boxes">${plural(c.needs_boxes, "photo needs", "photos need")} a box</a></p>` : ""}
    ${d.missing_prelabels ? `<p class="quiet small" style="margin-top:8px">${plural(d.missing_prelabels, "photo waits", "photos wait")} for the big model. The next labeling handles them.</p>` : ""}
    <a class="pill go" href="/label">${d.unlabeled ? `Label ${plural(d.unlabeled, "photo")}` : "Label photos"}</a>`);
}

// ---- what happened ----
function headline(j) {
  const done = j.status === "done", text = j.detail || "";
  if (j.status === "refused") return [`${KIND[j.kind] || j.kind} did not start`, text.replace(/^refused: ./, m => m.at(-1).toUpperCase())];
  if (j.status === "failed") return [`${KIND[j.kind] || j.kind} stopped`, text];
  if (!done) return [`${KIND[j.kind] || j.kind}`, j.status === "running" ? "Running now." : "Waiting to start."];
  if (j.kind === "train") {
    const g = j.summary?.gate, used = /DEPLOYED/.test(text), h = j.exam;
    return [used ? "New version in use" : "New version not used", h ? `It caught ${h.caught} of ${plural(h.dogs, "dog")}.${g?.deployed ? ` The one ${used ? "before" : "in use"} caught ${g.deployed.caught}.` : ""}` : text];
  }
  if (j.kind === "labeler") return [/^SWAPPED/.test(text) ? "New labeling model in use" : "Labeling model kept", text];
  return [j.kind === "update" ? "Software update" : "Photos labeled by the models", text];
}
const score = x => `${x.caught} of ${x.caught + x.missed}, ${plural(x.false_fires, "false alarm")}`;
const stress = r => Object.entries(r).map(([n, v]) => `${n} ${v.caught} of ${v.dogs}${v.false_fires ? `, ${plural(v.false_fires, "false alarm")}` : ""}`).join("; ");
function facts(j) {
  const s = j.summary || {}, g = s.gate || {}, r = s.recipe, rows = [];
  if (g.deployed) rows.push(["New version", score(g.new)], ["Version in use then", score(g.deployed)], ["Decision", g.reason]);
  if (s.ncnn_truth) for (const t of ["0.5", "0.6", "0.7", "0.8"]) if (s.ncnn_truth[t]?.heldout) rows.push([`At ${t * 100}% sure`, score(s.ncnn_truth[t].heldout)]);
  if (s.robustness) rows.push(["Harder photos", stress(s.robustness)]);
  if (s.robustness_deployed) rows.push(["Harder photos, version in use then", stress(s.robustness_deployed)]);
  if (s.dataset) rows.push(["Photos", `${plural(s.dataset.train, "photo")} for learning${s.dataset.augmented ? ` (${s.dataset.augmented.toLocaleString()} of them altered copies)` : ""}, ${s.dataset.val.toLocaleString()} for the test${s.dataset.hand_boxed ? `, ${s.dataset.hand_boxed.toLocaleString()} with your boxes` : ""}`]);
  if (r) rows.push(["Recipe", `${r.epochs} rounds, batch ${r.batch}, ${r.freeze} frozen layers${r.augment_mode && r.augment_mode !== "off" ? `, ${r.augment_mode} copies` : ""}${r.init ? `, started from ${r.init}` : ""}`]);
  if (s.duration_s) rows.push(["Time", s.duration_s >= 90 ? plural(Math.round(s.duration_s / 60), "minute") : plural(Math.round(s.duration_s), "second")]);
  rows.push(["Started", j.auto ? "By itself" : "By you"]);
  return rows.filter(x => x[1]).map(([a, b]) => `<div><dt>${a}</dt><dd>${esc(b)}</dd></div>`).join("");
}
function drawHistory() {
  const el = $("#history"), open = [...el.querySelectorAll("details[open]")].map(x => x.dataset.job);
  if (!put(el, `<h2 class="title">What happened</h2>` + (d.jobs.map(j => {
    const [t, p] = headline(j), cost = j.summary?.cost_usd, report = j.status === "done" && (j.kind === "train" || j.kind === "labeler");
    return `<details data-job="${esc(j.id)}"><summary class="num"><span class="quiet">${date(j.updated_at)}</span><span><b>${esc(t)}</b>${p ? `<p>${esc(p)}</p>` : ""}</span><span>${cost != null ? "$" + cost.toFixed(2) : ""}</span>${CHEV}</summary>
      <dl class="facts num">${facts(j)}</dl><div class="pills">${["queued", "refused"].includes(j.status) ? "" : '<button class="pill slim" data-paper="log">See the log</button>'}${report ? '<button class="pill slim" data-paper="report">See the report</button>' : ""}</div></details>`;
  }).join("") || '<p class="quiet">Nothing yet. Start a training below.</p>'))) return;
  el.querySelectorAll("details").forEach(x => { x.open = open.includes(x.dataset.job); });
}
$("#history").addEventListener("click", async e => {
  const b = e.target.closest("[data-paper]");
  if (!b) return;
  const what = b.dataset.paper;
  try { paper(what === "log" ? "Log" : "Report", await api(`/api/training/${what}/${b.closest("details").dataset.job}`)); }
  catch (error) { toast(error.status === 404 ? `No ${what} was saved for this one` : `It didn’t load. ${why(error)}`); }
});

// ---- starting things, and the recipe ----
const HOURS = Array.from({length: 24}, (_, h) => [h, new Date(2000, 0, 1, h).toLocaleTimeString([], {hour: "numeric"}).toLowerCase()]);
const days = v => Math.round(v / 2.4) / 10;
const val = k => k === "train_days" ? days(d.settings.train_interval_hours) : k === "label_days" ? days(d.settings.label_interval_hours)
  : k === "augment" ? {true: "auto", false: "off"}[d.settings.augment] || d.settings.augment : d.settings[k];
const blocks = () => [
  {rows: [
    {is: "act", k: "train", l: "Start a training", d: "It learns from every labeled photo. It takes a few hours and uses your free credit."},
    {is: "act", k: "prelabel", l: "Label new photos with the models", d: "They answer the clear ones, so fewer are left for you."},
    {is: "more", l: "More to start", rows: [{is: "act", k: "labeler", l: "Train the labeling model", d: "The big model that answers photos. Rarely needed."}, {is: "act", k: "update", l: "Check for a software update"}]}]},
  {h: "By itself", rows: [
    {is: "step", k: "train_days", l: "Train every", unit: " days", words: {1: "day"}, by: 1, min: 1, max: 30},
    {is: "step", k: "label_days", l: "Label new photos every", unit: " days", words: {1: "day"}, by: 1, min: 1, max: 30},
    {is: "select", k: "nightly_prelabel_hour", l: "Start labeling at", o: HOURS},
    {is: "step", k: "min_new_labels", l: "Train only with this many new labels", by: 100, min: 100, max: 100000},
    {is: "step", k: "monthly_credits", l: "Free credit each month, in dollars", by: 5, min: 0, max: 100000}],
   f: "A training always follows a labeling, so it learns from the newest photos."},
  {rows: [{is: "more", l: "Recipe", d: "The defaults suit most kitchens.", rows: [
    {is: "step", k: "epochs", l: "Rounds", by: 10, min: 10, max: 500},
    {is: "step", k: "freeze", l: "Frozen layers", by: 1, min: 0, max: 23},
    {is: "select", k: "batch", l: "Photos per step", o: ["auto", 8, 16, 32, 64, 128].map(v => [v, v === "auto" ? "Automatic" : v])},
    {is: "select", k: "augment", l: "Altered copies", o: [["auto", "Automatic"], ["all", "Three per photo"], ["one", "One per photo"], ["off", "None"]]},
    {is: "select", k: "gpu", l: "Cloud computer", o: ["auto", "T4", "L4", "L40S", "A10G", "A100"].map(v => [v, v === "auto" ? "Automatic" : v])}]}]}];
async function save(k, v) {
  const change = k === "train_days" ? {train_interval_hours: Math.round(v * 24)} : k === "label_days" ? {label_interval_hours: Math.round(v * 24)}
    : {[k]: k === "nightly_prelabel_hour" || (k === "batch" && v !== "auto") ? +v : v};
  d.settings = (await api("/api/training/settings", change)).settings;
}
async function start(kind, params) {
  try {
    const r = await api("/api/training/request", {kind, params});
    toast(r.already_pending ? "That is already waiting to start" : "It starts within 30 minutes");
    tick();
  } catch (e) { toast(`Not started. ${why(e)}`); }
}
const ACTS = {
  train: () => ask("Start a training?", d.billing ? `You have used $${d.billing.metered_cost.toFixed(2)} of $${d.settings.monthly_credits} this month.${d.last_train?.summary?.cost_usd ? ` The last finished training cost $${d.last_train.summary.cost_usd.toFixed(2)}.` : ""} It is skipped if the credit left doesn’t cover it.` : "It runs in the cloud and uses your free credit.", "Start", () => start("train")),   // it uses the recipe saved here
  prelabel: () => start("prelabel"),
  update: () => start("update"),
  labeler: () => {
    ask("Train the labeling model?", "100 rounds is the full run and takes a few hours. 3 rounds is a quick try.", "Start", () => start("labeler", {epochs: +$("#rounds").value}));
    $("#ask-p").insertAdjacentHTML("beforeend", '<br><br><label>Rounds <select id="rounds" style="margin-left:8px"><option>100</option><option>50</option><option>20</option><option>3</option></select></label>');
  },
};
let drawn = "";
bindRows(controls, () => ({blocks: blocks(), val, save, acts: ACTS, redraw: () => { drawn = ""; drawControls(); }}));
function drawControls() {
  const now = JSON.stringify(d.settings);
  if (now === drawn || controls.busy()) return;
  drawn = now;
  drawRows(controls, [{html: '<h2 class="title">Start and schedule</h2>'}, ...blocks()], val);
}
