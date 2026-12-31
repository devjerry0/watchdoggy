// Label: one photo, one question. And the editor for wrong boxes.
import {$, $$, api, esc, place, put, say, toast, why} from "./core.js";

const LISTS = [
  ["To do", [["unlabeled", "To check"], ["disputed", "Models disagree"], ["needs_boxes", "Boxes missing"]]],
  ["Done", [["dog", "Dog"], ["dog_mixed", "Dog, wrong box"], ["person", "Only people"], ["empty", "Nothing"], ["skip", "Skipped"]]],
  ["Other", [["auto", "Answered by the models"], ["no_prelabels", "Not checked by the big model"], ["exam", "Used in the test"], ["all", "All photos"]]],
];
const NAME = Object.fromEntries(LISTS.flatMap(g => g[1]));
const SAID = {dog: "dog", dog_mixed: "dog, wrong box", person: "only people", empty: "nothing", no_dog: "not a dog", skip: "skipped"};
const ANSWERS = [["dog", "Dog", "D"], ["wrong", "Dog, wrong box", "W"], ["person", "Only people", "P"], ["empty", "Nothing", "N"]];
const KEYS = {d: "dog", w: "wrong", m: "wrong", f: "wrong", p: "person", n: "empty", b: "empty", s: "skip"};
const REASONS = {fire: "The sound played.", suppressed: "It ignored a shape that looked like a dog.", borderline: "It was unsure.",
  person_activity: "Someone was in the kitchen.", periodic: "A photo of the counter, taken now and then.", user_marked_fp: "You marked this visit “not a dog”.",
  fire_context: "Taken just before a sound.", flicker: "It saw a dog for a moment."};

let which = "unlabeled", frames = [], counts = {}, at = 0, photo = null, history = [], busy = false, loading = false, here = false, asked = 0;
const stage = $("#stage"), layer = $("#photo"), side = $("#lside"), film = $("#film");

// ---- lists and photos ----
export async function enter(query) {
  here = true;
  const filter = query.get("filter"), frame = query.get("frame");
  if (filter && NAME[filter]) which = filter;
  else if (frame) which = "all";
  await loadList(frame);
}
export function leave() { here = false; fix = null; }
/** True while leaving would lose boxes the user has changed. */
export const editing = () => !!fix?.changed;

async function loadList(name) {
  const mine = ++asked;
  loading = true;   // the photos still on the page belong to the old list
  fix = photo = null;
  try {
    const d = await api("/api/dataset/frames?filter=" + which, undefined, {wait: 30000});
    if (mine !== asked) return;
    [frames, counts, loading] = [d.frames, d.counts, false];
  } catch (e) {
    if (mine !== asked) return;
    [frames, loading] = [[], false];
    drawFilm();
    layer.innerHTML = "";
    side.innerHTML = `<h1 class="title">The photos didn’t load</h1><p class="quiet">${esc(why(e))}</p><div class="tools"><button class="pill go" data-again>Try again</button></div>`;
    return;
  }
  let i = name ? frames.findIndex(f => f.name === name) : 0;
  if (name && i < 0) { frames.unshift({name, verdict: null}); i = 0; }   // a link to a photo past the newest 400
  drawFilm();
  select(Math.max(0, i));
}
async function select(i) {
  at = i;
  fix = photo = null;   // no answer may land on the next photo before it shows
  near(false);
  const f = frames[at], mine = ++asked;
  markFilm();
  if (!f) return draw();
  try {
    const d = await api("/api/dataset/sample/" + encodeURIComponent(f.name)), img = new Image();
    if (mine !== asked) return;
    Object.assign(img, {src: d.image, alt: "Photo to label", draggable: false});
    await img.decode();   // nobody can answer for a photo they can't see yet
    if (mine === asked) photo = {...d, img};
  } catch (e) {
    if (mine !== asked) return;
    if (e.status === 404) { frames.splice(at, 1); drawFilm(); toast("That photo is no longer saved"); return select(Math.min(at, frames.length - 1)); }
    draw();
    return toast(`The photo didn’t load. ${why(e)}`);
  }
  if (mine !== asked) return;
  draw();
  const next = frames[at + 1];
  if (next) new Image().src = `/dataset/${next.name}.jpg`;
}
function drawFilm() {
  put(film, frames.map((f, i) => `<button data-i="${i}" aria-label="Photo ${i + 1}${f.verdict ? ", " + (SAID[f.verdict] || f.verdict) : ""}"><img loading="lazy" src="/dataset/thumb/${encodeURIComponent(f.name)}.jpg" alt="">${f.verdict ? `<i class="${f.auto ? "auto" : ""}"></i>` : ""}</button>`).join(""));
  film.hidden = !frames.length;
}
function markFilm() {
  film.querySelector("[aria-current]")?.removeAttribute("aria-current");
  const b = film.children[at];
  if (!b) return;
  b.setAttribute("aria-current", "true");
  film.scrollTo({left: b.offsetLeft - film.clientWidth / 2 + 40});
}
const go = i => guard(() => loading ? null : select(i));
film.onclick = e => { const b = e.target.closest("[data-i]"); if (b) go(+b.dataset.i); };
/** Moving away in the middle of fixing boxes would lose them, and while an
 *  answer is being saved the list is about to move by itself. */
const guard = fn => busy ? null : editing() ? toast("Save or cancel the boxes first") : fn();

// ---- what to show ----
function machineBoxes() {
  const big = photo.prelabels?.boxes, d = photo.detections || {};
  if (big?.length) return big.map(b => ({label: b.label, box: b.box}));
  return [...(d.targets || []).map(b => ({label: "dog", box: b.box, sure: b.confidence})), ...(d.people || []).map(b => ({label: "person", box: b.box}))];
}
/** Your boxes win over the big model's, and those over the detector's own.
 *  When the models disagree, both are shown: the detector's are dashed. */
function boxes() {
  if (photo.human_boxes) return photo.human_boxes;   // an empty list says nobody is there
  const d = photo.detections || {}, list = machineBoxes();
  const dashed = photo.disputed || (!photo.prelabels && d.suppressed?.length)
    ? [...(photo.prelabels ? d.targets || [] : []), ...(d.suppressed || [])].map(b => ({label: b.label, box: b.box, sure: b.confidence, faint: true})) : [];
  return [...list, ...dashed];
}
const W = () => $("img", layer)?.naturalWidth || 640, H = () => $("img", layer)?.naturalHeight || 480;
const css = b => place([b[0] / W(), b[1] / H(), b[2] / W(), b[3] / H()]);
const word = b => (b.label === "person" ? "Person" : b.label[0].toUpperCase() + b.label.slice(1)) + (b.sure ? ` ${Math.round(b.sure * 100)}%` : "");
const kind = b => `${b.faint ? "faint" : b.label === "person" ? "person" : "dog"} ${b.box[1] / H() < .07 ? "tagin" : ""}`;
function drawBoxes() {
  $$(".b", layer).forEach(b => b.remove());
  if (!photo) return;
  const l = fix ? fix.boxes : boxes(), tag = fix ? "button" : "div";
  layer.insertAdjacentHTML("beforeend", l.map((b, i) => `<${tag} class="b ${kind(b)}" ${fix ? `data-box="${i}" aria-pressed="${i === fix.i}" aria-label="${word(b)} box ${i + 1}"` : ""} style="${css(b.box)}"><span>${word(b)}</span>${fix && i === fix.i ? [0, 1, 2, 3].map(c => `<i data-corner="${c}"></i>`).join("") : ""}</${tag}>`).join(""));
}
function reasons() {
  const r = (photo.reasons || []).map(x => REASONS[x] || x);
  if (photo.disputed) {
    const says = SAID[photo.disputed.model_says] || photo.disputed.model_says, sure = photo.disputed.nano_conf;
    r.unshift(photo.verdict ? `You said ${SAID[photo.verdict] || photo.verdict}. The models say ${says}. Your next answer settles it.`
      : `The two models gave different answers. The detector says ${says}${sure ? `, ${Math.round(sure * 100)}% sure` : ""}.`);
  } else if (photo.verdict) r.unshift(`You said: ${SAID[photo.verdict] || photo.verdict}.`);
  else if (photo.auto_label) r.unshift(`Both models said: ${SAID[photo.auto_label.verdict] || photo.auto_label.verdict}. Your answer replaces theirs.`);
  if (photo.human_boxes?.length) r.push("You drew these boxes.");
  return esc(r.join(" "));
}
function draw() {
  if (!here) return;
  const n = counts[which] ?? 0;
  const queue = `<div class="queue"><label class="vh" for="q">Photos to show</label><select id="q">${LISTS.map(([g, l]) => `<optgroup label="${g}">${l.map(([k, t]) => `<option value="${k}" ${k === which ? "selected" : ""}>${t}, ${(counts[k] ?? 0).toLocaleString()}</option>`).join("")}</optgroup>`).join("")}</select>
    <button class="pill slim" data-undo ${history.length ? "" : "disabled"}>Undo <kbd>Z</kbd></button></div>`;
  $("#lhelp").innerHTML = frames.length ? `${n > frames.length ? `Showing ${frames.length} of ${n.toLocaleString()}. ` : ""}A person can be in the photo too: “Dog” only asks whether a dog is there.<span class="keys"> Arrow keys move between photos.</span>` : "";
  if (!photo) {
    layer.innerHTML = "";
    side.innerHTML = queue + (frames.length ? "" : `<h1 class="title">${which === "unlabeled" ? "All done" : "No photos here"}</h1><p class="quiet">${which === "unlabeled" ? "Nothing is left to check. The next training uses your answers." : "This list is empty."}</p><div class="tools"><a class="pill go" href="/training">See training</a></div>`);
    return;
  }
  if (!layer.contains(photo.img)) layer.replaceChildren(photo.img);
  stage.classList.toggle("fix", !!fix);
  drawBoxes();
  if (fix) return drawFix(queue);
  const seen = photo.disputed ? "" : machineBoxes().some(b => b.label === "dog") ? "dog" : "";
  const guess = photo.verdict || photo.auto_label?.verdict || photo.suggested || seen, pick = guess === "dog_mixed" ? "wrong" : guess === "no_dog" ? "person" : guess;
  side.innerHTML = queue + `<h1 class="title">Is there a dog?</h1><p class="quiet">${reasons()}</p>
    <div class="verdicts">${ANSWERS.map(([k, l, key]) => `<button class="pill ${k === pick ? "go" : ""}" data-say="${k}">${l} <kbd>${key}</kbd></button>`).join("")}<button class="pill" data-say="skip" style="grid-column:1/-1;background:none">Skip this photo <kbd>S</kbd></button></div>`;
}

// ---- answers ----
const WORK = ["unlabeled", "disputed", "needs_boxes"];
async function answer(verdict, more = {}) {
  if (busy || !photo) return;
  busy = true;
  const f = frames[at], old = counts;   // a list loaded meanwhile counts it already
  try {
    const r = await api("/api/dataset/label", {name: f.name, verdict, ...more});
    history.push({name: f.name, labeled_at: r.labeled_at, which});
    for (const k in r.moved) old[k] = (old[k] ?? 0) + r.moved[k];
    say(`Saved: ${SAID[verdict]}`);
    fix = null;
    if (loading || frames[at] !== f) { /* the page was left and opened again meanwhile */ }
    // In a to-do list the finished photo leaves; elsewhere it stays.
    else if (WORK.includes(which) && r.moved[which] < 0) {
      frames.splice(at, 1);
      film._html = null;
      film.children[at]?.remove();
      $$("[data-i]", film).forEach((b, i) => { b.dataset.i = i; });
      if (!frames.length && counts[which] > 0) await loadList(); else await select(Math.min(at, frames.length - 1));
    } else {
      Object.assign(f, {verdict, auto: false});
      drawFilm();
      await select(more.boxes ? at : Math.min(at + 1, frames.length - 1));
    }
    if (matchMedia("(pointer:fine)").matches) $(".verdicts .go", side)?.focus({preventScroll: true});
  } catch (e) { toast(`Not saved. ${why(e)}`); }
  busy = false;
}
async function undo() {
  const last = history.at(-1);
  if (!last || busy || fix) return;
  busy = true;
  try {
    await api("/api/dataset/label", {name: last.name, verdict: "undo", labeled_at: last.labeled_at});
    history.pop();
    which = last.which;
    say("Undone");
    await loadList(last.name);
  } catch (e) {
    if (e.status === 409 || e.status === 404) { history.pop(); toast("That photo changed since, so nothing was undone"); draw(); }
    else toast(`Not undone. ${why(e)}`);
  }
  busy = false;
}
side.addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.say === "wrong") return startFix();
  if (b.dataset.say) return answer(b.dataset.say);
  if ("undo" in b.dataset) return undo();
  if ("again" in b.dataset) return loadList();
  if (b.dataset.fix && fix) FIX[b.dataset.fix]();
});
side.addEventListener("change", e => {
  if (e.target.id === "q") {
    const to = e.target.value;
    e.target.value = which;
    guard(() => { which = to; loadList(); });
  } else if (e.target.name === "cls") setClass(e.target.value);
});

// ---- fixing boxes. What you save replaces every box, so a dog or person
// left out teaches the model that nothing is there ----
let fix = null;   // {boxes, i: picked, cls, changed}
function startFix() {
  if (!photo || fix) return;
  near(false);
  fix = {boxes: (photo.human_boxes || machineBoxes()).map(b => ({label: b.label === "person" ? "person" : "dog", box: [...b.box]})), i: -1, cls: "dog", changed: false};
  draw();
}
function drawFix(queue) {
  const dogs = fix.boxes.some(b => b.label === "dog"), picked = fix.boxes[fix.i];
  side.innerHTML = queue + `<h1 class="title">${dogs ? "Fix the boxes" : "Draw a box around the dog"}</h1><p class="quiet">Drag on the photo to draw. Tap a box to move, resize or delete it. Box every dog and every person.</p>
    <div class="tools"><div class="seg" role="radiogroup" aria-label="${picked ? "This box is" : "New boxes are"}">${[["dog", "Dog", 1], ["person", "Person", 2]].map(([k, l, n]) => `<label><input type="radio" name="cls" value="${k}" ${(picked?.label || fix.cls) === k ? "checked" : ""}><span>${l} <kbd>${n}</kbd></span></label>`).join("")}</div>
    <button class="pill slim" data-fix="add">Add a box</button><button class="pill slim" data-fix="remove" ${picked ? "" : "disabled"}>Delete box</button><button class="pill slim" data-fix="clear" ${fix.boxes.length ? "" : "disabled"}>Delete all</button><button class="pill slim" data-fix="machine" ${machineBoxes().length ? "" : "disabled"}>Copy the model’s boxes</button></div>
    <div class="verdicts"><button class="pill go" data-fix="save" style="grid-column:1/-1">Save boxes <kbd>Enter</kbd></button><button class="pill" data-fix="later">Save without fixing</button><button class="pill" data-fix="cancel">Cancel <kbd>Esc</kbd></button></div>`;
}
const touched = () => { fix.changed = true; draw(); };
const setClass = c => { if (!fix) return; fix.cls = c; if (fix.boxes[fix.i]) { fix.boxes[fix.i].label = c; fix.changed = true; } draw(); };
const FIX = {
  add: () => { fix.boxes.push({label: fix.cls, box: [W() * .35, H() * .35, W() * .65, H() * .65]}); fix.i = fix.boxes.length - 1; touched(); focusBox(); },
  remove: () => { if (fix.i < 0) return; fix.boxes.splice(fix.i, 1); fix.i = -1; touched(); },
  clear: () => { fix.boxes = []; fix.i = -1; touched(); },
  machine: () => { fix.boxes = machineBoxes().map(b => ({label: b.label === "person" ? "person" : "dog", box: [...b.box]})); fix.i = -1; touched(); },
  cancel: () => { fix = null; draw(); },
  later: () => answer("dog_mixed"),
  save: () => answer(fix.boxes.some(b => b.label === "dog") ? "dog" : fix.boxes.length ? "person" : "empty",
    {boxes: fix.boxes.map(b => ({label: b.label, box: b.box.map(v => Math.round(v * 10) / 10)}))}),
};
const focusBox = () => $(`[data-box="${fix.i}"]`, layer)?.focus({preventScroll: true});
const point = e => { const r = layer.getBoundingClientRect(); return [Math.max(0, Math.min(W(), (e.clientX - r.left) / r.width * W())), Math.max(0, Math.min(H(), (e.clientY - r.top) / r.height * H()))]; };
const rect = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
function shift(b, dx, dy) {
  const w = b[2] - b[0], h = b[3] - b[1], l = Math.max(0, Math.min(W() - w, b[0] + dx)), t = Math.max(0, Math.min(H() - h, b[1] + dy));
  return [l, t, l + w, t + h];
}
let drag = null;   // {does: draw|move|resize, from, was}
stage.addEventListener("pointerdown", e => {
  if (!fix || e.button) return;
  const p = point(e), corner = e.target.closest("[data-corner]"), hit = e.target.closest("[data-box]");
  stage.setPointerCapture(e.pointerId);
  if (corner) { const b = fix.boxes[fix.i].box, c = +corner.dataset.corner; drag = {does: "resize", from: [b[c % 2 ? 0 : 2], b[c < 2 ? 3 : 1]]}; return; }
  if (hit) { fix.i = +hit.dataset.box; drag = {does: "move", from: p, was: [...fix.boxes[fix.i].box]}; }
  else { fix.i = -1; drag = {does: "draw", from: p}; }
  draw();
});
stage.addEventListener("pointermove", e => {
  if (!fix || !drag) return;
  const p = point(e), far = Math.hypot(p[0] - drag.from[0], p[1] - drag.from[1]) > 5 * W() / stage.clientWidth;
  if (!drag.moved && !far && drag.does !== "resize") return;
  if (drag.does === "draw" && !drag.moved) { fix.boxes.push({label: fix.cls, box: rect(drag.from, p)}); fix.i = fix.boxes.length - 1; }
  drag.moved = fix.changed = true;
  fix.boxes[fix.i].box = drag.does === "move" ? shift(drag.was, p[0] - drag.from[0], p[1] - drag.from[1]) : rect(drag.from, p);
  drawBoxes();
});
for (const end of ["pointerup", "pointercancel"]) stage.addEventListener(end, () => {
  if (!fix || !drag) return;
  const b = fix.boxes[fix.i]?.box;
  // A slip of the finger is not a box.
  if (drag.does !== "move" && b && (b[2] - b[0] < 8 || b[3] - b[1] < 8)) { fix.boxes.splice(fix.i, 1); fix.i = -1; }
  drag = null;
  draw();
  focusBox();
});
stage.addEventListener("click", e => {
  if (fix) { const b = e.detail === 0 && e.target.closest("[data-box]"); if (b) { fix.i = +b.dataset.box; draw(); focusBox(); } return; }
  if (photo) near(!stage.classList.contains("near"), e);
});
/** Tap the photo to look closer at that spot. */
function near(on, e) {
  stage.classList.toggle("near", on);
  if (on) { const r = stage.getBoundingClientRect(); layer.style.transformOrigin = `${(e.clientX - r.left) / r.width * 100}% ${(e.clientY - r.top) / r.height * 100}%`; }
  layer.style.transform = on ? "scale(2.2)" : "";
}

addEventListener("keydown", e => {
  if (!here || e.metaKey || e.ctrlKey || e.altKey || e.target.matches("select,input:not([type=radio])") || document.querySelector("dialog[open]")) return;
  const k = e.key.toLowerCase();
  if (fix) {
    const arrow = {arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1]}[k], box = e.target.closest("[data-box]");
    if (k === "escape") FIX.cancel();
    else if (k === "enter" && !e.target.closest("button:not([data-box])")) { e.preventDefault(); FIX.save(); }
    else if (k === "1" || k === "2") setClass(k === "1" ? "dog" : "person");
    else if (k === "backspace" || k === "delete") { e.preventDefault(); FIX.remove(); }
    else if (arrow && box) {   // arrows move a box, with Shift they resize it
      e.preventDefault();
      fix.i = +box.dataset.box;
      const b = fix.boxes[fix.i], [dx, dy] = arrow.map(v => v * 6);
      b.box = e.shiftKey ? [b.box[0], b.box[1], Math.max(b.box[0] + 8, Math.min(W(), b.box[2] + dx)), Math.max(b.box[1] + 8, Math.min(H(), b.box[3] + dy))] : shift(b.box, dx, dy);
      touched();
      focusBox();
    }
    return;   // an answer key must never go off in the middle of drawing
  }
  if (e.target.matches("input")) return;
  if (k === "z" || k === "u") undo();
  else if (k === "arrowleft" || k === "arrowright") { if (!frames.length) return; e.preventDefault(); go((at + (k === "arrowleft" ? -1 : 1) + frames.length) % frames.length); }
  else if (KEYS[k] === "wrong") startFix();
  else if (KEYS[k]) answer(KEYS[k]);
});
