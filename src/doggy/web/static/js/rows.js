// Setting rows, drawn from short descriptions. Settings and Training share
// them. A row names its value with a key; `val(key)` reads it and
// `save(key, value)` stores it and may fail.
import {$$, CHEV, esc, svg, toast, why} from "./core.js";

const MINUS = svg('<path d="M4 12h16"/>', 16, 'stroke-width="3"'), PLUS = svg('<path d="M4 12h16M12 4v16"/>', 16, 'stroke-width="3"');
const shown = (v, r) => r.words?.[v] ?? `${typeof v === "number" && v % 1 ? v.toFixed(1) : v}${r.unit || ""}`;
const SAVED = '<span class="saved" role="status"></span>';

function row(r, val) {
  if (r.html) return r.html;
  const more = r.d ? `<small>${r.d}</small>` : "", id = "s-" + r.k, v = r.k && val(r.k);
  switch (r.is) {
    case "seg": return `<div class="row tall"><span class="l" id="${id}-l">${r.l}</span>${SAVED}<div class="seg" role="radiogroup" aria-labelledby="${id}-l">${r.o.map(o => `<label><input type="radio" name="${id}" data-k="${r.k}" value="${o}" ${v === o ? "checked" : ""}>${o}</label>`).join("")}</div></div>`;
    case "select": return `<div class="row"><label class="l" for="${id}">${r.l}${more}</label>${SAVED}<select id="${id}" data-k="${r.k}">${r.o.map(([o, l]) => `<option value="${o}" ${String(v) === String(o) ? "selected" : ""}>${l}</option>`).join("")}</select></div>`;
    case "switch": return `<div class="row"><label class="l" for="${id}">${r.l}${more}</label>${SAVED}<input class="sw" type="checkbox" role="switch" id="${id}" data-k="${r.k}" ${v ? "checked" : ""}></div>`;
    case "step": return `<div class="row"><span class="l" id="${id}-l">${r.l}${more}</span>${SAVED}<span class="stepper" role="group" aria-labelledby="${id}-l"><button data-step="${r.k}" data-by="${-r.by}" aria-label="Less" ${v <= r.min ? "disabled" : ""}>${MINUS}</button><output>${shown(v, r)}</output><button data-step="${r.k}" data-by="${r.by}" aria-label="More" ${v >= r.max ? "disabled" : ""}>${PLUS}</button></span></div>`;
    case "range": { // stored as a fraction, shown as a percentage
      const p = Math.round(v * 100);
      return `<div class="row tall"><label class="l" for="${id}">${r.l}${more}</label>${SAVED}<output class="v num" for="${id}">${p}%</output><input type="range" id="${id}" data-k="${r.k}" min="${r.min}" max="${r.max}" value="${p}" style="--p:${(p - r.min) / (r.max - r.min) * 100}%"></div>`;
    }
    case "pick": return `<div class="row"><input class="tick" type="radio" name="${id}" data-k="${r.k}" value="${esc(r.v)}" id="${id}-${esc(r.v)}" ${v === r.v ? "checked" : ""}><label class="l" for="${id}-${esc(r.v)}">${r.l}${more}</label>${SAVED}</div>`;
    case "value": return `<div class="row"><span class="l">${r.l}${more}</span><span class="v">${r.v}</span></div>`;
    case "file": return `<label class="row act" style="cursor:pointer"><span class="l">${r.l}<small style="font-weight:400" data-note>${r.d}</small></span><input class="vh" type="file" accept="${r.accept}" data-file="${r.k}"></label>`;
    case "more": return `<details data-more="${r.l}"><summary class="row"><span class="l">${r.l}${more}</span>${CHEV}</summary>${r.rows.map(x => row(x, val)).join("")}</details>`;
    case "link": return `<a class="row act" href="${r.href}" ${r.download ? "download" : ""}>${r.l}</a>`;
    case "act": return `<button class="row act" data-act="${r.k}"><span class="l">${r.l}${more && more.replace("<small", '<small style="font-weight:400"')}</span></button>`;
  }
}

/** blocks: [{h: heading, rows, f: footnote, html}] */
export function drawRows(root, blocks, val) {
  const open = $$("details[data-more]", root).filter(d => d.open).map(d => d.dataset.more), at = document.activeElement;
  const id = root.contains(at) && at.id, y = scrollY;
  root.innerHTML = blocks.filter(Boolean).map((b, i) => b.html || `<section>` + (b.h ? `<h3>${b.h}</h3>` : '<div class="gap"></div>')
    + `<div class="rows">${b.rows.filter(Boolean).map(r => row(r, val)).join("")}</div>` + (b.f ? `<p class="foot">${b.f}</p>` : "") + "</section>").join("");
  $$("details[data-more]", root).forEach(d => { d.open = open.includes(d.dataset.more); });
  if (id) document.getElementById(id)?.focus({preventScroll: true});
  scrollTo(0, y);
}
const all = blocks => blocks.filter(Boolean).flatMap(b => b.rows || []).filter(Boolean).flatMap(r => r.rows ? [r, ...r.rows] : [r]);

/** Bind once per container. `of()` gives {blocks, val, save, redraw, input,
 *  acts, files} for whatever is drawn in it now. */
export function bindRows(root, of) {
  const wait = {}, typing = {};   // typing: the newest value, until the device has it
  // A step goes out after a short pause, so ten taps are one save.
  const hold = (key, value, el) => {
    typing[key] = value;
    clearTimeout(wait[key]?.timer);
    const go = () => { delete wait[key]; send(key, value, el); };
    wait[key] = {go, timer: setTimeout(go, 500)};
  };
  const newer = (key, value) => wait[key] || (key in typing && typing[key] !== value);
  const send = async (key, value, el) => {
    const {save, redraw} = of(), note = el?.closest(".row")?.querySelector(".saved");
    try {
      await save(key, value);
      if (newer(key, value)) return;
      delete typing[key];
      if (note) { note.textContent = "Saved"; setTimeout(() => { note.textContent = ""; }, 2000); }
      root.dispatchEvent(new CustomEvent("saved", {detail: key}));
    } catch (e) {
      if (!newer(key, value)) delete typing[key];
      toast(`Not saved. ${why(e)}`);
      redraw();
    }
  };
  root.addEventListener("input", e => {
    const t = e.target;
    if (t.type !== "range") return;
    root.touched = Date.now();
    t.style.setProperty("--p", (t.value - t.min) / (t.max - t.min) * 100 + "%");
    t.closest(".row").querySelector("output").textContent = t.value + "%";
    of().input?.(t.dataset.k, t.value / 100);
  });
  root.addEventListener("change", e => {
    const t = e.target, k = t.dataset.k;
    if (t.dataset.file) return t.files[0] && of().files[t.dataset.file](t.files[0], t.closest(".row").querySelector("[data-note]")).finally(() => { t.value = ""; });
    if (!k) return;
    root.touched = Date.now();
    if (t.type === "range") hold(k, t.value / 100, t);   // arrow keys fire this on every step
    else send(k, t.type === "checkbox" ? t.checked : t.value, t);
  });
  root.addEventListener("click", e => {
    const s = e.target.closest("[data-step]"), a = e.target.closest("[data-act]");
    if (a) return of().acts[a.dataset.act]?.(a);
    if (!s) return;
    root.touched = Date.now();
    const k = s.dataset.step, {blocks, val} = of(), r = all(blocks).find(x => x.k === k);
    const now = typing[k] ?? val(k), v = Math.min(r.max, Math.max(r.min, Math.round((now + +s.dataset.by) * 10) / 10));
    hold(k, v, s);
    const group = s.closest(".stepper"), [less, more] = $$("button", group);
    group.querySelector("output").textContent = shown(v, r);
    less.disabled = v <= r.min;
    more.disabled = v >= r.max;
  });
  // Leaving the page saves what a pause was still holding back.
  addEventListener("pagehide", () => { for (const w of Object.values(wait)) { clearTimeout(w.timer); w.go(); } });
  /** True while a value the user set hasn't reached the device. */
  root.pending = () => Object.keys(typing).length > 0;
  /** True while a redraw would fight the user's own change. */
  root.busy = () => root.pending() || Date.now() - (root.touched || 0) < 1500;
}
