// The headline and the eye inside its letter O.
import {$, $$} from "./core.js";

// The outer contour of the font's own O.
const RING = "M277 12Q193 12 138 -24Q84 -60 57 -138Q30 -217 30 -344Q30 -471 57 -550Q84 -628 138 -664Q193 -700 277 -700Q361 -700 416 -664Q471 -628 498 -550Q524 -471 524 -344Q524 -217 498 -138Q471 -60 416 -24Q361 12 277 12Z";
const oh = (x, y, dx = 0, dy = 0) => RING.replace(/(-?\d+) (-?\d+)/g,
  (_, a, b) => Math.round(277 + dx + (a - 277) * x) + " " + Math.round(-344 + dy + (+b + 344) * y));

export function eye(kind, small) {
  const p = (c, d) => `<path class="${c}" d="${d}"/>`, w = kind === "wide", ring = p("ring", RING);
  if (kind === "empty") return `<path class="ring" fill-rule="evenodd" d="${RING + oh(.5, .66)}"/>`;
  if (kind === "shut") return ring + `<path class="lid shut" ${small ? 'style="stroke-width:56"' : ""} d="M108 -350Q277 -190 446 -350M158 -258L118 -186M277 -216V-128M396 -258L436 -186"/>`;
  if (kind === "half") return ring + p("white upper", oh(.74, .8)) + `<svg x="0" y="-372" width="554" height="480" viewBox="0 -372 554 480">${p("white", oh(.74, .8))}<g class="pu" style="--tx:44;--ty:0">${p("iris", oh(.44, .4))}</g></svg><path class="edge" ${small ? 'style="stroke-width:62"' : ""} d="M84 -372H470"/>`;
  return ring + `<g class="ball">${p("white", w ? oh(.74, .81) : oh(.64, .74))}<g class="pu" style="--tx:${w ? 52 : 44};--ty:${w ? 115 : 110}">${p("iris", w ? oh(.46, .42) : oh(.38, .36))}${small ? "" : p("white", w ? oh(.13, .105, 40, -72) : oh(.11, .09, 34, -62))}</g></g>`;
}
export const eyelet = kind => `<svg class="eyelet" viewBox="30 -700 494 712" aria-hidden="true">${eye(kind, 1)}</svg>`;
export const eyes = (text, kind, small) => text.replace(/o/gi, m =>
  `<span class="o">${m}<svg viewBox="0 -878 554 1088" aria-hidden="true">${eye(kind, small)}</svg></span>`);

/** Every open eye looks at the dog, or at the picture when there is none. */
export function look(box) {
  const r = $("#live").getBoundingClientRect();
  const x = r.left + r.width * (box ? (box[0] + box[2]) / 2 : .5), y = r.top + r.height * (box ? (box[1] + box[3]) / 2 : .5);
  $$(".o").forEach(o => {
    const e = o.getBoundingClientRect(), a = x - e.left - e.width / 2, b = y - e.top - e.height / 2, d = Math.hypot(a, b) || 1;
    if (!r.width || !e.width) return o.removeAttribute("style");
    o.style.cssText = `--lx:${(a / d).toFixed(2)};--ly:${(b / d).toFixed(2)}`;
  });
}

const ctx = document.createElement("canvas").getContext("2d");
/** Set a phrase as large as its space allows, trying every way to break it
 *  into up to three lines. `kind` puts eyes in its O's. */
export function fit(el, text = el.dataset.text, kind = el.dataset.eye) {
  el.dataset.text = text || "";
  if (kind) el.dataset.eye = kind;
  const words = el.dataset.text.split(" "), W = el.clientWidth;
  if (!words[0] || !W) return;
  const st = getComputedStyle(el), probe = document.createElement("i");
  probe.style.cssText = "position:absolute;height:var(--h)";
  el.append(probe);
  const H = probe.offsetHeight;
  probe.remove();
  ctx.font = `900 100px ${st.fontFamily}`;
  const em = k => parseFloat(st[k]) / parseFloat(st.fontSize) || 0;
  const ls = em("letterSpacing"), ws = em("wordSpacing"), lh = em("lineHeight") || .8;
  const width = s => (kind ? s.toUpperCase().split(/(O)/) : [s.toUpperCase()])
    .reduce((n, t) => n + ctx.measureText(t).width / 100, 0) + ls * s.length + ws * (s.split(/\s/).length - 1);
  let best = {size: 0};
  for (let m = 0; m < 1 << (words.length - 1); m++) {
    const lines = [words[0]];
    words.slice(1).forEach((w, i) => m >> i & 1 ? lines.push(w) : lines[lines.length - 1] += " " + w);
    if (lines.length > 3) continue;
    const size = Math.min(W / Math.max(...lines.map(width)), H / (lines.length * lh));
    if (size > best.size + .5) best = {size, lines};
  }
  el.style.fontSize = Math.floor(best.size) + "px";
  const safe = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  el.innerHTML = best.lines.map(l => `<span>${kind ? eyes(safe(l), kind) : safe(l)} </span>`).join("");
}

/** The tab icon is the same eye on the state's color. */
export function tabIcon(kind) {
  const c = getComputedStyle(document.body), bg = c.getPropertyValue("--band").trim() || "#fff", on = c.getPropertyValue("--on").trim() || "#000";
  $("link[rel=icon]").href = "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="-133 -754 820 820"><style>.ring{fill:${on}}.white{fill:#fff}.lid{stroke:${bg};fill:none}.edge{stroke:#000}</style><rect x="-133" y="-754" width="820" height="820" rx="180" fill="${bg}"/>${eye(kind, 1)}</svg>`);
}
