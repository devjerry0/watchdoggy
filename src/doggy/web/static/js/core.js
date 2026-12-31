// Small helpers every page uses.
export const $ = (s, root = document) => root.querySelector(s);
export const $$ = (s, root = document) => [...root.querySelectorAll(s)];
export const esc = s => String(s).replace(/[&<>"']/g,
  c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const plural = (n, one, many = one + "s") => `${n.toLocaleString()} ${n === 1 ? one : many}`;
export const list = words => words.join(", ").replace(/, ([^,]*)$/, " and $1");
export const wide = () => matchMedia("(min-width:900px)").matches;
export const still = () => matchMedia("(prefers-reduced-motion:reduce)").matches;

export const svg = (path, size = 24, extra = "") =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" ${extra}>${path}</svg>`;
export const CHEV = '<svg class="chev" width="16" height="16" viewBox="0 0 20 20" aria-hidden="true"><path d="M7.5 4l6 6-6 6"/></svg>';
export const DONE = svg('<circle cx="12" cy="12" r="10" fill="currentColor" stroke="none"/><path d="m7.5 12.5 3 3 6-6.5" stroke="var(--bg)"/>', 20);
export const WAITING = svg('<circle cx="12" cy="12" r="10"/>', 20);
export const HALFWAY = svg('<circle cx="12" cy="12" r="10"/><path d="M12 2a10 10 0 0 1 0 20z" fill="currentColor"/>', 20);
export const PLAYING = svg('<path d="M4 9.5v5h3.5L12 19V5L7.5 9.5z" fill="currentColor"/><path d="M15.5 9a4.5 4.5 0 0 1 0 6M18 6.5a8 8 0 0 1 0 11"/>', 20);

// ---- time ----
export const time = d => new Date(d).toLocaleTimeString([], {hour: "numeric", minute: "2-digit"})
  .toLowerCase().replace(/\s/g, "\u00a0");
const midnight = d => { const m = new Date(d); m.setHours(0, 0, 0, 0); return m; };
/** Whole days back from today: 0 today, 1 yesterday. */
export const daysAgo = d => Math.round((midnight(Date.now()) - midnight(d)) / 864e5);
export function dayName(d) {
  const n = daysAgo(d);
  if (n === 0) return "Today";
  if (n === 1) return "Yesterday";
  return new Date(d).toLocaleDateString([], n > 1 && n < 7 ? {weekday: "long"}
    : {weekday: "short", day: "numeric", month: "short"});
}
/** "5:00 pm", or "Monday 7:00 am" when that isn't within the day. */
export const until = d => (d - Date.now() > 18 * 36e5
  ? new Date(d).toLocaleDateString([], {weekday: "long"}) + " " : "") + time(d);
export const seconds = v => plural(+(+v).toFixed(1), "second");
export function ago(ts) {
  if (!ts) return "never";
  const m = Math.round((Date.now() / 1000 - ts) / 60);
  if (m < 1) return "just now";
  if (m < 60) return plural(m, "minute") + " ago";
  if (m < 2880) return plural(Math.round(m / 60), "hour") + " ago";
  return plural(Math.round(m / 1440), "day") + " ago";
}
export const size = b => b >= 2 ** 30 ? +(b / 2 ** 30).toFixed(1) + " GB" : b >= 2 ** 20 ? +(b / 2 ** 20).toFixed(1) + " MB" : Math.ceil(b / 1024) + " KB";

// ---- talking to the device ----
/** GET, or POST when there is a body. Throws on any failure, with the
 *  server's own sentence as the message when it sent one. */
export async function api(path, body, {method, wait = 10000, keepalive = false} = {}) {
  const init = {method: method || (body === undefined ? "GET" : "POST"), keepalive};
  if (wait) init.signal = AbortSignal.timeout(wait);
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.headers = {"Content-Type": "application/json"};
    init.body = JSON.stringify(body);
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    const detail = (await r.json().catch(() => ({}))).detail;
    const error = new Error(typeof detail === "string" ? detail : "");
    error.status = r.status;
    throw error;
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r.text();
}
/** What to add to "Not saved." so the user knows what to do. */
export const why = e => !e.status ? "It didn’t answer. Try again."
  : !e.message || e.message.includes("\n") ? "Try again."   // a validator's dump, not a sentence
  : e.message[0].toUpperCase() + e.message.slice(1).replace(/\.?$/, ".");

// ---- messages ----
let gone = null, timer;
/** A short message at the bottom. With `act` it has one button; `after` runs
 *  once the message leaves without that button being pressed. */
export function toast(text, {act, fn, after} = {}) {
  settle();
  const t = $("#toast"), on = document.fullscreenElement || $$("dialog[open]").at(-1) || document.body;
  if (t.parentNode !== on) on.append(t);   // these cover everything outside them
  t.textContent = text;
  if (act) {
    const b = document.createElement("button");
    b.textContent = act;
    b.onclick = () => { gone = null; settle(); fn(); };
    t.append(b);
  }
  gone = after || null;
  t.classList.add("on");
  timer = setTimeout(settle, act ? 7000 : 3500);
}
/** Close the message and do what was waiting for it. */
export function settle() {
  clearTimeout(timer);
  $("#toast").classList.remove("on");
  const run = gone;
  gone = null;
  run?.();
}
addEventListener("pagehide", settle);

/** For screen readers only. */
export const say = text => { $("#say").textContent = text; };

export function ask(title, text, ok, fn) {
  $("#ask-t").textContent = title;
  $("#ask-p").textContent = text;
  $("#ask-ok").textContent = ok;
  $("#ask-ok").onclick = () => { $("#ask").close(); fn(); };
  $("#ask").showModal();
}
export function paper(title, text) {
  $("#paper-t").textContent = title;
  $("#paper-p").textContent = text;
  $("#paper").showModal();
}

/** app.js puts the router here, so pages can move without importing it. */
export const nav = {go: null};

/** Set HTML only when it differs, so a poll never steals focus or hover. */
export function put(el, html) {
  if (el._html === html) return false;
  el._html = html;
  el.innerHTML = html;
  return true;
}

// ---- pictures: 640x480 from the camera ----
export const place = b => `left:${b[0] * 100}%;top:${b[1] * 100}%;width:${(b[2] - b[0]) * 100}%;height:${(b[3] - b[1]) * 100}%`;
/** An <img> cropped around the animal. It leans toward the middle so the
 *  picture keeps its place. Visits saved before boxes existed show it all. */
export function cropped(src, box, ratio, near = 1) {
  const img = style => `<img src="${esc(src)}" alt="" loading="lazy" ${style}>`;
  if (!box) return img('class="whole"');
  const [a, b, c, d] = [box[0] * 640, box[1] * 480, box[2] * 640, box[3] * 480];
  let h = Math.min(480, Math.max((d - b) * 1.75, (c - a) * 1.35 / ratio, near * 345)), w = h * ratio;
  if (w > 640) { w = 640; h = w / ratio; }
  const x = (a + c) / 2 + (330 - (a + c) / 2) * .18 * near, y = (b + d) / 2 + h * .06 * near;
  const left = Math.max(0, Math.min(640 - w, x - w / 2)), top = Math.max(0, Math.min(480 - h, y - h / 2));
  return img(`style="width:${64000 / w}%;left:${-100 * left / w}%;top:${-100 * top / h}%"`);
}
