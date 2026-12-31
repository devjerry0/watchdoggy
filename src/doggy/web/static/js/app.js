// The frame around the pages: the address, the menu, and the state every page
// shows the same way.
import {$, $$, nav, put, say, settle, svg, time, toast} from "./core.js";
import {hasPicture, live, onStatus, poll, showPicture, watchClosely} from "./live.js";
import {eyelet, eyes, fit, look, tabIcon} from "./eye.js";
import {LOOK} from "./state.js";
import * as home from "./home.js";
import * as label from "./label.js";
import * as training from "./training.js";
import * as settings from "./settings.js";

// ---- menu ----
const MENU = [["/", "Home", '<path d="M4 11 12 4l8 7v8.5a.5.5 0 0 1-.5.5h-15a.5.5 0 0 1-.5-.5z"/>'], ["/label", "Label", '<path d="M4 4h8l8 8-8 8-8-8z"/><circle cx="8" cy="8" r=".6"/>'], ["/training", "Training", '<path d="M4 20v-6h4v6zM10 20V9h4v11zM16 20V4h4v16z"/>'], ["/settings", "Settings", '<path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="3"/><circle cx="8" cy="17" r="3"/>']];
const menu = icons => MENU.map(([href, name, path]) => `<a href="${href}">${icons ? svg(path) : ""}<span>${name}</span></a>`).join("");
$("#nav1").innerHTML = menu(false);
$("#nav2").innerHTML = menu(true);

// ---- pages ----
const PAGES = {
  home: {tab: "/", enter: () => {}},
  visits: {tab: "/", enter: () => home.drawDays()},
  visit: {tab: "/", enter: id => home.openVisit(id), leave: home.closeVisit},
  label: {tab: "/label", enter: (_, query) => label.enter(query), leave: label.leave},
  training: {tab: "/training", enter: training.enter, leave: training.leave},
  settings: {tab: "/settings", enter: settings.enter, leave: settings.leave},
};
let page = null, version = null, outdated = false, shown = "", met = false;
function read(url) {
  const [, a, b] = url.pathname.split("/");
  if (a === "visits") return b ? ["visit", decodeURIComponent(b)] : ["visits"];
  if (a === "review") return ["label"];
  return [PAGES[a] && a !== "visit" ? a : "home", b];
}
function show(url) {
  const [name, id] = read(url), old = page;
  shown = url.pathname + url.search;
  if (old && old !== name) PAGES[old].leave?.();
  page = name;
  $$("[data-view]").forEach(e => { e.hidden = e.dataset.view !== name; });
  document.body.classList.toggle("gray", name === "settings");
  $$("#nav1 a,#nav2 a").forEach(a => a.getAttribute("href") === PAGES[name].tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (name === "home") showPicture($("#live")); else if (name !== "settings") showPicture(null);
  watchClosely(name === "home");
  PAGES[name].enter(id, url.searchParams);
  thinBar();
  $$(".shout").forEach(e => fit(e));
  look(live.key === "dog" ? live.s.dog_box : null);
  return old !== name;
}
const unsaved = () => label.editing() || settings.editing();
nav.go = (path, {replace = false} = {}) => {
  if (outdated && !unsaved()) { settle(); location.href = path; return; }
  // Remember where this page was scrolled, for the way back.
  history.replaceState({...history.state, y: scrollY}, "");
  history[replace ? "replaceState" : "pushState"]({inside: replace ? history.state?.inside : true}, "", path);
  const moved = show(new URL(location));
  if (!(page === "settings" && !moved && matchMedia("(min-width:900px)").matches)) scrollTo(0, 0);
  if (moved) $("#main").focus({preventScroll: true});
};
history.scrollRestoration = "manual";
const keep = () => toast(page === "label" ? "Save or cancel the boxes first" : "Save or cancel the watch area first");
addEventListener("popstate", () => {
  // Back must not throw unsaved work away: stay, on the same address.
  if (unsaved()) { history.pushState({inside: true}, "", shown); return keep(); }
  show(new URL(location));
  scrollTo(0, history.state?.y || 0);
});
addEventListener("beforeunload", e => { if (unsaved()) e.preventDefault(); });
document.addEventListener("click", e => {
  const close = e.target.closest("[data-close]"), a = e.target.closest("a[href^='/']");
  if (close) return close.closest("dialog").close();
  if (e.target.matches("dialog.sheet")) return e.target.close();
  if (!a || a.hasAttribute("download") || e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
  e.preventDefault();
  if (unsaved()) return keep();
  nav.go(a.getAttribute("href"));
});

// ---- the state: headline, colors, thin bar, tab ----
let headSeen = true, calm, drawnTag = "";
function thinBar() {
  const stay = page !== "home" && !["guard", "loading"].includes(live.key), m = $("#mini");
  m.classList.toggle("stay", stay);
  m.classList.toggle("on", stay || (page === "home" && !headSeen && live.key !== "loading"));
}
new IntersectionObserver(e => { headSeen = e[0].isIntersecting; thinBar(); }).observe($("#state"));
new IntersectionObserver(e => $("[data-view=settings]").classList.toggle("past", !e[0].isIntersecting), {rootMargin: "-60px 0px 0px"}).observe($("#sbig"));

const GROW = svg('<path d="M4 9V4h5M20 15v5h-5M20 9V4h-5M4 15v5h5"/>', 14);
let boxOf = "";
onStatus((s, key, was) => {
  const state = LOOK[key], text = home.headline(s, key), body = document.body;
  if (s && version == null) version = s.boot;
  if (s && s.boot !== version) {
    // It restarted, maybe with a new version of this page.
    outdated = true;
    if (page === "home" && (!s.updating || s.picture_seen) && !$("dialog[open]")) { settle(); return location.reload(); }
  }
  if (key !== "loading") body.classList.remove("boot");
  if (body.dataset.state !== key || $("#state").dataset.text !== text) {
    const first = !body.dataset.state;
    body.dataset.state = key;
    body.dataset.tone = state.tone;
    body.classList.toggle("dead", !!state.stopped);
    if (!first && key !== was) {
      body.classList.add("moved");
      clearTimeout(calm);
      calm = setTimeout(() => body.classList.remove("moved"), 900);
    }
    $("#mark").innerHTML = eyes("watchdoggy", state.eye, 1);
    $("#state").setAttribute("aria-label", text);
    fit($("#state"), text, state.eye);
    put($("#mini a"), `${state.eye === "empty" ? "" : eyelet(state.eye)}${text}`);
    document.title = (key === "guard" || !text ? "" : text + ", ") + "watchdoggy";
    if (key !== was && !first) say(text);
    tabIcon(state.eye);
    thinBar();
  }
  const slow = live.lastSeen && Date.now() - live.lastSeen > 6000;
  const tag = key === "updating" ? "Paused for the update" : state.stopped ? `${hasPicture() ? "Last picture," : "No picture since"} ${time(key === "dead" || !s ? live.lastSeen || Date.now() : Date.now() - s.picture_age_s * 1000)}` : key === "loading" ? "Connecting" : slow ? "Reconnecting" : (live.moved ? "Open to resume" : "Live") + GROW;
  if (tag !== drawnTag) $("#tag").innerHTML = drawnTag = tag;
  const box = key === "dog" ? s.dog_box : null;
  if (JSON.stringify(box) !== boxOf) { boxOf = JSON.stringify(box); look(box); }
  // Everything that changes the device waits until it answers again.
  $("#lside").inert = $(".acts").inert = !!state.gone;
  if (s && !met) { met = true; if (page === "settings") settings.enter(read(new URL(location))[1]); }
});

show(new URL(location));
poll();
const refit = () => { $$(".shout").forEach(e => fit(e)); look(null); };
document.fonts.load('900 40px "Archivo Black Condensed"').then(refit);
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth === width) return; width = innerWidth; refit(); });
