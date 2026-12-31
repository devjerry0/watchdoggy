// What the device is doing, as one word every page agrees on. No browser
// calls in here, so tests/web/test_state_js.py can run it in Node.

export const SILENT_MS = 10000;     // no answer for this long: not responding
const UPDATE_LIMIT_MS = 600000;     // an update that takes longer has failed
const STALE_PICTURE_S = 15;         // slowest normal check is about 6 s
const STARTING_S = 120;             // loading the model takes under a minute
const MEASURING_S = 75;             // the detector watches a visit for 60 s

/** The newest visit the user hasn't called a false alarm. */
export const newest = events => (events || []).find(e => !e.not_dog);

/** Its outcome is still being watched. Later than this, or after a restart
 *  (boot: when it last started), it never gets one. */
export const measuring = (e, boot, age = e?.age_seconds) =>
  !!e && e.outcome_at == null && age < MEASURING_S && !(e.wall_time < boot);

/** s: the last /api/status answer or null. link.silentMs: how long requests
 *  have been failing. link.speaker: {connected} or null when unknown.
 *  link.updateMs: how long ago an update began to install, or null.
 *  link.lost: how many requests in a row failed. One is only bad WiFi. */
export function stateOf(s, link) {
  // It guards until it restarts, so until then it says what it always says.
  if (link.updateMs != null && link.updateMs < UPDATE_LIMIT_MS && (link.lost > 1 || link.silentMs > SILENT_MS
      || !s?.picture_seen || s.picture_age_s > STALE_PICTURE_S)) return "updating";
  if (link.silentMs > SILENT_MS) return "dead";
  if (!s) return "loading";
  if (!s.picture_seen) return s.picture_age_s > STARTING_S ? "camera" : "starting";
  if (s.picture_age_s > STALE_PICTURE_S) return "camera";
  if (!s.settings.safety_enabled) return "off";
  if (s.snoozed_until_seconds > 0) return "snoozed";
  if (s.armed === false) return "offduty";
  if (!s.settings.alert_labels.length) return "watchonly";
  // "Louder each time" reaches a volume people can hear.
  if (s.settings.max_volume === 0 && !s.settings.escalation_enabled) return "silent";
  if (link.speaker?.connected === false) return "speaker";
  const e = newest(s.events), cooling = s.state === "COOLDOWN";
  if (measuring(e, s.boot) || s.state === "CONFIRMING" || (cooling && s.dog_box)) return "dog";
  // The detector also cools down after a sound the hourly limit blocked, so
  // "just reacted" needs a saved visit from this same moment.
  if (e && ((cooling && e.age_seconds <= s.settings.cooldown_max_seconds + 2)
            || (e.clear_seconds != null && e.age_seconds - e.clear_seconds < 12))) return "reacted";
  if (s.limit_seconds !== 0) return "limit";
  return "guard";
}

// tone: the color in app.css. eye: what the letter O does. stopped: no new
// pictures. gone: it doesn't answer, so nothing on the page can change it.
export const LOOK = {
  loading:   {tone: "",        eye: "shut"},
  dead:      {tone: "dead",    eye: "empty", stopped: true, gone: true},
  updating:  {tone: "off",     eye: "shut",  stopped: true, gone: true},
  camera:    {tone: "dead",    eye: "empty", stopped: true},
  starting:  {tone: "off",     eye: "shut"},
  snoozed:   {tone: "quiet",   eye: "shut"},
  offduty:   {tone: "off",     eye: "half"},
  off:       {tone: "off",     eye: "shut"},
  watchonly: {tone: "off",     eye: "open"},
  silent:    {tone: "off",     eye: "open"},
  speaker:   {tone: "speaker", eye: "open"},
  dog:       {tone: "dog",     eye: "wide"},
  reacted:   {tone: "guard",   eye: "open"},
  limit:     {tone: "quiet",   eye: "half"},
  guard:     {tone: "guard",   eye: "open"},
};
