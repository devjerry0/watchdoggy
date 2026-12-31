"""The templated payloads the onboarding door serves: the door HTML page
and the Apple .mobileconfig profile that installs the home CA."""
from __future__ import annotations

import base64
import ssl
import uuid
from pathlib import Path

# Stable namespace so a re-downloaded profile carries the same PayloadUUID and
# the device treats it as the same profile rather than a second copy.
_PROFILE_NS = uuid.uuid5(uuid.NAMESPACE_DNS, "watchdoggy.ca.onboarding")


def _ca_der_b64(ca_path: Path) -> str:
    """The home CA as base64-encoded DER (what the .mobileconfig payload wants)."""
    return base64.b64encode(ssl.PEM_cert_to_DER_cert(ca_path.read_text())).decode()


def mobileconfig(ca_path: Path) -> str:
    der_b64 = _ca_der_b64(ca_path)
    cert_uuid = uuid.uuid5(_PROFILE_NS, "cert:" + der_b64)
    profile_uuid = uuid.uuid5(_PROFILE_NS, "profile:" + der_b64)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>PayloadContent</key>\n"
        "  <array>\n"
        "    <dict>\n"
        "      <key>PayloadCertificateFileName</key>\n"
        "      <string>watchdoggy-ca.pem</string>\n"
        "      <key>PayloadContent</key>\n"
        f"      <data>{der_b64}</data>\n"
        "      <key>PayloadDescription</key>\n"
        "      <string>Adds the watchdoggy home CA so this device trusts the dashboard.</string>\n"
        "      <key>PayloadDisplayName</key>\n"
        "      <string>watchdoggy home CA</string>\n"
        "      <key>PayloadIdentifier</key>\n"
        f"      <string>com.watchdoggy.ca.{cert_uuid}</string>\n"
        "      <key>PayloadType</key>\n"
        "      <string>com.apple.security.root</string>\n"
        "      <key>PayloadUUID</key>\n"
        f"      <string>{cert_uuid}</string>\n"
        "      <key>PayloadVersion</key>\n"
        "      <integer>1</integer>\n"
        "    </dict>\n"
        "  </array>\n"
        "  <key>PayloadDisplayName</key>\n"
        "  <string>watchdoggy home CA</string>\n"
        "  <key>PayloadIdentifier</key>\n"
        f"  <string>com.watchdoggy.ca.profile.{profile_uuid}</string>\n"
        "  <key>PayloadType</key>\n"
        "  <string>Configuration</string>\n"
        "  <key>PayloadUUID</key>\n"
        f"  <string>{profile_uuid}</string>\n"
        "  <key>PayloadVersion</key>\n"
        "  <integer>1</integer>\n"
        "</dict>\n"
        "</plist>\n"
    )


def door_page(ssl_port: int) -> str:
    return _PAGE.replace("__SSL_PORT__", str(ssl_port))


# Server-templated with the https port. Same look as the dashboard, in one file:
# this page has to work before the device trusts anything else served here.
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>watchdoggy, secure this device</title>
<link rel="icon" href="data:,">
<style>
  @font-face{font-family:"Archivo Black Condensed";src:url(/font.woff2) format("woff2");font-weight:900;font-display:block}
  :root{color-scheme:light dark;--bg:#fff;--ink:#000;--quiet:#636363;--fill:#eee;--line:#dedede;
        --show:"Archivo Black Condensed",Impact,"Arial Narrow",sans-serif}
  @media (prefers-color-scheme:dark){:root{--bg:#000;--ink:#fff;--quiet:#a3a3a3;--fill:#2a2a2a;--line:#333}}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.41 -apple-system,system-ui,"Segoe UI",Roboto,sans-serif}
  main{max-width:560px;margin:0 auto;padding:20px 16px calc(40px + env(safe-area-inset-bottom))}
  h1,h2,p,ol{margin:0;padding:0}
  .mark,h1{font-family:var(--show);font-weight:900;text-transform:uppercase;letter-spacing:-.01em}
  .mark{font-size:26px;line-height:1}
  h1{font-size:min(23vw,132px);line-height:.8;margin:48px 0 24px -.02em}
  h2{font-size:28px;line-height:1.2;letter-spacing:-.015em;margin:40px 0 0}
  .quiet{color:var(--quiet);font-size:15px}
  ol{list-style:none;counter-reset:n;margin:12px 0 20px}
  li{counter-increment:n;display:flex;gap:14px;padding:12px 0;border-top:1px solid var(--line)}
  li::before{content:counter(n);font-weight:700;min-width:12px}
  .pill{display:flex;align-items:center;justify-content:center;width:100%;min-height:52px;border:0;border-radius:26px;padding:0 24px;
        font:inherit;font-weight:600;text-decoration:none;cursor:pointer;background:var(--fill);color:var(--ink)}
  .pill.go{background:var(--ink);color:var(--bg)}
  :focus-visible{outline:3px solid var(--ink);outline-offset:3px}
  [hidden]{display:none!important}
  #said{min-height:44px;padding:12px 0 20px}
  #direct{overflow-wrap:anywhere;color:inherit}
</style>
</head>
<body>
<main>
  <p class="mark">watchdoggy</p>
  <p id="checking" style="padding-top:48px">Checking the connection to your dashboard.</p>

  <section id="setup" hidden>
    <h1>Secure this device</h1>
    <p>Do this once on each phone or computer. Then the dashboard opens with a normal padlock. It all stays on your home network.</p>
    <h2 id="platform"></h2>
    <ol id="steps"></ol>
    <a class="pill go" id="download" href="/ca.pem">Download certificate</a>
    <p class="quiet" id="said" role="status">The dashboard opens by itself when the last step is done.</p>
    <button class="pill" id="again" type="button">Check again</button>
    <p class="quiet" style="margin-top:28px">Your dashboard is at <a id="direct"></a></p>
  </section>
</main>

<script>
  var SSL_PORT = __SSL_PORT__;
  var httpsBase = "https://" + location.hostname + ":" + SSL_PORT + "/";
  var $ = function(id){ return document.getElementById(id); };
  $("direct").textContent = $("direct").href = httpsBase;

  // An iPad calls itself a Mac; only the iPad has a touch screen.
  var ua = navigator.userAgent, mac = /Macintosh/.test(ua) && !(navigator.maxTouchPoints > 1);
  var key = mac ? "mac" : /iPhone|iPad|Macintosh/.test(ua) ? "ios" : /Android/.test(ua) ? "android" : "other";
  $("download").href = key === "mac" || key === "ios" ? "/ca.mobileconfig" : "/ca.pem";
  var STEPS = {
    ios: ["On this iPhone or iPad", "Download the certificate and tap Allow.",
          "Open Settings, tap Profile Downloaded at the top, and tap Install.",
          "In Settings, open General, About, Certificate Trust Settings and turn on watchdoggy."],
    mac: ["On this Mac", "Download the certificate and open the file.",
          "Open System Settings and search for \u201cprofiles\u201d.",
          "Open the watchdoggy profile and click Install."],
    android: ["On this Android device", "Download the certificate.",
              "In Settings, search for \u201cCA certificate\u201d and choose to install one.",
              "Pick the file you downloaded and confirm."],
    other: ["On this computer", "Download the certificate and open the file.",
            "When it asks, trust it for websites. Some systems call this \u201cAlways trust\u201d.",
            "Close the browser completely and open this page again."]
  };
  $("platform").textContent = STEPS[key][0];
  STEPS[key].slice(1).forEach(function(t){
    var li = document.createElement("li"), s = document.createElement("span");
    s.textContent = t; li.appendChild(s); $("steps").appendChild(li);
  });

  function probe(asked){
    // An http page fetching this https URL fails at the TLS layer until the
    // CA is trusted; success means the padlock is clean, so send them in.
    fetch(httpsBase + "ping", {mode: "cors"})
      .then(function(){ location.replace(httpsBase); })
      .catch(function(){
        $("checking").hidden = true;
        $("setup").hidden = false;
        if (asked === true) $("said").textContent = "Not trusted yet. Go through the steps once more.";
      });
  }
  $("again").addEventListener("click", function(){ probe(true); });
  probe();
  setInterval(probe, 5000);
</script>
</body>
</html>
"""
