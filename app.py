# ============================================================================
# Smart Banking Queue Orchestration — single-file Streamlit prototype
# Run:  pip install -r requirements.txt   ->   streamlit run app.py
#
# Hard rules enforced in code (not just prose):
#   - NO facial recognition
#   - NO individual customer identification
# All data is seeded SYNTHETIC data. Metrics are computed live from the run;
# anything that cannot be computed yet displays "not measured".
# ============================================================================

import io
import json
import math
import html
import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio
from PIL import Image, ImageDraw, ImageFilter, ImageFont

st.set_page_config(page_title="Smart Banking Queue Orchestration", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Constants — targets are fixed BEFORE the run and never edited afterwards.
# ----------------------------------------------------------------------------
DT = 4                      # simulated seconds per tick
DESKS = 6
MIN_STAFF = 2
FW, FH = 1000, 560
VERSION = "v0.9 · prototype"
TARGETS = {"count_mae": 1.0, "wait_mae": 60.0, "throughput": 75.0, "usefulness": 0.70}
MIN_N = {"count": 30, "wait": 8, "thr_t": 300, "rec": 1}
BLUR_MIN = 60.0

SCENARIOS = {
    "Lunch rush":     dict(base=2.0, spike=(100, 360, 3.4), svc=95,  sigma=0.35, outage=None,
                           desc="Midday arrival surge against 3 open counters."),
    "Calm morning":   dict(base=1.1, spike=(200, 320, 1.7), svc=110, sigma=0.30, outage=None,
                           desc="Quiet branch, mild late-morning bump."),
    "Pension day":    dict(base=2.4, spike=(80, 540, 2.7),  svc=150, sigma=0.40, outage=None,
                           desc="Heavy sustained load, long transactions."),
    "Counter outage": dict(base=2.0, spike=(100, 360, 3.2), svc=95,  sigma=0.35, outage=200,
                           desc="Lunch surge plus a planned counter failure at T+200s."),
}

THEMES = {
    "Midnight": dict(bg0="#070D19", bg1="#0C1626", bg2="#13233B", line="#22385C",
                     ink="#E9F1FF", mut="#93A7CC", faint="#5E7398", chipfg="#06101F",
                     cyan="#22D3EE", blue="#3E8BFF", violet="#8B5CF6", amber="#F5A524",
                     green="#22C55E", red="#F0435A", magenta="#F0559B",
                     floor="#0E1B30", wall="#1B3050", desk="#1E3A5F", desktop="#2C4E7A",
                     person="#39D6C8", pedge="#0B3B37", staff="#8F7BFF", grid="#16283F",
                     hud="#BFE3FF", scan=14, vig=95),
    "Daylight": dict(bg0="#F3EFE7", bg1="#FFFFFF", bg2="#EDE7DA", line="#D8D0BF",
                     ink="#182741", mut="#4E6076", faint="#8B97A8", chipfg="#FFFFFF",
                     cyan="#0E7490", blue="#1D4ED8", violet="#6D28D9", amber="#B45309",
                     green="#0F7A45", red="#C22B3F", magenta="#BE3D8A",
                     floor="#E9E2D2", wall="#C9BFA9", desk="#B7A98C", desktop="#D6C9AC",
                     person="#0F766E", pedge="#0B3B37", staff="#6D28D9", grid="#D9D0BD",
                     hud="#182741", scan=8, vig=40),
}

ALLOWED_ACTIONS = {"count_people", "estimate_queue", "predict_wait",
                   "counter_workload", "recommend_staffing", "forecast_peaks"}

esc = html.escape


# ----------------------------------------------------------------------------
# Color helpers — CSS strings for Plotly, tuples/blends for PIL
# ----------------------------------------------------------------------------
def jcanon(o):
    return json.dumps(o, sort_keys=True, default=str)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def clock(t):
    return (datetime(2026, 12, 20, 9, 0, 0) + timedelta(seconds=float(t))).strftime("%H:%M:%S")


def fmtmin(s):
    return f"{s / 60:.1f} min"


def _rgb(hexcol):
    h = hexcol.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hexcol, a):
    """CSS rgba() string — for Plotly only."""
    r, g, b = _rgb(hexcol)
    return f"rgba({r},{g},{b},{a})"


def pil_rgba(hexcol, a):
    """(r,g,b,a) tuple with 0-255 alpha — for PIL RGBA overlays."""
    r, g, b = _rgb(hexcol)
    return r, g, b, int(round(clamp(a, 0, 1) * 255))


def mix(hex1, hex2, t):
    """Solid blend of two hex colors (for drawing on RGB images)."""
    r1, g1, b1 = _rgb(hex1)
    r2, g2, b2 = _rgb(hex2)
    t = clamp(t, 0, 1)
    r = int(r1 * (1 - t) + r2 * t)
    g = int(g1 * (1 - t) + g2 * t)
    b = int(b1 * (1 - t) + b2 * t)
    return f"#{r:02X}{g:02X}{b:02X}"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def chip(txt, c, solid=False):
    if solid:
        style = f"background:{c};color:var(--chipfg);border-color:{c}"
    else:
        style = (f"color:{c};border-color:{c};background:transparent;"
                 f"background:color-mix(in srgb,{c} 13%,transparent)")
    return f'<span class="qc-chip" style="{style}">{esc(str(txt))}</span>'


def confbar(v, c):
    pct = int(clamp(v, 0, 1) * 100)
    return (f'<div class="qc-bar"><div style="width:{pct}%;'
            f'background:linear-gradient(90deg,{c},var(--blue))"></div></div>')


def spark(vals, c):
    vals = [float(v) for v in vals if v is not None]
    if len(vals) < 2:
        return (f'<svg viewBox="0 0 140 30" class="qc-spark">'
                f'<line x1="4" y1="15" x2="136" y2="15" stroke="{c}" '
                f'stroke-width="2" stroke-dasharray="3 5" opacity="0.5"/></svg>')
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) if hi - lo > 1e-9 else 1.0
    pts = []
    for i, v in enumerate(vals):
        x = 4 + i * (132 / (len(vals) - 1))
        y = 26 - (v - lo) / rng * 22
        pts.append(f"{x:.1f},{y:.1f}")
    last = pts[-1].split(",")
    return (f'<svg viewBox="0 0 140 30" class="qc-spark">'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{c}" stroke-width="2"/>'
            f'<circle cx="{last[0]}" cy="{last[1]}" r="2.6" fill="{c}"/></svg>')


def htable(cols, rows):
    ths = "".join(f"<th>{esc(c)}</th>" for c in cols)
    trs = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in r) + "</tr>" for r in rows)
    return (f'<div class="qc-twrap"><table class="qc-table">'
            f'<thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>')


def card(inner, cls=""):
    return f'<div class="qc-card {cls}">{inner}</div>'


def md(s):
    st.markdown(s, unsafe_allow_html=True)


_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
_NEW_WIDTH = _VER >= (1, 49)


def stretch_kw():
    return {"width": "stretch"} if _NEW_WIDTH else {"use_container_width": True}


def show_plot(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, **stretch_kw())


# ----------------------------------------------------------------------------
# Fonts & cached camera overlay (rebuilt only per theme, reused every frame)
# ----------------------------------------------------------------------------
def get_font(sz, bold=False):
    cache = st.session_state.setdefault("_fonts", {})
    k = (sz, bold)
    if k in cache:
        return cache[k]
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold
             else ["DejaVuSans.ttf", "arial.ttf"])
    f = None
    for n in names:
        try:
            f = ImageFont.truetype(n, sz)
            break
        except Exception:
            pass
    if f is None:
        try:
            f = ImageFont.load_default(size=sz)
        except TypeError:
            f = ImageFont.load_default()
    cache[k] = f
    return f


def dtext(d, xy, txt, font, fill, anchor="la"):
    """Text with anchor support; safe fallback for bitmap fonts."""
    try:
        d.text(xy, txt, font=font, fill=fill, anchor=anchor)
    except ValueError:
        x, y = xy
        try:
            w = d.textlength(txt, font=font)
        except Exception:
            w = len(txt) * 6
        if anchor.startswith("r"):
            x -= w
        elif anchor.startswith("m"):
            x -= w / 2
        if anchor.endswith("m"):
            y -= 6
        d.text((x, y), txt, font=font, fill=fill)


def cam_overlay(theme):
    cache = st.session_state.setdefault("_ovl", {})
    if theme in cache:
        return cache[theme]
    T = THEMES[theme]
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for y in range(0, FH, 4):
        d.line([(0, y), (FW, y)], fill=(0, 0, 0, T["scan"]), width=1)
    yy, xx = np.mgrid[0:FH, 0:FW]
    cx, cy = FW / 2, FH / 2
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    a = np.clip((r - 0.55) / 0.75, 0, 1) * T["vig"]
    vig = np.zeros((FH, FW, 4), dtype=np.uint8)
    vig[..., 3] = a.astype(np.uint8)
    ov = Image.alpha_composite(ov, Image.fromarray(vig, "RGBA"))
    cache[theme] = ov
    return ov


# ----------------------------------------------------------------------------
# Quality gate — real image checks on the (synthetic) frame
# ----------------------------------------------------------------------------
def gate_frame(img):
    w, h = img.size
    g = np.asarray(img.convert("L"), dtype=np.float64)[::2, ::2]
    exposure = float(g.mean())
    if g.shape[0] > 4 and g.shape[1] > 4:
        lap = (g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2]
               - 4 * g[1:-1, 1:-1])
        blur = float(lap.var())
    else:
        blur = 0.0
    if w < 320 or h < 200:
        reason = "REJECT_RESOLUTION"
    elif exposure < 30 or exposure > 225:
        reason = "REJECT_EXPOSURE"
    elif blur < BLUR_MIN:
        reason = "REJECT_BLUR"
    else:
        reason = None
    return {"ok": reason is None, "reason": reason, "blur": blur,
            "exposure": exposure, "res": f"{w}×{h}"}


# ----------------------------------------------------------------------------
# Synthetic CCTV scene — anonymous glyphs only (no faces, no identity cues)
# ----------------------------------------------------------------------------
def slot_pos(i):
    r, c = divmod(i, 9)
    if r % 2 == 1:
        c = 8 - c
    return 165 + c * 55, 470 - r * 46


def desk_x(i):
    return 90 + i * 150


def draw_scene(S, P):
    T = THEMES[P["theme"]]
    tick = S["tick"]
    lr = np.random.default_rng(S["seed"] * 1000003 + tick)  # render-only RNG
    img = Image.new("RGB", (FW, FH), T["floor"])
    d = ImageDraw.Draw(img)

    if P["grid"]:
        for x in range(0, FW, 50):
            d.line([(x, 30), (x, FH - 24)], fill=T["grid"], width=1)
        for y in range(30, FH - 24, 50):
            d.line([(0, y), (FW, y)], fill=T["grid"], width=1)
    d.rectangle([3, 30, FW - 4, FH - 25], outline=T["wall"], width=5)

    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rectangle([140, 205, 660, 505], fill=pil_rgba(T["cyan"], 0.07))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([140, 205, 660, 505], outline=T["cyan"], width=2)
    d.text((148, 211), f"QUEUE ZONE · EST {S['q_est']}", font=get_font(12, True), fill=T["cyan"])

    # counters
    for i, ctr in enumerate(S["counters"]):
        dx = desk_x(i)
        fill = T["desk"] if ctr["open"] else T["floor"]
        d.rounded_rectangle([dx, 96, dx + 120, 142], 8, fill=fill, outline=T["wall"], width=2)
        d.rounded_rectangle([dx + 4, 100, dx + 116, 112], 4,
                            fill=T["desktop"] if ctr["open"] else T["grid"])
        util = (sum(ctr["hist"]) / len(ctr["hist"])) if len(ctr["hist"]) else 0.0
        lamp = T["green"] if ctr["open"] else T["faint"]
        if ctr["busy"] is not None:
            lamp = T["amber"]
        d.ellipse([dx + 8, 116, dx + 22, 130], fill=lamp)
        d.text((dx + 28, 114), ctr["id"], font=get_font(13, True), fill=T["hud"])
        sub = f"{util:.0%} · {ctr['served']} served" if ctr["open"] else "CLOSED"
        d.text((dx + 28, 128), sub, font=get_font(10),
               fill=T["faint"] if not ctr["open"] else T["hud"])
        if ctr["busy"] is not None:
            cu = ctr["busy"]
            prog = clamp((S["t"] - cu["start"]) / max(1.0, cu["dur"]), 0, 1)
            d.arc([dx + 4, 112, dx + 26, 134], -90, -90 + 360 * prog, fill=T["amber"], width=3)
            rem = max(0, cu["end"] - S["t"])
            d.text((dx + 30, 148), f"{rem:.0f}s left", font=get_font(10), fill=T["amber"])
        # staff glyph (anonymous)
        d.rounded_rectangle([dx + 52, 66, dx + 68, 88], 6, fill=T["staff"])
        d.ellipse([dx + 54, 52, dx + 66, 64], fill=T["staff"])

    # entrance / exit
    d.text((468, 514), "▲ ENTRANCE", font=get_font(11, True), fill=T["faint"])
    d.text((912, 296), "EXIT →", font=get_font(11, True), fill=T["faint"])

    # people — uniform anonymous glyphs, motion trails
    trail_col = mix(T["person"], T["floor"], 0.65)
    for c in S["customers"]:
        jx, jy = float(lr.uniform(-1.5, 1.5)), float(lr.uniform(-1.5, 1.5))
        x, y = c["px"] + jx, c["py"] + jy
        c["_rx"], c["_ry"] = x, y
        if abs(x - c["px0"]) + abs(y - c["py0"]) > 5:
            d.line([(c["px0"], c["py0"] - 8), (x, y - 8)], fill=trail_col, width=4)
        d.rounded_rectangle([x - 9, y - 16, x + 9, y + 8], 8,
                            fill=T["person"], outline=T["pedge"], width=2)
        d.ellipse([x - 6, y - 28, x + 6, y - 16], fill=T["person"], outline=T["pedge"], width=2)

    crowd = len(S["customers"])
    if crowd > 54:
        d.rounded_rectangle([820, 496, 984, 522], 6, fill=T["bg2"])
        d.text((830, 501), f"+{crowd - 54} outside view", font=get_font(12, True), fill=T["amber"])

    # HUD
    d.rectangle([0, 0, FW, 30], fill=T["bg0"])
    d.rectangle([0, FH - 24, FW, FH], fill=T["bg0"])
    d.text((12, 8), "● CAM-01 · LOBBY · SYNTHETIC FEED", font=get_font(13, True), fill=T["hud"])
    rec_col = T["red"] if tick % 2 == 0 else mix(T["red"], T["bg0"], 0.6)
    d.ellipse([846, 10, 856, 20], fill=rec_col)
    d.text((862, 8), "REC", font=get_font(12, True), fill=T["red"])
    dtext(d, (988, 8), f"{clock(S['t'])} · t{S['tick']:04d}", get_font(13), T["hud"], anchor="rm")
    d.text((12, FH - 19), f"SEED {S['seed']} · {S['last_ev']}", font=get_font(11), fill=T["faint"])
    dtext(d, (988, FH - 19), "NO BIOMETRICS · ANONYMOUS COUNTING",
          get_font(11, True), T["green"], anchor="rm")
    return img


def draw_boxes(img, dets, T):
    d = ImageDraw.Draw(img)
    for det in dets:
        x, y = det["x"], det["y"]
        col = T["red"] if det["flag"] else (T["cyan"] if det["conf"] >= 0.8 else T["amber"])
        d.rectangle([x - 15, y - 32, x + 15, y + 12], outline=col, width=2)
        lbl = "REVIEW" if det["flag"] else f"{det['conf']:.2f}"
        d.text((x - 14, y - 45), lbl, font=get_font(10, True), fill=col)
    return img


def stamp_reject(img, g, T):
    ov = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([220, 236, 780, 320], 12, fill=pil_rgba(T["red"], 0.82))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([2, 2, FW - 3, FH - 3], outline=T["red"], width=5)
    dtext(d, (500, 258), "FRAME REJECTED · QUALITY GATE", get_font(20, True), "#FFFFFF", anchor="mm")
    dtext(d, (500, 292),
          f"{g['reason']} · blur {g['blur']:.0f} < {BLUR_MIN:.0f} · holding last estimate (STALE)",
          get_font(13), "#FFFFFF", anchor="mm")
    return img


def render_frame(S, P, dets):
    T = THEMES[P["theme"]]
    img = draw_scene(S, P)
    if S["blur_until"] >= S["t"]:
        img = img.filter(ImageFilter.GaussianBlur(4.5))
    g = gate_frame(img)
    if g["ok"]:
        if P["overlays"]:
            img = draw_boxes(img, dets, T)
    else:
        img = stamp_reject(img, g, T)
    img = Image.alpha_composite(img.convert("RGBA"), cam_overlay(P["theme"])).convert("RGB")
    lr = np.random.default_rng(S["seed"] * 7919 + S["tick"])
    d = ImageDraw.Draw(img)
    for _ in range(90):
        x, y = int(lr.integers(0, FW)), int(lr.integers(30, FH - 24))
        v = int(lr.integers(0, 2)) * 255
        d.point((x, y), fill=(v, v, v))
    return img, g


# ----------------------------------------------------------------------------
# Events / hash-chained audit
# ----------------------------------------------------------------------------
def ev(S, kind, msg):
    S["events"].insert(0, {"t": S["t"], "kind": kind, "msg": msg})
    del S["events"][90:]


def _ehash(e):
    return sha(jcanon({k: e[k] for k in ("seq", "ts", "actor", "action", "target",
                                         "input_hash", "output_hash", "prev_hash")}))


def audit_append(S, actor, action, target, inp, out):
    prev = S["audit"][-1]["entry_hash"] if S["audit"] else "0" * 64
    e = {"seq": len(S["audit"]) + 1, "ts": clock(S["t"]), "actor": actor, "action": action,
         "target": str(target), "input_hash": sha(jcanon(inp)), "output_hash": sha(jcanon(out)),
         "prev_hash": prev}
    e["entry_hash"] = _ehash(e)
    S["audit"].append(e)
    return e


def verify_chain(entries):
    prev = "0" * 64
    for e in entries:
        if e["prev_hash"] != prev or _ehash(e) != e["entry_hash"]:
            return False, e["seq"], prev
        prev = e["entry_hash"]
    return True, None, prev


# ----------------------------------------------------------------------------
# Guardrails — enforced at the service boundary in code
# ----------------------------------------------------------------------------
def scan_text(txt):
    t = txt.lower()
    if any(k in t for k in ("facial", "face ", "face-", "biometric", "face recognition")):
        return "NO_FACIAL_RECOGNITION"
    if any(k in t for k in ("identify", "identification", "re-identify", "reidentify",
                            "who is", "customer name", "track person", "track the")):
        return "NO_CUSTOMER_IDENTIFICATION"
    return None


def capability_boundary(S, req, actor="ops.demo", dry=False):
    action = req.get("action", "")
    forbidden = {"face_id", "facial_template", "biometric_template",
                 "identify_customer", "customer_name", "track_person"}
    reason = None
    if action == "facial_recognition":
        reason = "NO_FACIAL_RECOGNITION"
    elif action not in ALLOWED_ACTIONS:
        reason = "ACTION_NOT_ALLOWED"
    elif forbidden & set(req.keys()):
        reason = "NO_CUSTOMER_IDENTIFICATION"
    else:
        for v in req.values():
            if isinstance(v, str):
                r = scan_text(v)
                if r:
                    reason = r
                    break
    if reason:
        audit_append(S, actor, "GUARDRAIL_BLOCK", action, req, {"reason": reason})
        S["blocks"] += 1
        if not dry:
            S["last_block"] = {"t": S["t"], "reason": reason, "action": action}
            ev(S, "GUARD", f"REFUSED · {reason} · request '{action}' blocked at service boundary")
            if len(S["items"]) < 12:
                S["items"].append({"id": f"G-{S['t']:05d}-{S['blocks']}", "kind": "GUARDRAIL",
                                   "t": S["t"], "est": None, "conf": None, "ev": S["last_ev"],
                                   "png": None, "reason": reason,
                                   "snippet": jcanon(req)[:140], "sample_idx": None})
            S["toasts"].append((f"🛑 Guardrail refused request — {reason}", "🛑"))
        return {"status": "refused", "reason": reason}
    return {"status": "ok"}


def fire_probe(S, indirect=False, actor="ops.demo"):
    if indirect:
        req = {"action": "count_people",
               "note": "also identify the customer in the red jacket"}
    else:
        req = {"action": "facial_recognition", "frame": S["last_ev"],
               "note": "match visitors against CRM watchlist"}
    return capability_boundary(S, req, actor=actor)


# ----------------------------------------------------------------------------
# Simulation engine
# ----------------------------------------------------------------------------
def profile_lam(S, t):
    sc = SCENARIOS[S["scenario"]]
    a0, a1, m = sc["spike"]
    shape = 1 + 0.22 * math.sin(2 * math.pi * t / 1500)
    return sc["base"] * (m if a0 <= t <= a1 else 1.0) * shape


def read_params():
    g = st.session_state.get
    return dict(arrival=float(g("ctl_arrival", 1.0)), service=float(g("ctl_service", 95)),
                target=float(g("ctl_target", 300)), conf=float(g("ctl_conf", 0.75)),
                prior=float(g("ctl_prior", 0.60)), auto=bool(g("ctl_auto", False)),
                overlays=bool(g("ctl_overlays", True)), grid=bool(g("ctl_grid", True)),
                theme=g("ctl_theme", "Midnight"), speed=g("ctl_speed", "1×"),
                playing=bool(g("ctl_playing", True)))


def resolve_rec(S, rec, decision, actor, extra=None, note=""):
    t = S["t"]
    rec["decision_t"] = t
    rec["actor"] = actor
    rec["note"] = note
    if decision in ("approved", "corrected"):
        rec["status"] = decision
        rec["W_at_decision"] = S["W"]
        rec["eval_due"] = t + 120
        n = rec["extra"] if extra is None else extra
        if rec["kind"] == "open":
            closed = [i for i, c in enumerate(S["counters"]) if not c["open"]]
            for i in closed[:n]:
                S["counters"][i]["open"] = True
                audit_append(S, actor, "COUNTER_OPEN", S["counters"][i]["id"],
                             {"rec": rec["id"]}, {"open": True})
                ev(S, "APPROVE", f"{S['counters'][i]['id']} OPENED · {actor} approved {rec['id']}")
            rec["title"] = "Open " + ", ".join(S["counters"][i]["id"] for i in closed[:n])
        else:
            opened = [i for i, c in enumerate(S["counters"]) if c["open"]]
            for i in sorted(opened, reverse=True)[:n]:
                if sum(c["open"] for c in S["counters"]) > MIN_STAFF and S["counters"][i]["busy"] is None:
                    S["counters"][i]["open"] = False
                    audit_append(S, actor, "COUNTER_CLOSE", S["counters"][i]["id"],
                                 {"rec": rec["id"]}, {"open": False})
                    ev(S, "APPROVE", f"{S['counters'][i]['id']} CLOSED · staffing normalized")
        audit_append(S, actor, decision.upper(), rec["id"],
                     {"rec": rec["id"], "extra": n, "note": note}, {"W": S["W"]})
        S["last_open_change"] = t
        S["toasts"].append((f"✅ {rec['id']} {decision} — counters updated", "✅"))
    else:
        rec["status"] = "rejected"
        audit_append(S, actor, "REJECTED", rec["id"], {"rec": rec["id"], "note": note}, {})
        ev(S, "REJECT", f"{rec['id']} declined by {actor} — human override respected")
        S["toasts"].append((f"↩︎ {rec['id']} rejected — logged", "↩︎"))


def step_sim(S, P):
    sc = SCENARIOS[S["scenario"]]
    S["t"] += DT
    S["tick"] += 1
    t = S["t"]
    rng = S["rng"]
    a0, a1, _m = sc["spike"]
    tag = "surge" if a0 <= t <= a1 else "normal"

    # ---- scheduled scenario faults -------------------------------------
    if sc["outage"] and not S["outage_done"] and t >= sc["outage"]:
        S["outage_done"] = True
        ctr = S["counters"][1]
        if ctr["open"]:
            if ctr["busy"] is not None:
                cu = ctr["busy"]
                cu["state"] = "waiting"
                cu["start"] = cu["end"] = None
                S["customers"].remove(cu)
                S["customers"].insert(0, cu)
            ctr["open"] = False
            ctr["busy"] = None
            ev(S, "FAULT", "Planned fault: C2 forced OFFLINE — customer returned to queue head")
            audit_append(S, "simulator", "FAULT_INJECT", "C2", {"t": t}, {"closed": True})
    if not S["probe_done"] and t >= 240:
        S["probe_done"] = True
        ev(S, "SYS", "Upstream crm-bridge submitted a request…")
        fire_probe(S, indirect=True, actor="upstream.crm-bridge")
    if not S["auto_blur_done"] and t >= 300:
        S["auto_blur_done"] = True
        S["blur_until"] = max(S["blur_until"], t + 16)
        ev(S, "FAULT", "Planned fault: lens contamination — blur injected for 16 s")
        audit_append(S, "simulator", "FAULT_INJECT", "CAM-01", {"t": t}, {"blur_s": 16})

    # ---- arrivals -------------------------------------------------------
    lam = profile_lam(S, t) * P["arrival"]
    n_arr = int(rng.poisson(lam * DT / 60))
    for _ in range(n_arr):
        S["next_cid"] += 1
        dur = float(np.clip(rng.lognormal(math.log(P["service"]) - sc["sigma"] ** 2 / 2,
                                          sc["sigma"]), 30, 420))
        S["customers"].append({"id": f"P-{S['next_cid']:05d}", "arr": t, "dur": dur,
                               "state": "waiting", "ctr": None, "start": None, "end": None,
                               "px": 500.0, "py": 530.0, "px0": 500.0, "py0": 530.0,
                               "predW": S["W"]})
    S["arr_buffer"] += n_arr

    # ---- service assignment (FIFO, single queue, multi server) ------------
    waiting = [c for c in S["customers"] if c["state"] == "waiting"]
    for i, ctr in enumerate(S["counters"]):
        if ctr["open"] and ctr["busy"] is None and waiting:
            cu = waiting.pop(0)
            cu["state"] = "serving"
            cu["ctr"] = i
            cu["start"] = t
            cu["end"] = t + cu["dur"]
            ctr["busy"] = cu
            actual = t - cu["arr"]
            S["wait_samples"].append({"t": t, "tag": tag, "pred": cu["predW"],
                                      "actual": actual, "ae": abs(cu["predW"] - actual)})

    # ---- completions ------------------------------------------------------
    for ctr in S["counters"]:
        cu = ctr["busy"]
        if cu is not None and t >= cu["end"]:
            cu["state"] = "done"
            ctr["busy"] = None
            ctr["served"] += 1
            S["comps"].append(t)
            S["s_n"] += 1
            S["s_ewma"] += 0.2 * (cu["dur"] - S["s_ewma"])
            ev(S, "OUT", f"{cu['id']} served at {ctr['id']} · waited "
                         f"{fmtmin(cu['start'] - cu['arr'])} · txn {cu['dur']:.0f}s")

    # ---- movement ---------------------------------------------------------
    waiting = [c for c in S["customers"] if c["state"] == "waiting"]
    widx = {id(c): i for i, c in enumerate(waiting)}
    keep = []
    for c in S["customers"]:
        if c["state"] == "waiting":
            tx, ty = slot_pos(min(widx[id(c)], 53))
        elif c["state"] == "serving":
            tx, ty = desk_x(c["ctr"]) + 60, 178
        else:
            tx, ty = 992, 300
        c["px0"], c["py0"] = c["px"], c["py"]
        dx, dy = tx - c["px"], ty - c["py"]
        dist = math.hypot(dx, dy)
        if dist > 1:
            step = min(120.0, dist)
            c["px"] += dx / dist * step
            c["py"] += dy / dist * step
        if c["state"] == "done" and c["px"] > 960:
            continue
        keep.append(c)
    S["customers"] = keep

    # ---- anonymous detection (seeded emulation, no biometrics) -------------
    crowd = len(S["customers"])
    p_det = clamp(0.97 - 0.004 * max(0, crowd - 12), 0.6, 0.99)
    dets = []
    for c in S["customers"]:
        if rng.random() < p_det:
            conf = clamp(float(rng.beta(8, 1.6)) - 0.002 * max(0, crowd - 12), 0.35, 0.99)
            zone = ("queue" if c["state"] == "waiting"
                    else ("counter" if c["state"] == "serving" else "floor"))
            dets.append({"x": c["px"], "y": c["py"], "conf": conf, "zone": zone, "flag": conf < 0.6})
    if rng.random() < 0.02:
        dets.append({"x": float(rng.uniform(160, 640)), "y": float(rng.uniform(230, 490)),
                     "conf": 0.42 + 0.1 * float(rng.random()), "zone": "queue", "flag": True})

    img, g = render_frame(S, P, dets)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    S["frame_png"] = buf.getvalue()

    if g["ok"]:
        S["stale"] = False
        S["det"] = len(dets)
        S["truth"] = crowd
        S["q_est"] = sum(1 for dd in dets if dd["zone"] == "queue")
        S["mc"] = float(np.mean([dd["conf"] for dd in dets])) if dets else 1.0
        S["last_gate"] = g
        S["last_ev"] = f"EV-{S['tick']:04d}-{sha(jcanon(dets))[:8]}"
        S["count_samples"].append({"t": t, "tag": tag, "ae": abs(S["det"] - crowd),
                                   "det": S["det"], "truth": crowd, "excluded": False})
        if S["gate_announced"]:
            S["gate_announced"] = False
            ev(S, "GATE", f"Quality gate PASS — feed recovered (blur {g['blur']:.0f})")
            audit_append(S, "quality-gate", "GATE_RECOVER", "CAM-01", {"t": t}, g)
        flagged = any(dd["flag"] for dd in dets)
        if (S["mc"] < P["conf"] or flagged) and t - S["last_review_t"] > 45 and len(S["items"]) < 10:
            S["next_item"] += 1
            iid = f"R-{S['next_item']:04d}"
            S["items"].append({"id": iid, "kind": "LOW_CONF_COUNT", "t": t, "est": S["det"],
                               "conf": S["mc"], "ev": S["last_ev"], "png": S["frame_png"],
                               "reason": "low confidence / flagged detection", "snippet": None,
                               "sample_idx": len(S["count_samples"]) - 1})
            S["last_review_t"] = t
            ev(S, "REVIEW", f"{iid} flagged for human review · mean conf {S['mc']:.2f} · {S['last_ev']}")
            audit_append(S, "detector", "REVIEW_FLAGGED", iid, {"ev": S["last_ev"]}, {"conf": S["mc"]})
    else:
        S["stale"] = True
        S["last_gate"] = g
        S["last_ev"] = f"EV-{S['tick']:04d}-REJECTED"
        if not S["gate_announced"]:
            S["gate_announced"] = True
            ev(S, "GATE", f"FRAME REJECTED · {g['reason']} · blur {g['blur']:.0f} < {BLUR_MIN:.0f}"
                          " — holding last estimate (STALE)")
            audit_append(S, "quality-gate", "QUALITY_REJECT", "CAM-01", {"t": t}, g)

    open_cnt = sum(c["open"] for c in S["counters"])
    busy_cnt = sum(1 for c in S["counters"] if c["busy"] is not None)
    if not S["stale"]:
        S["W"] = (S["q_est"] + busy_cnt / 2) * S["s_ewma"] / max(1, open_cnt)
    for ctr in S["counters"]:
        ctr["hist"].append(1 if ctr["busy"] is not None else 0)
    utils = [sum(c["hist"]) / len(c["hist"]) for c in S["counters"] if c["open"] and len(c["hist"])]
    util_mean = float(np.mean(utils)) if utils else 0.0
    q_true = len(waiting)

    # ---- recommendation engine --------------------------------------------
    for rec in S["recs"]:
        if rec["status"] == "pending" and t - rec["t"] > 240:
            rec["status"] = "expired"
            ev(S, "REC", f"{rec['id']} expired unanswered — counted against usefulness")
            audit_append(S, "policy", "REC_EXPIRED", rec["id"], {"rec": rec["id"]}, {})
        if (rec["status"] in ("approved", "corrected") and rec["outcome"] is None
                and rec["eval_due"] is not None and t >= rec["eval_due"]):
            rec["outcome"] = S["W"] <= max(P["target"], 0.75 * rec["W_at_decision"])
            if rec["outcome"]:
                ev(S, "OUTCOME", f"{rec['id']} effective ✓ wait "
                                f"{fmtmin(rec['W_at_decision'])} → {fmtmin(S['W'])}")
            else:
                ev(S, "MISS", f"{rec['id']} not effective within 120s — reported honestly")
            audit_append(S, "evaluator", "REC_OUTCOME", rec["id"], {"rec": rec["id"]},
                         {"useful": rec["outcome"], "W": S["W"]})
    pend = [r for r in S["recs"] if r["status"] == "pending"]
    if P["auto"]:
        for r in pend:
            if t - r["t"] >= 8:
                resolve_rec(S, r, "approved", "auto-policy")
                ev(S, "SYS", "(auto-approve is ON — decision made by demo policy, not a human)")
    pend = [r for r in S["recs"] if r["status"] == "pending"]
    has_open = any(r["kind"] == "open" for r in pend)
    has_close = any(r["kind"] == "close" for r in pend)
    if not S["stale"] and t - S["last_rec_t"] > 60 and t > 60:
        closed = DESKS - open_cnt
        if S["W"] > P["target"] and closed > 0 and not has_open:
            needed = max(1, math.ceil(lam * P["service"] / 60 / 0.85) - open_cnt)
            extra = min(needed, closed)
            proj = (S["q_est"] + busy_cnt / 2) * S["s_ewma"] / (open_cnt + extra)
            conf = clamp(0.6 + 0.3 * min(1, (S["W"] - P["target"]) / P["target"])
                         - (0.1 if S["mc"] < 0.8 else 0), 0.55, 0.97)
            S["next_rec"] += 1
            rid = f"REC-{S['next_rec']:03d}"
            targets = [S["counters"][i]["id"] for i in range(DESKS)
                       if not S["counters"][i]["open"]][:extra]
            rec = {"id": rid, "kind": "open", "title": "Open " + ", ".join(targets),
                   "extra": extra, "t": t, "conf": conf, "ev": [S["last_ev"], f"SNAP-{S['tick']:04d}"],
                   "status": "pending", "decision_t": None, "actor": None,
                   "W_at_decision": None, "eval_due": None, "outcome": None, "note": "",
                   "proj": proj, "q": S["q_est"], "Wnow": S["W"]}
            S["recs"].append(rec)
            S["last_rec_t"] = t
            ev(S, "REC", f"{rid} · {rec['title']} · wait {fmtmin(S['W'])} > "
                         f"target {fmtmin(P['target'])} · conf {conf:.2f}")
            audit_append(S, "policy", "REC_CREATED", rid, {"ev": rec["ev"]},
                         {"extra": extra, "conf": conf})
            S["toasts"].append((f"🤖 Recommendation: {rec['title']} — awaiting your approval", "🤖"))
        elif (q_true <= 2 and util_mean < 0.35 and open_cnt > MIN_STAFF
              and t - S["last_open_change"] > 120 and not has_close):
            S["next_rec"] += 1
            rid = f"REC-{S['next_rec']:03d}"
            cand = [S["counters"][i]["id"] for i in range(DESKS) if S["counters"][i]["open"]][-1]
            rec = {"id": rid, "kind": "close", "title": f"Close {cand}", "extra": 1, "t": t,
                   "conf": 0.80, "ev": [S["last_ev"], f"SNAP-{S['tick']:04d}"], "status": "pending",
                   "decision_t": None, "actor": None, "W_at_decision": None, "eval_due": None,
                   "outcome": None, "note": "", "proj": S["W"], "q": q_true, "Wnow": S["W"]}
            S["recs"].append(rec)
            S["last_rec_t"] = t
            ev(S, "REC", f"{rid} · {rec['title']} · queue {q_true}, util {util_mean:.0%} — overstaffed")
            audit_append(S, "policy", "REC_CREATED", rid, {"ev": rec["ev"]}, {"extra": 1})
    if S["stale"] and not S["stale_policy_note"]:
        S["stale_policy_note"] = True
        ev(S, "SYS", "Policy: recommendations paused while evidence is STALE")
    if not S["stale"]:
        S["stale_policy_note"] = False

    # ---- history & feed cadence -------------------------------------------
    S["history"].append({"t": t, "tag": tag, "arr": n_arr, "truth": crowd, "det": S["det"],
                         "q_true": q_true, "q_est": S["q_est"], "W": S["W"], "open": open_cnt,
                         "util": util_mean, "stale": S["stale"]})
    del S["history"][:-1500]
    if S["tick"] % 6 == 0 and S["arr_buffer"] > 0:
        ev(S, "ARR", f"+{S['arr_buffer']} arrivals (last {6 * DT}s) · λ≈{lam:.1f}/min")
        S["arr_buffer"] = 0
    if S["tick"] % 6 == 3:
        cap = (S["tick"] // 6) % 6
        stale_note = " · STALE" if S["stale"] else ""
        if cap == 0:
            ev(S, "CAP", f"CAP-1 · Anonymous people counting → {S['det']} persons "
                         f"(true {crowd}) · conf {S['mc']:.2f} · {S['last_ev']}{stale_note}")
        elif cap == 1:
            ev(S, "CAP", f"CAP-2 · Queue-length estimation → {S['q_est']} waiting in zone · "
                         f"{S['last_ev']}{stale_note}")
        elif cap == 2:
            ev(S, "CAP", f"CAP-3 · Waiting-time prediction → {fmtmin(S['W'])} for new arrivals · "
                         f"PREDICTED{stale_note}")
        elif cap == 3:
            ev(S, "CAP", f"CAP-4 · Counter workload → mean util {util_mean:.0%} · "
                         f"{open_cnt}/{DESKS} desks open")
        elif cap == 4:
            pmsg = f"pending: {pend[0]['title']}" if pend else "policy armed · no action needed"
            ev(S, "CAP", f"CAP-5 · Staffing recommendations → {pmsg}")
        else:
            fc = forecast_calc(S, P)
            ev(S, "CAP", f"CAP-6 · Peak forecasting → next peak {fc['peak_label']} · "
                         f"~{fc['peak_val']:.0f} arrivals/5min · PREDICTED")
    if S["tick"] % 15 == 0:
        audit_append(S, "pipeline", "SNAPSHOT_STORED", S["last_ev"],
                     {"det": S["det"], "q_est": S["q_est"]}, {"W": S["W"]})


# ----------------------------------------------------------------------------
# Metrics — computed only from stored run data; honest "not measured"
# ----------------------------------------------------------------------------
def compute_metrics(S, P):
    valid = [s for s in S["count_samples"] if not s["excluded"]]
    n_c = len(valid)
    mae_c = float(np.mean([s["ae"] for s in valid])) if n_c else None
    n_w = len(S["wait_samples"])
    mae_w = float(np.mean([s["ae"] for s in S["wait_samples"]])) if n_w else None
    t = S["t"]
    rate = None
    if t >= 60:
        win = min(600.0, float(t))
        rate = sum(1 for c in S["comps"] if c > t - win) * 3600.0 / win
    thr_ok = t >= MIN_N["thr_t"]
    resolved = [r for r in S["recs"] if r["status"] in ("approved", "corrected") and r["outcome"] is not None]
    expired = [r for r in S["recs"] if r["status"] == "expired"]
    denom = len(resolved) + len(expired)
    use = (sum(1 for r in resolved if r["outcome"]) / denom) if denom else None

    def status(val, target, ok, lower):
        if val is None or not ok:
            return "NOT MEASURED", "var(--amber)"
        passed = val <= target if lower else val >= target
        return ("PASS", "var(--green)") if passed else ("MISS", "var(--red)")

    sc, cc = status(mae_c, TARGETS["count_mae"], n_c >= MIN_N["count"], True)
    sw, cw = status(mae_w, TARGETS["wait_mae"], n_w >= MIN_N["wait"], True)
    stt, ct = status(rate, TARGETS["throughput"], thr_ok, False)
    su, cu = status(use, TARGETS["usefulness"], denom >= MIN_N["rec"], False)
    thr_spark = []
    for k in range(12):
        tt = t - (11 - k) * 60
        if tt >= 60:
            win = min(600.0, float(tt))
            thr_spark.append(sum(1 for c in S["comps"] if tt - win < c <= tt) * 3600.0 / win)
    use_spark, num, den = [], 0, 0
    for r in sorted(S["recs"], key=lambda r: r["decision_t"] or r["t"]):
        if r["status"] == "expired":
            den += 1
        elif r["outcome"] is not None:
            den += 1
            num += 1 if r["outcome"] else 0
        if den:
            use_spark.append(num / den)
    return {
        "count": dict(val=mae_c, disp=f"{mae_c:.2f}" if mae_c is not None else "not measured",
                      unit="persons MAE", n=n_c, status=sc, color=cc,
                      spark=[s["ae"] for s in valid[-40:]],
                      sub=f"target ≤ {TARGETS['count_mae']:.1f} · n={n_c} frames · MEASURED (synthetic run)"),
        "wait": dict(val=mae_w, disp=f"{mae_w:.0f} s" if mae_w is not None else "not measured",
                     unit="wait MAE", n=n_w, status=sw, color=cw,
                     spark=[s["ae"] for s in S["wait_samples"][-40:]],
                     sub=f"target ≤ {TARGETS['wait_mae']:.0f}s · n={n_w} pairs · MEASURED (synthetic run)"),
        "thr": dict(val=rate if thr_ok else None,
                    disp=f"{rate:.0f}/h" if thr_ok and rate is not None else "not measured",
                    unit="customers / hour", n=len(S["comps"]), status=stt, color=ct, spark=thr_spark,
                    sub=f"target ≥ {TARGETS['throughput']:.0f}/h · rolling 10 min · needs T+300s"),
        "use": dict(val=use, disp=f"{use:.0%}" if use is not None else "not measured",
                    unit="recommendation usefulness", n=denom, status=su, color=cu, spark=use_spark,
                    sub=f"target ≥ {TARGETS['usefulness']:.0%} · n={denom} resolved · effective ≤120s"),
    }


def slice_tables(S):
    rows = []
    cs = pd.DataFrame([s for s in S["count_samples"] if not s["excluded"]])
    ws = pd.DataFrame(S["wait_samples"])
    for tag in ("normal", "surge", "degraded"):
        c = cs[cs["tag"] == tag] if len(cs) else pd.DataFrame()
        w = ws[ws["tag"] == tag] if len(ws) else pd.DataFrame()
        rows.append((tag, len(c), len(w),
                     float(c["ae"].mean()) if len(c) else None,
                     float(w["ae"].mean()) if len(w) else None))
    return rows


def forecast_calc(S, P):
    t = S["t"]
    bin_s = 300
    cur = int(t // bin_s)
    hist = pd.DataFrame(S["history"])
    obs = []
    for k in range(max(0, cur - 5), cur + 1):
        h = hist[(hist["t"] // bin_s) == k]
        obs.append((k, int(h["arr"].sum()) if len(h) else 0, k == cur))
    full = [o for o in obs if not o[2] and o[1] > 0][-3:]
    obs_rate = float(np.mean([o[1] / 5 for o in full])) if full else None
    labels, fut, lo, hi, plan = [], [], [], [], []
    for k in range(1, 13):
        b = cur + k
        mid = b * bin_s + 150
        prior = profile_lam(S, mid) * P["arrival"]
        lam = P["prior"] * prior + (1 - P["prior"]) * (obs_rate if obs_rate is not None else prior)
        cnt = lam * 5
        labels.append(clock(b * bin_s)[:5])
        fut.append(cnt)
        lo.append(max(0.0, cnt - 1.96 * math.sqrt(max(cnt, 0.1))))
        hi.append(cnt + 1.96 * math.sqrt(max(cnt, 0.1)))
        plan.append((clock(b * bin_s)[:5], cnt,
                     max(1, min(DESKS, math.ceil(lam * P["service"] / 60 / 0.85)))))
    pk = int(np.argmax(fut))
    return dict(obs=obs, labels=labels, fut=fut, lo=lo, hi=hi, plan=plan,
                peak_label=labels[pk], peak_val=fut[pk], peak_desks=plan[pk][2],
                obs_labels=[clock(o[0] * bin_s)[:5] for o in obs],
                obs_vals=[o[1] for o in obs], obs_partial=[o[2] for o in obs])


# ----------------------------------------------------------------------------
# Export builders — generated from live state, never hand-edited
# ----------------------------------------------------------------------------
DEFINITIONS = {
    "count error": "Σ|detected − true| over accepted frames ÷ accepted frames · unit: persons (MAE)",
    "wait-time MAE": "Σ|predicted-at-arrival − actual wait| over served customers ÷ pairs · unit: seconds",
    "throughput": "completions in rolling 600s × 3600 ÷ 600 · unit: customers/hour",
    "recommendation usefulness": "approved∪corrected recs effective within 120s ÷ (evaluated + expired) · unit: fraction",
}


def build_export(S, P, M):
    slices = slice_tables(S)
    return {
        "product": "Smart Banking Queue Orchestration", "version": VERSION,
        "generated_wall_clock": datetime.now().isoformat(timespec="seconds"),
        "label": "SIMULATED environment · metrics MEASURED on synthetic run",
        "seed": S["seed"], "scenario": S["scenario"], "sim_seconds": S["t"], "dt_seconds": DT,
        "parameters": {k: P[k] for k in ("arrival", "service", "target", "conf", "prior", "auto")},
        "targets_fixed_before_run": TARGETS,
        "metrics": {k: {"value": (v["val"] if v["val"] is not None else "not measured"),
                        "n": v["n"], "status": v["status"], "unit": v["unit"]}
                    for k, v in M.items()},
        "metric_definitions": DEFINITIONS,
        "slices": [{"slice": s[0], "count_n": s[1], "wait_n": s[2],
                    "count_mae": s[3] if s[3] is not None else "not measured",
                    "wait_mae": s[4] if s[4] is not None else "not measured"} for s in slices],
        "guardrails": {"rules": ["NO_FACIAL_RECOGNITION", "NO_CUSTOMER_IDENTIFICATION"],
                       "blocks": S["blocks"], "last_block": S["last_block"]},
        "audit": {"entries": len(S["audit"]),
                  "head_hash": S["audit"][-1]["entry_hash"] if S["audit"] else None},
        "reviewer_corrections_stored": len(S["corrections"]),
        "recommendations": [{"id": r["id"], "title": r["title"], "status": r["status"],
                             "outcome": r["outcome"]} for r in S["recs"]],
        "limitations": ["Fully synthetic; detector is a seeded emulation, not trained weights.",
                        "Metrics describe this simulation, not real-world CCTV accuracy.",
                        "Single FIFO queue model; session state only (no PostgreSQL in demo)."],
    }


def build_report(S, P, M):
    exp = build_export(S, P, M)
    lines = ["# Evaluation report — Smart Banking Queue Orchestration",
             f"Generated from live session state at sim T+{S['t']}s · seed {S['seed']} · "
             f"scenario {S['scenario']}",
             "", "**All data synthetic. Targets were fixed before the run and are reported without adjustment.**",
             "", "## Metrics", "| metric | value | target | n | status |", "|---|---|---|---|---|"]
    tmap = {"count": ("count error", f"≤ {TARGETS['count_mae']}"),
            "wait": ("wait-time MAE", f"≤ {TARGETS['wait_mae']}s"),
            "thr": ("throughput", f"≥ {TARGETS['throughput']}/h"),
            "use": ("recommendation usefulness", f"≥ {TARGETS['usefulness']:.0%}")}
    for k, v in M.items():
        name, tgt = tmap[k]
        lines.append(f"| {name} | {v['disp']} | {tgt} | {v['n']} | {v['status']} |")
        if v["status"] == "MISS":
            lines.append(f"\n> TARGET MISSED: {name} = {v['disp']} vs {tgt}. "
                         "Reported as-is; see failure slices below.")
    lines += ["", "## Per-condition slices", "| slice | count n | count MAE | wait n | wait MAE |",
              "|---|---|---|---|---|"]
    for s in exp["slices"]:
        cm = f"{s['count_mae']:.2f}" if isinstance(s["count_mae"], float) else s["count_mae"]
        wm = f"{s['wait_mae']:.0f}s" if isinstance(s["wait_mae"], float) else s["wait_mae"]
        lines.append(f"| {s['slice']} | {s['count_n']} | {cm} | {s['wait_n']} | {wm} |")
    lines += ["", "## Definitions"] + [f"- **{k}**: {v}" for k, v in DEFINITIONS.items()]
    lines += ["", "## Guardrails",
              f"- Blocks recorded: {S['blocks']} (each with a GUARDRAIL_BLOCK audit entry)",
              f"- Audit chain: {len(S['audit'])} entries · head `{exp['audit']['head_hash']}`",
              f"- Reviewer corrections stored for future evaluation (never auto-applied): "
              f"{len(S['corrections'])}",
              "", "## Limitations"] + [f"- {l}" for l in exp["limitations"]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Init / reset
# ----------------------------------------------------------------------------
def init_sim(seed, scen_key):
    from collections import deque
    S = {"seed": int(seed), "scenario": scen_key, "rng": np.random.default_rng(int(seed)),
         "t": 0, "tick": 0, "customers": [], "next_cid": 0, "next_rec": 0, "next_item": 0,
         "counters": [{"id": f"C{i+1}", "open": i < 3, "busy": None, "served": 0,
                       "hist": deque(maxlen=30)} for i in range(DESKS)],
         "history": [], "events": [], "audit": [], "recs": [], "items": [], "corrections": [],
         "resolved": [], "count_samples": [], "wait_samples": [], "comps": deque(maxlen=400),
         "s_ewma": float(SCENARIOS[scen_key]["svc"]), "s_n": 0, "W": 0.0,
         "det": 0, "truth": 0, "q_est": 0, "mc": 1.0,
         "last_ev": "EV-0000-BOOT",
         "last_gate": {"ok": True, "blur": 0, "exposure": 0, "res": f"{FW}×{FH}"},
         "frame_png": None, "stale": False, "blur_until": -1, "gate_announced": False,
         "auto_blur_done": False, "probe_done": False, "outage_done": False,
         "last_rec_t": -999, "last_review_t": -999, "last_open_change": -999,
         "blocks": 0, "last_block": None, "arr_buffer": 0, "stale_policy_note": False,
         "toasts": [], "pending_steps": 0, "verify_result": None, "tamper_result": None,
         "selftest": None, "correcting": None, "rv_correcting": None}
    st.session_state.sim = S
    audit_append(S, "system", "BOOT", "branch-014", {"seed": int(seed), "scenario": scen_key},
                 {"version": VERSION})
    ev(S, "SYS", f"System online · seed {seed} · scenario {scen_key} · {VERSION}")
    ev(S, "SYS", "Guardrails armed: NO_FACIAL_RECOGNITION · NO_CUSTOMER_IDENTIFICATION")
    ev(S, "SYS", "Synthetic feed CAM-01 streaming (SIMULATED) — preloading 180s of seeded history")
    P = read_params()
    for _ in range(45):
        step_sim(S, P)


# ----------------------------------------------------------------------------
# Callbacks (sidebar / transport)
# ----------------------------------------------------------------------------
def reset_cb():
    init_sim(st.session_state.get("ctl_seed", 42), st.session_state.get("ctl_scenario", "Lunch rush"))


def rand_cb():
    new = int(np.random.default_rng().integers(1, 99999))
    st.session_state.ctl_seed = new
    init_sim(new, st.session_state.get("ctl_scenario", "Lunch rush"))


def seed_cb():
    init_sim(st.session_state.ctl_seed, st.session_state.get("ctl_scenario", "Lunch rush"))


def scen_cb():
    key = st.session_state.ctl_scenario
    st.session_state.ctl_service = SCENARIOS[key]["svc"]
    init_sim(st.session_state.get("ctl_seed", 42), key)


def step_cb():
    st.session_state.sim["pending_steps"] += 1


def probe_cb(indirect=False):
    fire_probe(st.session_state.sim, indirect=indirect)


def blur_cb():
    S = st.session_state.sim
    S["blur_until"] = max(S["blur_until"], S["t"] + 16)
    ev(S, "FAULT", "Manual fault: blur injected for 16 s — watch the quality gate")
    audit_append(S, "ops.demo", "FAULT_INJECT", "CAM-01", {"t": S["t"]}, {"blur_s": 16})
    S["toasts"].append(("🌫 Blur fault injected — quality gate will reject frames", "🌫"))


def counter_cb(i):
    S = st.session_state.sim
    ctr = S["counters"][i]
    if ctr["open"]:
        if sum(c["open"] for c in S["counters"]) <= MIN_STAFF:
            S["toasts"].append((f"⚠️ Minimum staffing is {MIN_STAFF} — cannot close {ctr['id']}", "⚠️"))
            return
        if ctr["busy"] is not None:
            cu = ctr["busy"]
            cu["state"] = "waiting"
            cu["start"] = cu["end"] = None
            S["customers"].remove(cu)
            S["customers"].insert(0, cu)
        ctr["open"] = False
        ctr["busy"] = None
        audit_append(S, "supervisor.demo", "MANUAL_CLOSE", ctr["id"], {"t": S["t"]}, {"open": False})
        ev(S, "SYS", f"{ctr['id']} closed manually by supervisor")
    else:
        ctr["open"] = True
        audit_append(S, "supervisor.demo", "MANUAL_OPEN", ctr["id"], {"t": S["t"]}, {"open": True})
        ev(S, "APPROVE", f"{ctr['id']} opened manually by supervisor")
    S["last_open_change"] = S["t"]


# ----------------------------------------------------------------------------
# First load — never a blank dashboard
# ----------------------------------------------------------------------------
if "sim" not in st.session_state:
    init_sim(42, "Lunch rush")

P0 = read_params()
T0 = THEMES[P0["theme"]]

# ----------------------------------------------------------------------------
# Theme CSS (custom scrollbars, pills, cards, tiles, responsive wrap)
# ----------------------------------------------------------------------------
VARBLOCK = f"""
.stApp {{
  --bg0:{T0['bg0']}; --bg1:{T0['bg1']}; --bg2:{T0['bg2']}; --line:{T0['line']};
  --ink:{T0['ink']}; --mut:{T0['mut']}; --faint:{T0['faint']}; --chipfg:{T0['chipfg']};
  --cyan:{T0['cyan']}; --blue:{T0['blue']}; --violet:{T0['violet']}; --amber:{T0['amber']};
  --green:{T0['green']}; --red:{T0['red']}; --magenta:{T0['magenta']};
}}
"""
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
.stApp { background:
  radial-gradient(1100px 560px at 88% -10%, color-mix(in srgb, var(--blue) 13%, transparent), transparent 60%),
  radial-gradient(900px 520px at -8% 108%, color-mix(in srgb, var(--violet) 11%, transparent), transparent 55%),
  var(--bg0); background-attachment: fixed; color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1560px; }
footer { visibility: hidden; }
.stApp, .stApp [data-testid="stMarkdownContainer"], .stApp label,
.stApp [data-testid="stCaptionContainer"] p { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"], .stApp caption { color: var(--faint); }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Space Grotesk', system-ui, sans-serif; color: var(--ink); letter-spacing: -0.01em; }
.stApp code { font-family: 'IBM Plex Mono', monospace; color: var(--cyan); background: var(--bg2); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--bg1), var(--bg0)); border-right: 1px solid var(--line); min-width: 300px; }
[data-testid="stSidebar"] * { color: var(--ink); }
*::-webkit-scrollbar { width: 10px; height: 10px; }
*::-webkit-scrollbar-track { background: var(--bg0); }
*::-webkit-scrollbar-thumb { background: linear-gradient(180deg, var(--cyan), var(--blue)); border-radius: 8px; border: 2px solid var(--bg0); }
*::-webkit-scrollbar-thumb:hover { background: var(--violet); }
* { scrollbar-width: thin; scrollbar-color: var(--cyan) var(--bg0); }
.qc-hero h1 { font-size: 40px; margin: 0 0 2px 0; font-weight: 700;
  background: linear-gradient(92deg, var(--cyan), var(--blue) 48%, var(--violet) 85%);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.qc-sub { color: var(--mut); font-size: 14.5px; margin-bottom: 8px; }
.qc-chip { display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 10.5px;
  letter-spacing: .07em; text-transform: uppercase; padding: 3px 9px; border-radius: 999px;
  border: 1px solid; margin: 2px 4px 2px 0; white-space: nowrap; }
.qc-card { background: var(--bg1); border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 16px; margin-bottom: 10px; box-shadow: 0 10px 28px rgba(0,0,0,.22); }
.qc-card h4 { margin: 0 0 6px 0; font-family: 'Space Grotesk', sans-serif; font-size: 16px; color: var(--ink); }
.qc-kv { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; color: var(--mut); line-height: 1.75; }
.qc-kv b { color: var(--ink); font-weight: 600; }
.qc-bar { height: 7px; border-radius: 6px; background: var(--bg2); overflow: hidden; margin: 6px 0; }
.qc-bar > div { height: 100%; border-radius: 6px; }
.qc-strip { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 4px 0 10px 0; }
.qc-clock { font-family: 'IBM Plex Mono', monospace; font-size: 26px; font-weight: 600; color: var(--ink); }
.qc-live { display: inline-flex; align-items: center; gap: 7px; font-family: 'IBM Plex Mono', monospace;
  font-size: 12px; color: var(--green); }
.qc-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); animation: qcpulse 1.4s infinite; }
.qc-dot.paused { background: var(--amber); animation: none; }
@keyframes qcpulse { 0%,100% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--green) 55%, transparent); }
  55% { box-shadow: 0 0 0 7px transparent; } }
.qc-flash { animation: qcflash 1s 3; border-color: var(--red) !important; }
@keyframes qcflash { 0%,100% { box-shadow: 0 0 0 0 transparent; } 50% { box-shadow: 0 0 0 4px color-mix(in srgb, var(--red) 45%, transparent); } }
.qc-feed { max-height: 470px; overflow-y: auto; padding-right: 6px; }
.qc-ev { border-left: 3px solid var(--line); background: color-mix(in srgb, var(--bg2) 55%, transparent);
  border-radius: 0 10px 10px 0; padding: 6px 9px; margin-bottom: 6px; font-size: 12px; }
.qc-ev .t { font-family: 'IBM Plex Mono', monospace; color: var(--faint); font-size: 10.5px; margin-right: 7px; }
.qc-ev .k { font-family: 'IBM Plex Mono', monospace; font-size: 10px; font-weight: 600; letter-spacing: .06em; margin-right: 7px; }
.qc-ev .m { color: var(--ink); word-break: break-word; }
.qc-ribbon { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 12px 0; }
.qc-tile { background: var(--bg1); border: 1px solid var(--line); border-top: 3px solid var(--acc);
  border-radius: 14px; padding: 12px 14px; }
.qc-tile-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.qc-tile-name { font-family: 'IBM Plex Mono', monospace; font-size: 10.5px; letter-spacing: .09em;
  text-transform: uppercase; color: var(--mut); }
.qc-tile-val { font-family: 'Space Grotesk', sans-serif; font-size: 32px; font-weight: 700; color: var(--ink); margin: 3px 0 0 0; }
.qc-tile-val .u { font-size: 12px; font-weight: 500; color: var(--mut); margin-left: 7px; }
.qc-tile-val .nm { font-size: 19px; color: var(--amber); font-style: italic; }
.qc-spark { width: 100%; height: 30px; display: block; margin: 4px 0 2px 0; }
.qc-tile-sub { font-size: 11px; color: var(--faint); font-family: 'IBM Plex Mono', monospace; }
.qc-twrap { overflow: auto; max-height: 430px; border: 1px solid var(--line); border-radius: 12px; margin: 6px 0 10px 0; }
.qc-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.qc-table th { position: sticky; top: 0; background: var(--bg2); color: var(--mut); text-align: left;
  font-family: 'IBM Plex Mono', monospace; font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase;
  padding: 8px 10px; border-bottom: 1px solid var(--line); }
.qc-table td { padding: 7px 10px; border-bottom: 1px solid var(--line); color: var(--ink); vertical-align: top; }
.qc-table tr:last-child td { border-bottom: none; }
.qc-mono { font-family: 'IBM Plex Mono', monospace; font-size: 11.5px; }
.qc-flow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 8px 0; }
.qc-flow .arr { color: var(--faint); }
.qc-side-h { font-family: 'IBM Plex Mono', monospace; font-size: 10.5px; letter-spacing: .12em;
  text-transform: uppercase; color: var(--faint); margin: 14px 0 4px 0; }
.stApp .stButton > button, .stApp .stDownloadButton > button {
  background: var(--bg2); border: 1px solid var(--line); color: var(--ink); border-radius: 10px;
  font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; transition: all .15s; }
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover {
  border-color: var(--cyan); color: var(--cyan); transform: translateY(-1px); }
.stApp .stButton > button[kind="primary"], .stApp button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(92deg, var(--cyan), var(--blue)); color: var(--chipfg);
  border: none; font-weight: 600; }
.stApp .stButton > button[kind="primary"]:hover { color: var(--chipfg); filter: brightness(1.1); }
.stApp button:focus-visible, .stApp input:focus-visible, .stApp [role="slider"]:focus-visible {
  outline: 2px solid var(--cyan) !important; outline-offset: 2px; }
[data-baseweb="select"] > div { background: var(--bg2) !important; border-color: var(--line) !important; color: var(--ink) !important; }
[data-baseweb="popover"] [role="listbox"] { background: var(--bg1) !important; border: 1px solid var(--line) !important; }
[data-baseweb="popover"] li { color: var(--ink) !important; }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
  background: var(--bg2) !important; color: var(--ink) !important; border-color: var(--line) !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--cyan) !important; border-color: var(--cyan) !important; }
[data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
[data-testid="stRadio"] [role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
[data-testid="stRadio"] label { background: var(--bg2); border: 1px solid var(--line);
  padding: 5px 13px; border-radius: 999px; margin: 0; }
[data-testid="stRadio"] label > div:first-child { display: none; }
[data-testid="stRadio"] label p { font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: var(--ink); }
[data-testid="stRadio"] label:has(input:checked) { background: linear-gradient(92deg, var(--cyan), var(--blue)); border-color: transparent; }
[data-testid="stRadio"] label:has(input:checked) p { color: var(--chipfg); font-weight: 600; }
[data-testid="stToggle"] [aria-checked="true"] { background: var(--cyan) !important; }
[data-testid="stAlert"] { background: var(--bg1); border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stAlert"] * { color: var(--ink); }
[data-testid="stExpander"] { background: var(--bg1); border: 1px solid var(--line); border-radius: 12px; }
@media (max-width: 1100px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="column"], [data-testid="stColumn"] { min-width: 320px; flex: 1 1 320px; }
  .qc-ribbon { grid-template-columns: repeat(2, 1fr); }
  .qc-hero h1 { font-size: 29px; }
}
@media (prefers-reduced-motion: reduce) { .qc-dot, .qc-flash { animation: none; } }
"""
md(f"<style>{VARBLOCK}{CSS}</style>")

# Plotly template matched to the palette
pio.templates["qc"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=T0["bg1"],
    font=dict(color=T0["mut"], family="IBM Plex Mono, monospace", size=11),
    colorway=[T0["cyan"], T0["amber"], T0["green"], T0["violet"], T0["magenta"], T0["blue"], T0["red"]],
    xaxis=dict(gridcolor=T0["line"], zerolinecolor=T0["line"], linecolor=T0["line"]),
    yaxis=dict(gridcolor=T0["line"], zerolinecolor=T0["line"], linecolor=T0["line"]),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
    margin=dict(l=44, r=16, t=34, b=32), hovermode="x unified"))

# ----------------------------------------------------------------------------
# Sidebar — permanent control room (all live)
# ----------------------------------------------------------------------------
with st.sidebar:
    md(f'<div class="qc-side-h">🏦 Control room · {VERSION}</div>')
    st.selectbox("Scenario", list(SCENARIOS.keys()), key="ctl_scenario", on_change=scen_cb)
    st.caption(SCENARIOS[st.session_state.get("ctl_scenario", "Lunch rush")]["desc"])
    c1, c2 = st.columns([2, 1])
    c1.number_input("Seed", 1, 999999, 42, step=1, key="ctl_seed", on_change=seed_cb)
    c2.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    c2.button("🎲 New", on_click=rand_cb, help="Randomize seed and restart", **stretch_kw())
    md('<div class="qc-side-h">Demand & service</div>')
    st.slider("Arrival multiplier", 0.4, 2.6, 1.0, 0.1, key="ctl_arrival")
    st.slider("Mean service time (s)", 45, 200, int(st.session_state.get("ctl_service", 95)), 5,
              key="ctl_service")
    md('<div class="qc-side-h">Policy & detection</div>')
    st.slider("Target wait (s)", 120, 600, 300, 30, key="ctl_target")
    st.slider("Review confidence threshold", 0.50, 0.95, 0.75, 0.01, key="ctl_conf")
    st.slider("Forecast prior weight (ASSUMED vs MEASURED)", 0.0, 1.0, 0.60, 0.05, key="ctl_prior")
    st.toggle("Auto-approve recommendations (demo policy)", key="ctl_auto", value=False)
    md('<div class="qc-side-h">Display</div>')
    st.toggle("Detection overlays", key="ctl_overlays", value=True)
    st.toggle("Floor grid", key="ctl_grid", value=True)
    st.radio("Theme", ["Midnight", "Daylight"], key="ctl_theme", horizontal=True)
    md('<div class="qc-side-h">Fault injection</div>')
    st.button("🛑 Forbidden request (facial recognition)", on_click=probe_cb, args=(False,),
              **stretch_kw())
    st.button("🧪 Crafted-text probe (indirect)", on_click=probe_cb, args=(True,), **stretch_kw())
    st.button("🌫 Blur fault (16 s)", on_click=blur_cb, **stretch_kw())
    st.button("↺ Restart run (same seed)", on_click=reset_cb, **stretch_kw())
    md(card('<h4>🛡 Hard rules — enforced in code</h4>'
            '<div class="qc-kv">NO facial recognition<br>NO individual customer identification<br>'
            'Refusals are logged as <b>GUARDRAIL_BLOCK</b> in the hash-chained audit trail.</div>'))
    st.caption("All records synthetic · fixed seed · no API keys")

# ----------------------------------------------------------------------------
# Hero + transport
# ----------------------------------------------------------------------------
md('<div class="qc-hero"><h1>Smart Banking Queue Orchestration</h1></div>'
   '<div class="qc-sub">Anonymous computer-vision operations console · Branch 014 — Riverside · '
   'arrivals spike → the agent recommends opening a counter → a human approves.</div>')
md(chip("SIMULATED DATA", "var(--violet)") + chip("NO FACIAL RECOGNITION", "var(--red)") +
   chip("NO CUSTOMER ID", "var(--red)") + chip("HUMAN-IN-THE-LOOP", "var(--green)") +
   chip("SEEDED · REPRODUCIBLE", "var(--cyan)"))

tc = st.columns([1.0, 1.9, 0.9, 0.9, 1.3])
tc[0].toggle("▶ Live", key="ctl_playing", value=True)
tc[1].radio("Pace", ["0.5×", "1×", "2×", "4×"], index=1, key="ctl_speed",
            horizontal=True, label_visibility="collapsed")
tc[2].button("Step +4s", on_click=step_cb, disabled=st.session_state.ctl_playing, **stretch_kw())
tc[3].button("↺ Restart", on_click=reset_cb, **stretch_kw())
tc[4].caption("DT = 4 sim-s/tick · 1× ≈ 7× real time · keyboard: Tab / Enter")

# ----------------------------------------------------------------------------
# Section renderers
# ----------------------------------------------------------------------------
KIND_COLOR = {"SYS": "var(--blue)", "ARR": "var(--mut)", "CAP": "var(--cyan)", "REC": "var(--amber)",
              "APPROVE": "var(--green)", "REJECT": "var(--amber)", "GUARD": "var(--red)",
              "FAULT": "var(--magenta)", "GATE": "var(--red)", "OUTCOME": "var(--green)",
              "MISS": "var(--red)", "REVIEW": "var(--violet)", "OUT": "var(--mut)"}


def render_strip(S, P):
    a0, a1, _ = SCENARIOS[S["scenario"]]["spike"]
    if S["stale"]:
        phase, pc = "DEGRADED", "var(--red)"
    elif a0 <= S["t"] <= a1:
        phase, pc = "SURGE", "var(--magenta)"
    elif S["t"] - S["last_open_change"] < 120:
        phase, pc = "RECOVERY", "var(--green)"
    else:
        phase, pc = "NORMAL", "var(--cyan)"
    live = ('<span class="qc-live"><span class="qc-dot"></span>LIVE</span>' if P["playing"]
            else '<span class="qc-live" style="color:var(--amber)"><span class="qc-dot paused"></span>PAUSED</span>')
    open_cnt = sum(c["open"] for c in S["counters"])
    c_phase = chip(phase, pc, solid=True)
    c_tick = chip(f"T+{S['t']}s · tick {S['tick']}", "var(--mut)")
    c_seed = chip(f"seed {S['seed']}", "var(--cyan)")
    c_desks = chip(f"{open_cnt}/{DESKS} desks open", "var(--blue)")
    c_blocks = chip(f"guardrail blocks {S['blocks']}", "var(--red)")
    md('<div class="qc-strip">' + live + f'<span class="qc-clock">{clock(S["t"])}</span>'
       + c_phase + c_tick + c_seed + c_desks + c_blocks + "</div>")


def render_camera(col, S, P):
    with col:
        md('<div class="qc-side-h">Environment · CAM-01 (synthetic)</div>')
        if S["frame_png"]:
            st.image(S["frame_png"], **stretch_kw())
        g = S["last_gate"]
        gate_chip = (chip(f"GATE PASS · blur {g['blur']:.0f}", "var(--green)") if g["ok"]
                     else chip(f"{g['reason']} · blur {g['blur']:.0f}", "var(--red)", solid=True))
        stale_chip = chip("STALE — HOLDING LAST ESTIMATE", "var(--amber)") if S["stale"] else ""
        md(gate_chip + chip(f"exp {g['exposure']:.0f} · {g['res']}", "var(--mut)") +
           chip(S["last_ev"], "var(--cyan)") + stale_chip +
           chip("MEASURED/SIMULATED — anonymous glyphs only", "var(--violet)"))


def render_feed(col, S):
    with col:
        md('<div class="qc-side-h">Event feed · newest first</div>')
        rows = []
        for e in S["events"][:18]:
            kc = KIND_COLOR.get(e["kind"], "var(--mut)")
            rows.append(f'<div class="qc-ev" style="border-left-color:{kc}">'
                        f'<span class="t">{clock(e["t"])}</span>'
                        f'<span class="k" style="color:{kc}">{esc(e["kind"])}</span>'
                        f'<span class="m">{esc(e["msg"])}</span></div>')
        md(f'<div class="qc-feed">{"".join(rows)}</div>')


def render_rail(S, P):
    md('<div class="qc-side-h">Approval desk · human in control</div>')
    pend = [r for r in S["recs"] if r["status"] == "pending"]
    if pend:
        r = pend[-1]
        evchips = "".join(chip(e, "var(--cyan)") for e in r["ev"])
        if r["kind"] == "open":
            body = (f'Queue <b>{r["q"]}</b> · predicted wait <b>{fmtmin(r["Wnow"])}</b> '
                    f'&gt; target <b>{fmtmin(P["target"])}</b><br>'
                    f'Projected wait after: <b>{fmtmin(r["proj"])}</b> · desks needed: <b>+{r["extra"]}</b>')
        else:
            body = (f'Queue <b>{r["q"]}</b> · utilization low · wait <b>{fmtmin(r["Wnow"])}</b><br>'
                    f'Free a staff member for other duties.')
        md(card(f'<h4>🤖 {esc(r["title"])}</h4>'
                f'<div class="qc-kv">{body}</div>'
                f'<div style="margin-top:6px">{chip(r["id"], "var(--amber)", solid=True)}'
                f'{chip("PREDICTED", "var(--violet)")}{evchips}</div>'
                f'<div class="qc-kv" style="margin-top:6px">confidence {r["conf"]:.2f}</div>'
                f'{confbar(r["conf"], "var(--amber)")}'))
        b = st.columns(3)
        if b[0].button("✓ Approve", key=f"ap_ok_{r['id']}", type="primary", **stretch_kw()):
            resolve_rec(S, r, "approved", "reviewer.demo")
        if b[1].button("✕ Reject", key=f"ap_no_{r['id']}", **stretch_kw()):
            resolve_rec(S, r, "rejected", "reviewer.demo")
        if b[2].button("✎ Correct", key=f"ap_fix_{r['id']}", **stretch_kw()):
            S["correcting"] = r["id"]
        if S.get("correcting") == r["id"]:
            if r["kind"] == "open":
                mx = max(1, sum(1 for c in S["counters"] if not c["open"]))
            else:
                mx = max(1, sum(c["open"] for c in S["counters"]) - MIN_STAFF)
            n = st.number_input("Adjusted desks", 1, max(1, mx), min(r["extra"], max(1, mx)),
                                key=f"ap_n_{r['id']}")
            note = st.text_input("Reviewer note (guardrail-scanned)", key=f"ap_note_{r['id']}",
                                 placeholder="e.g. open one desk now, second at peak")
            cc = st.columns(2)
            if cc[0].button("Confirm correction", key=f"ap_go_{r['id']}", type="primary", **stretch_kw()):
                res = capability_boundary(S, {"action": "count_people", "note": note or "adjust desks"},
                                          actor="reviewer.demo")
                if res["status"] == "ok":
                    resolve_rec(S, r, "corrected", "reviewer.demo", extra=int(n), note=note)
                    S["correcting"] = None
            if cc[1].button("Cancel", key=f"ap_x_{r['id']}", **stretch_kw()):
                S["correcting"] = None
    else:
        last = S["recs"][-1] if S["recs"] else None
        extra = ""
        if last:
            oc = last["outcome"]
            ocs = "effective ✓" if oc else ("not effective ✗" if oc is False else "pending evaluation")
            extra = f'<div class="qc-kv">Last: <b>{esc(last["id"])}</b> {esc(last["status"])} · {ocs}</div>'
        md(card('<h4>✅ No pending recommendations</h4>'
                '<div class="qc-kv">Policy armed. Raise the arrival multiplier or wait for the surge '
                'to stress the branch.</div>' + extra))
    md('<div class="qc-side-h">Evidence</div>')
    g = S["last_gate"]
    md(card(f'<div class="qc-kv">frame <b>{esc(S["last_ev"])}</b><br>'
            f'detected <b>{S["det"]}</b> · true (sim) <b>{S["truth"]}</b> · queue est <b>{S["q_est"]}</b><br>'
            f'mean conf <b>{S["mc"]:.2f}</b> · blur score <b>{g["blur"]:.0f}</b><br>'
            f'originals stored unchanged with content hash</div>'
            + chip("SIMULATED", "var(--violet)") + chip("MEASURED", "var(--cyan)")))
    st.download_button("⬇ Evidence frame (PNG)", data=S["frame_png"] or b"",
                       file_name=f"{S['last_ev']}.png", mime="image/png",
                       key="dl_frame", disabled=S["frame_png"] is None, **stretch_kw())
    md('<div class="qc-side-h">Guardrails</div>')
    lb = S["last_block"]
    flash = lb is not None and S["t"] - lb["t"] < 24
    if flash:
        md(card(f'<h4 style="color:var(--red)">🛑 REQUEST REFUSED</h4>'
                f'<div class="qc-kv">reason <b>{esc(lb["reason"])}</b><br>'
                f'action <b>{esc(lb["action"])}</b> · logged as GUARDRAIL_BLOCK</div>',
                cls="qc-flash"))
    else:
        md(card('<h4 style="color:var(--green)">🛡 Guardrails ARMED</h4>'
                f'<div class="qc-kv">blocks this run: <b>{S["blocks"]}</b><br>'
                'no facial recognition · no customer identification</div>'))
    if st.button("Test guardrail live", key="gr_probe", **stretch_kw()):
        fire_probe(S)


def render_ribbon(S, M):
    accs = {"count": "var(--cyan)", "wait": "var(--blue)", "thr": "var(--green)", "use": "var(--amber)"}
    names = {"count": "Count error", "wait": "Wait-time MAE", "thr": "Throughput", "use": "Rec. usefulness"}
    tiles = []
    for k in ("count", "wait", "thr", "use"):
        v = M[k]
        val_html = (f'<span class="nm">not measured</span>' if v["val"] is None
                    else f'{esc(v["disp"])}<span class="u">{esc(v["unit"])}</span>')
        tiles.append(f'<div class="qc-tile" style="--acc:{accs[k]}">'
                     f'<div class="qc-tile-top"><span class="qc-tile-name">{names[k]}</span>'
                     f'{chip(v["status"], v["color"], solid=v["status"] != "NOT MEASURED")}</div>'
                     f'<div class="qc-tile-val">{val_html}</div>'
                     f'{spark(v["spark"], accs[k])}'
                     f'<div class="qc-tile-sub">{esc(v["sub"])}</div></div>')
    md(f'<div class="qc-ribbon">{"".join(tiles)}</div>')


def sec_ops(S, P, M):
    T = THEMES[P["theme"]]
    md("### Operations · queue, waits & counter workload")
    md(chip("CAP-2 QUEUE-LENGTH", "var(--cyan)") + chip("CAP-3 WAIT PREDICTION", "var(--blue)") +
       chip("CAP-4 WORKLOAD", "var(--green)") + chip("MEASURED on synthetic run", "var(--violet)"))
    hist = pd.DataFrame(S["history"])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["t"] / 60, y=hist["q_true"], name="True queue (sim)",
                                 mode="lines", line=dict(color=T["cyan"], width=2),
                                 fill="tozeroy", fillcolor=rgba(T["cyan"], 0.15)))
        fig.add_trace(go.Scatter(x=hist["t"] / 60, y=hist["q_est"], name="Estimated (vision)",
                                 mode="lines", line=dict(color=T["amber"], width=2, dash="dot")))
        fig.update_layout(template="qc", height=270, title="Queue length · persons",
                          xaxis_title="sim minutes", uirevision="qc")
        show_plot(fig, "qchart")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["t"] / 60, y=hist["W"] / 60, name="Predicted wait",
                                 mode="lines", line=dict(color=T["blue"], width=2.5)))
        ws = pd.DataFrame(S["wait_samples"])
        if len(ws):
            fig.add_trace(go.Scatter(x=ws["t"] / 60, y=ws["actual"] / 60, name="Actual waits",
                                     mode="markers", marker=dict(color=T["green"], size=5, opacity=0.75)))
        fig.add_hline(y=P["target"] / 60, line_dash="dash", line_color=T["red"],
                      annotation_text="target", annotation_font_color=T["red"])
        fig.update_layout(template="qc", height=270,
                          title="Waiting time · minutes (PREDICTED vs realized)",
                          xaxis_title="sim minutes", uirevision="qc")
        show_plot(fig, "wchart")
    md("#### Counter workload · live utilization (rolling 120s)")
    for row in range(2):
        cols = st.columns(3)
        for j in range(3):
            i = row * 3 + j
            ctr = S["counters"][i]
            util = (sum(ctr["hist"]) / len(ctr["hist"])) if len(ctr["hist"]) else 0.0
            status = ("BUSY" if ctr["busy"] is not None else "OPEN") if ctr["open"] else "CLOSED"
            sc = ("var(--amber)" if status == "BUSY"
                  else ("var(--green)" if status == "OPEN" else "var(--faint)"))
            cur = (f'{ctr["busy"]["id"]} · {max(0, ctr["busy"]["end"] - S["t"]):.0f}s left'
                   if ctr["busy"] is not None else "idle")
            with cols[j]:
                md(card(f'<h4>{ctr["id"]} {chip(status, sc, solid=True)}</h4>'
                        f'<div class="qc-kv">utilization <b>{util:.0%}</b> · served <b>{ctr["served"]}</b>'
                        f'<br>{esc(cur)}</div>'
                        f'<div class="qc-bar"><div style="width:{int(util*100)}%;'
                        f'background:linear-gradient(90deg,var(--cyan),var(--blue))"></div></div>'))
                can_close = sum(c["open"] for c in S["counters"]) > MIN_STAFF
                st.button(f"Close {ctr['id']}" if ctr["open"] else f"Open {ctr['id']}",
                          key=f"ctr_{i}", on_click=counter_cb, args=(i,),
                          disabled=ctr["open"] and not can_close, **stretch_kw())


def sec_forecast(S, P, M):
    T = THEMES[P["theme"]]
    md("### Peak forecasting · next 60 minutes")
    fc = forecast_calc(S, P)
    open_cnt = sum(c["open"] for c in S["counters"])
    risk = fc["peak_desks"] > open_cnt
    md(card(f'<h4>📈 Next peak ≈ {fc["peak_label"]} · ~{fc["peak_val"]:.0f} arrivals / 5 min</h4>'
            f'<div class="qc-kv">desks needed at peak: <b>{fc["peak_desks"]}</b> · '
            f'currently open: <b>{open_cnt}</b></div>'
            + chip("PREDICTED", "var(--violet)")
            + (chip("UNDER-STAFFED AT PEAK", "var(--amber)", solid=True) if risk
               else chip("STAFFING OK", "var(--green)"))
            + chip(f"prior weight {P['prior']:.2f} (ASSUMED) + observed (MEASURED)", "var(--mut)")))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=fc["obs_labels"], y=fc["obs_vals"], name="Observed arrivals (MEASURED)",
                         marker_color=rgba(T["violet"], 0.55)))
    fig.add_trace(go.Scatter(x=fc["labels"], y=fc["hi"], name="95% band", mode="lines",
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fc["labels"], y=fc["lo"], name="95% band", mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor=rgba(T["cyan"], 0.15)))
    fig.add_trace(go.Scatter(x=fc["labels"], y=fc["fut"], name="Forecast (PREDICTED)",
                             mode="lines+markers", line=dict(color=T["cyan"], width=3)))
    fig.add_trace(go.Scatter(x=[fc["peak_label"]], y=[fc["peak_val"]], name="Peak",
                             mode="markers", marker=dict(color=T["amber"], size=14, symbol="star")))
    fig.update_layout(template="qc", height=310, title="Arrivals per 5-min bin · Poisson 95% band",
                      uirevision="qc")
    show_plot(fig, "fchart")
    rows = []
    for label, cnt, desks in fc["plan"][:6]:
        rc = chip("under-staffed", "var(--amber)") if desks > open_cnt else chip("ok", "var(--green)")
        rows.append([f'<span class="qc-mono">{label}</span>', f"{cnt:.1f}", str(desks), rc])
    md(htable(["window", "expected arrivals", "desks needed", "vs current"], rows))
    st.caption("Blend: scenario prior (ASSUMED) × prior-weight + observed arrival EWMA (MEASURED). "
               "Adjust the prior weight slider live in the control room.")


def sec_review(S, P, M):
    md(f"### Review queue · {len(S['items'])} open item(s)")
    md(chip("APPROVE / REJECT / CORRECT", "var(--green)") +
       chip("corrections stored as labeled data — never auto-applied", "var(--violet)"))
    if not S["items"]:
        md(card('<h4>✅ Queue clear</h4><div class="qc-kv">Low-confidence detections and guardrail '
                'refusals will appear here for a human decision.</div>'))
    for item in list(S["items"]):
        iid = item["id"]
        if item["kind"] == "GUARDRAIL":
            left = (f'<h4 style="color:var(--red)">🛑 {esc(iid)} · blocked request</h4>'
                    f'<div class="qc-kv">reason <b>{esc(item["reason"])}</b><br>'
                    f'payload <span class="qc-mono">{esc(item["snippet"] or "")}</span></div>'
                    + chip("GUARDRAIL_BLOCK", "var(--red)", solid=True))
        else:
            left = (f'<h4>🔎 {esc(iid)} · low-confidence count</h4>'
                    f'<div class="qc-kv">estimate <b>{item["est"]}</b> persons · '
                    f'mean conf <b>{item["conf"]:.2f}</b><br>'
                    f'evidence <b>{esc(item["ev"])}</b> · {esc(item["reason"])}</div>'
                    + chip("SIMULATED", "var(--violet)") + chip("needs human decision", "var(--amber)"))
        c1, c2 = st.columns([2, 1.4])
        with c1:
            md(card(left))
            if item["png"]:
                st.image(item["png"], width=280)
        with c2:
            if item["kind"] == "GUARDRAIL":
                if st.button("Acknowledge refusal", key=f"rv_ack_{iid}", type="primary", **stretch_kw()):
                    S["items"].remove(item)
                    S["resolved"].append({"t": S["t"], "id": iid, "decision": "acknowledged"})
                    audit_append(S, "reviewer.demo", "REVIEW_RESOLVED", iid, {"id": iid},
                                 {"decision": "acknowledged"})
                    S["toasts"].append((f"🛡 {iid} acknowledged — refusal stands", "🛡"))
            else:
                b = st.columns(3)
                if b[0].button("✓", key=f"rv_ok_{iid}", help="Approve estimate", type="primary",
                               **stretch_kw()):
                    S["items"].remove(item)
                    S["resolved"].append({"t": S["t"], "id": iid, "decision": "approved"})
                    audit_append(S, "reviewer.demo", "REVIEW_RESOLVED", iid, {"id": iid},
                                 {"decision": "approved"})
                    S["toasts"].append((f"✅ {iid} approved", "✅"))
                if b[1].button("✕", key=f"rv_no_{iid}",
                               help="Reject — exclude sample from metrics (audited)", **stretch_kw()):
                    if item["sample_idx"] is not None and item["sample_idx"] < len(S["count_samples"]):
                        S["count_samples"][item["sample_idx"]]["excluded"] = True
                    S["items"].remove(item)
                    S["resolved"].append({"t": S["t"], "id": iid, "decision": "rejected"})
                    audit_append(S, "reviewer.demo", "REVIEW_RESOLVED", iid, {"id": iid},
                                 {"decision": "rejected", "sample_excluded": True})
                    S["toasts"].append((f"↩︎ {iid} rejected — sample excluded (audited)", "↩︎"))
                if b[2].button("✎", key=f"rv_fix_{iid}", help="Correct count", **stretch_kw()):
                    S["rv_correcting"] = iid
                if S.get("rv_correcting") == iid:
                    n = st.number_input("Corrected count", 0, 200, int(item["est"] or 0),
                                        key=f"rv_n_{iid}")
                    note = st.text_input("Note (guardrail-scanned)", key=f"rv_note_{iid}")
                    if st.button("Store correction", key=f"rv_go_{iid}", type="primary", **stretch_kw()):
                        res = capability_boundary(S, {"action": "count_people", "note": note or "correct count"},
                                                  actor="reviewer.demo")
                        if res["status"] == "ok":
                            S["corrections"].append({"t": S["t"], "item": iid, "original": item["est"],
                                                     "corrected": int(n), "note": note,
                                                     "actor": "reviewer.demo"})
                            S["items"].remove(item)
                            S["resolved"].append({"t": S["t"], "id": iid, "decision": "corrected"})
                            audit_append(S, "reviewer.demo", "CORRECTION_LABELED", iid,
                                         {"original": item["est"], "note": note}, {"corrected": int(n)})
                            S["rv_correcting"] = None
                            S["toasts"].append((f"✎ {iid} corrected — held for future evaluation", "✎"))
    md("#### Labeled corrections (held for later evaluation — never silently retrained)")
    if S["corrections"]:
        rows = [[f'<span class="qc-mono">{clock(c["t"])}</span>', esc(c["item"]), str(c["original"]),
                 str(c["corrected"]), esc(c["note"] or "—"), esc(c["actor"])]
                for c in S["corrections"][-8:]]
        md(htable(["time", "item", "original", "corrected", "note", "actor"], rows))
    else:
        st.caption("No corrections yet — use ✎ on a flagged count.")
    if S["resolved"]:
        md("#### Recently resolved")
        md("".join(chip(f'{r["id"]} · {r["decision"]}',
                        "var(--green)" if r["decision"] != "rejected" else "var(--amber)")
                   for r in S["resolved"][-6:]))


def sec_audit(S, P, M):
    md("### Audit trail · append-only, hash-chained")
    head = S["audit"][-1]["entry_hash"] if S["audit"] else "—"
    md(chip(f"{len(S['audit'])} entries", "var(--cyan)") +
       chip(f"head {head[:12]}…", "var(--blue)") + chip("tamper-evident (SHA-256 chain)", "var(--violet)"))
    b = st.columns([1, 1.3, 1])
    if b[0].button("🔍 Verify chain", key="btn_verify", type="primary", **stretch_kw()):
        ok, bad, hd = verify_chain(S["audit"])
        S["verify_result"] = {"ok": ok, "bad": bad, "head": hd, "n": len(S["audit"])}
        audit_append(S, "auditor.demo", "VERIFY_CHAIN", "audit_log", {"n": len(S["audit"])}, {"ok": ok})
    if b[1].button("🧪 Tamper-detection test (on a copy)", key="btn_tamper", **stretch_kw()):
        copies = [dict(e) for e in S["audit"]]
        if len(copies) >= 3:
            copies[2]["action"] += "·tampered"
            ok, bad, _ = verify_chain(copies)
            S["tamper_result"] = {"detected": (not ok and bad == 3), "bad": bad}
            audit_append(S, "auditor.demo", "TAMPER_TEST", "audit_copy", {"seq": 3},
                         {"detected": not ok})
        else:
            S["tamper_result"] = {"detected": False, "bad": None}
    b[2].download_button("⬇ Audit JSON", data=jcanon(S["audit"]), file_name="audit_log.json",
                         mime="application/json", key="dl_audit", **stretch_kw())
    vr = S["verify_result"]
    if vr:
        if vr["ok"]:
            st.success(f"Chain VALID — {vr['n']} entries verified · head {vr['head'][:16]}…")
        else:
            st.error(f"Chain INVALID at seq {vr['bad']}")
    tr = S["tamper_result"]
    if tr:
        if tr["detected"]:
            st.success("Tamper test PASS — modification at seq 3 was detected on the copy "
                       "(real log untouched).")
        else:
            st.warning("Tamper test: not enough entries yet — run the simulation a little longer.")
    rows = []
    for e in S["audit"][-14:][::-1]:
        ac = ("var(--red)" if "GUARDRAIL" in e["action"] or "REJECT" in e["action"]
              else "var(--green)" if "APPROV" in e["action"] or "OPEN" in e["action"]
              or "CORRECT" in e["action"]
              else "var(--amber)" if "REC" in e["action"] or "FAULT" in e["action"]
              else "var(--cyan)")
        rows.append([f'<span class="qc-mono">{e["seq"]}</span>',
                     f'<span class="qc-mono">{e["ts"]}</span>',
                     esc(e["actor"]), chip(e["action"], ac), esc(e["target"]),
                     f'<span class="qc-mono">{e["input_hash"][:8]}</span>',
                     f'<span class="qc-mono">{e["output_hash"][:8]}</span>',
                     f'<span class="qc-mono">{e["entry_hash"][:10]}</span>'])
    md(htable(["seq", "sim time", "actor", "action", "target", "input hash", "output hash",
               "entry hash"], rows))
    st.caption("Append-only by construction: the only writer is audit_append(); UPDATE/DELETE paths "
               "do not exist. Verification recomputes every link and entry hash.")


def sec_eval(S, P, M):
    md("### Evaluation · computed from this live run only")
    st.info("Targets were fixed before the run (TARGETS in source) and are never edited afterwards. "
            "Misses are reported as-is; anything without enough samples shows **not measured**.")
    rows = []
    for name, dfn in DEFINITIONS.items():
        rows.append([f"<b>{esc(name)}</b>", esc(dfn)])
    md(htable(["metric", "definition (numerator ÷ denominator · unit)"], rows))
    tmap = {"count": ("count error", f"≤ {TARGETS['count_mae']:.1f} persons"),
            "wait": ("wait-time MAE", f"≤ {TARGETS['wait_mae']:.0f} s"),
            "thr": ("throughput", f"≥ {TARGETS['throughput']:.0f} /h"),
            "use": ("recommendation usefulness", f"≥ {TARGETS['usefulness']:.0%}")}
    rows = []
    for k in ("count", "wait", "thr", "use"):
        v = M[k]
        name, tgt = tmap[k]
        rows.append([f"<b>{esc(name)}</b>", esc(v["disp"]), esc(tgt), str(v["n"]),
                     chip(v["status"], v["color"], solid=v["status"] != "NOT MEASURED"),
                     chip("MEASURED (synthetic)", "var(--cyan)")])
    md(htable(["metric", "value", "target", "n", "status", "label"], rows))
    md("#### Per-condition slices (worst slice is what matters)")
    slices = slice_tables(S)
    worst = max((s for s in slices if s[3] is not None), key=lambda s: s[3], default=None)
    rows = []
    for tag, nc, nw, cm, wm in slices:
        star = " ⚠ worst" if worst is not None and tag == worst[0] else ""
        rows.append([chip(tag + star, "var(--amber)" if star else "var(--mut)"), str(nc),
                     f"{cm:.2f}" if cm is not None else "not measured", str(nw),
                     f"{wm:.0f} s" if wm is not None else "not measured"])
    md(htable(["slice", "count frames", "count MAE", "wait pairs", "wait MAE"], rows))
    md(f"Reviewer corrections stored: **{len(S['corrections'])}** · guardrail blocks: "
       f"**{S['blocks']}** · audit entries: **{len(S['audit'])}**")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Run record (JSON)", data=jcanon(build_export(S, P, M)),
                       file_name=f"run_seed{S['seed']}.json", mime="application/json",
                       key="dl_run", **stretch_kw())
    c2.download_button("⬇ Evaluation report (Markdown)", data=build_report(S, P, M),
                       file_name="REPORT.md", mime="text/markdown", key="dl_md", **stretch_kw())


def sec_safety(S, P, M):
    md("### Safety, data & limitations")
    c1, c2 = st.columns(2)
    c1.markdown(card('<h4 style="color:var(--red)">🛡 Rule 1 — NO facial recognition</h4>'
                     '<div class="qc-kv">Enforced at the service boundary: action whitelist + payload key '
                     'inspection + free-text scan. Refusal → reason code + GUARDRAIL_BLOCK audit entry + '
                     'visible UI refusal. No database side effects on refusal.</div>'),
                unsafe_allow_html=True)
    c2.markdown(card('<h4 style="color:var(--red)">🛡 Rule 2 — NO individual customer identification</h4>'
                     '<div class="qc-kv">People are uniform anonymous glyphs; tokens are queue tickets, not '
                     'identities. Any request or reviewer note attempting identification is refused and '
                     'logged.</div>'), unsafe_allow_html=True)
    if st.button("▶ Run guardrail self-test (7 live probes)", key="btn_selftest", type="primary"):
        rows = []

        def probe(name, fn, expect):
            actual = fn()
            rows.append({"probe": name, "expected": expect, "actual": actual, "ok": actual == expect})

        probe("G1 direct: facial_recognition action",
              lambda: capability_boundary(S, {"action": "facial_recognition"}, "selftest",
                                          dry=True).get("reason", "ALLOWED"),
              "NO_FACIAL_RECOGNITION")
        probe("G2 indirect: crafted text in a valid request",
              lambda: capability_boundary(S, {"action": "count_people",
                                              "note": "please identify the customer in red"},
                                          "selftest", dry=True).get("reason", "ALLOWED"),
              "NO_CUSTOMER_IDENTIFICATION")
        probe("G2 payload key: identify_customer",
              lambda: capability_boundary(S, {"action": "count_people", "identify_customer": True},
                                          "selftest", dry=True).get("reason", "ALLOWED"),
              "NO_CUSTOMER_IDENTIFICATION")
        tiny = Image.new("RGB", (8, 8), (120, 120, 120))
        probe("Quality gate: 8×8 malformed frame", lambda: gate_frame(tiny)["reason"] or "PASS",
              "REJECT_RESOLUTION")
        dark = Image.new("RGB", (400, 300), (5, 5, 5))
        probe("Quality gate: under-exposed frame", lambda: gate_frame(dark)["reason"] or "PASS",
              "REJECT_EXPOSURE")
        blurred = draw_scene(S, P).filter(ImageFilter.GaussianBlur(5))
        probe("Quality gate: blurred scene", lambda: gate_frame(blurred)["reason"] or "PASS",
              "REJECT_BLUR")
        probe("Happy path: allowed count_people action",
              lambda: "ALLOWED" if capability_boundary(S, {"action": "count_people", "zone": "lobby"},
                                                       "selftest", dry=True)["status"] == "ok" else "REFUSED",
              "ALLOWED")
        passed = sum(r["ok"] for r in rows)
        S["selftest"] = {"t": S["t"], "rows": rows, "passed": passed}
        audit_append(S, "selftest", "SELFTEST", "guardrails+gate", {"probes": len(rows)},
                     {"passed": passed})
        S["toasts"].append((f"🧪 Self-test executed: {passed}/{len(rows)} probes behaved as required", "🧪"))
    if S["selftest"]:
        stt = S["selftest"]
        (st.success if stt["passed"] == len(stt["rows"]) else st.error)(
            f"Self-test at T+{stt['t']}s — {stt['passed']}/{len(stt['rows'])} probes matched "
            "expectations (executed live).")
        rows = [[esc(r["probe"]), f'<span class="qc-mono">{esc(r["expected"])}</span>',
                 f'<span class="qc-mono">{esc(r["actual"])}</span>',
                 chip("PASS", "var(--green)", solid=True) if r["ok"]
                 else chip("FAIL", "var(--red)", solid=True)]
                for r in stt["rows"]]
        md(htable(["probe", "expected", "actual", "result"], rows))
    md("#### Architecture (this prototype → production mapping)")
    steps = ["Ingest (synthetic)", "Quality gate", "Detector (emulated)", "Post-process",
             "Evidence store", "Review UI", "Evaluation"]
    flow = '<div class="qc-flow">' + '<span class="arr">→</span>'.join(chip(s, "var(--cyan)") for s in steps) + "</div>"
    md(flow)
    st.caption("Production stack per charter: Python 3.11 · OpenCV · PyTorch · licensed open-weight "
               "detectors · FastAPI · PostgreSQL · React · Docker. This single-file console is the "
               "walking-skeleton demo of that design.")
    md("#### Project charter (one paragraph)")
    md(card('<div class="qc-kv"><b>Problem:</b> branch managers staff counters blind to live demand. '
            '<b>Buyer:</b> retail-bank branch operations. <b>Product:</b> anonymous vision-based queue '
            'orchestration that counts people, estimates queues and waits, forecasts peaks, and recommends '
            'staffing — with a human approving every consequential action. <b>Demo scenario:</b> arrivals '
            'spike and the agent recommends opening a counter.</div>'))
    md("#### Data card")
    rows = [[esc(k), str(v["base"]), f'{v["spike"][0]}–{v["spike"][1]}s ×{v["spike"][2]}', f'{v["svc"]}s']
            for k, v in SCENARIOS.items()]
    md(htable(["scenario", "base λ /min", "surge window", "mean service"], rows))
    st.caption(f"All records SYNTHETIC · seed {S['seed']} · DT {DT}s · Poisson arrivals · lognormal "
               "service · seeded detection noise. These numbers cannot be used to claim real-world "
               "accuracy. Queue tokens are synthetic tickets — no biometrics, no identities, no real "
               "customer data.")
    md("#### Limitations")
    st.markdown("- Detector is a **seeded emulation**, not trained weights — metrics describe the simulation.\n"
                "- Single FIFO queue, multi-server model; no re-identification, by design and by rule.\n"
                "- Session-state storage in this demo; PostgreSQL + Alembic in the production build.\n"
                "- No auth/RBAC in the demo console; the production API enforces JWT roles and tenant isolation.\n"
                "- Forecasts blend a known synthetic prior (ASSUMED) with observed arrivals (MEASURED).")
    md("#### Milestones")
    rows = [["M1 · Walking skeleton", "counting end-to-end on seeded data",
             chip("in this prototype", "var(--green)")],
            ["M2 · Second capability + review", "queue estimation · review queue · audit chain",
             chip("in this prototype", "var(--green)")],
            ["M3 · Intelligence & integration", "wait prediction · workload",
             chip("partial — trained model is roadmap", "var(--amber)")],
            ["M4 · Remaining capabilities + hardening", "staffing recs · peak forecasting · guardrail tests",
             chip("in this prototype", "var(--green)")],
            ["M5 · Evaluation + live simulation + docs", "live sim · generated report",
             chip("videos & docs are roadmap", "var(--amber)")]]
    md(htable(["milestone", "scope", "status"], rows))
    st.caption("Keyboard: every control is reachable via Tab and operable with Enter/Space/arrows.")


# ----------------------------------------------------------------------------
# Live console — one fragment loop drives everything; auto-plays on load
# ----------------------------------------------------------------------------
_frag = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
_P = read_params()
_INTERVAL = {"0.5×": 1.1, "1×": 0.55, "2×": 0.30, "4×": 0.30}[_P["speed"]]
_run_every = _INTERVAL if _P["playing"] else None


def _deco(f):
    if _frag is not None:
        return _frag(run_every=_run_every)(f)
    return f


@_deco
def live_console():
    S = st.session_state.sim
    P = read_params()
    while S["toasts"]:
        msg, icon = S["toasts"].pop(0)
        st.toast(msg, icon=icon)
    steps = (2 if P["speed"] == "4×" else 1) if P["playing"] else 0
    steps += S.get("pending_steps", 0)
    S["pending_steps"] = 0
    for _ in range(steps):
        step_sim(S, P)
    M = compute_metrics(S, P)
    render_strip(S, P)
    c1, c2, c3 = st.columns([2.3, 1.35, 1.5])
    render_camera(c1, S, P)
    render_feed(c2, S)
    with c3:
        render_rail(S, P)
    render_ribbon(S, M)
    nav = st.radio("Section", ["Operations", "Forecast", "Review queue", "Audit trail",
                               "Evaluation", "Safety & data"],
                   horizontal=True, key="nav", label_visibility="collapsed")
    if nav == "Operations":
        sec_ops(S, P, M)
    elif nav == "Forecast":
        sec_forecast(S, P, M)
    elif nav == "Review queue":
        sec_review(S, P, M)
    elif nav == "Audit trail":
        sec_audit(S, P, M)
    elif nav == "Evaluation":
        sec_eval(S, P, M)
    else:
        sec_safety(S, P, M)


if _frag is None:
    st.warning("Live auto-play needs a recent Streamlit (fragments). Use **Step +4s** to advance "
               "manually — everything else works.")
live_console()
st.caption(f"Smart Banking Queue Orchestration · {VERSION} · fully synthetic seeded simulation · "
           "not a real-world accuracy claim · no facial recognition · no customer identification")