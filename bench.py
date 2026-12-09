"""Virtual lab bench: a working e-nose you can poke, with no hardware.

  streamlit run bench.py

The device logic is a Python twin of firmware/src/main.cpp (same state machine, same maths, same
message format). You choose what it sniffs, break the sensors on purpose, collect datasets, train
models and see predictions. Data goes to emulator.db, separate from your real enose.db.
"""
import json
import sys
import time
from collections import deque
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import alerts as al
import explain
import features_plus
import i18n
import planner
import schedule as sched_mod
import study_tools
import session as sess_mod
from i18n import tr
import analysis
import db
from devicelink import DeviceLink
from common import (FEATURE_NAMES, SENSOR_INFO, SENSORS, extract_features, pretty_feature,
                    sensor_label)
from predictor import Predictor
from emulator import (SOURCES, STAGE_A, STAGE_B, Device, World, load_config, run_campaign,
                      run_timeline, wait_until)
from emulator.campaign import PROFILE_STUDY
from emulator import selftest
import report as rpt
from train import evaluate

STRETCH = ({"width": "stretch"} if tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)
           else {"use_container_width": True})            # the keyword changed between Streamlit versions
st.set_page_config(page_title="E-nose virtual bench", layout="wide")
ss = st.session_state
i18n.install(st)
if "pending_settings" in ss:                           # a loaded session: applied before any widget exists
    for _k, _v in ss.pop("pending_settings").items():
        ss[_k] = _v
for _k, _opts in (("lang", i18n.LANGS), ("theme", i18n.THEMES)):          # remembered in the page address
    if _k not in ss:
        ss[_k] = st.query_params.get(_k) if st.query_params.get(_k) in _opts else next(iter(_opts))
i18n.set_lang(ss.lang)
_top = st.sidebar.columns(2)
_top[0].selectbox("Language / Langue", list(i18n.LANGS), format_func=i18n.LANGS.get, key="lang")
_top[1].selectbox("Theme", list(i18n.THEMES), format_func=lambda k: i18n.THEMES[k], key="theme")
st.query_params["lang"], st.query_params["theme"] = ss.lang, ss.theme
i18n.set_lang(ss.lang)
st.markdown(i18n.theme_css(ss.theme), unsafe_allow_html=True)
if ss.lang in i18n.RTL:
    st.markdown(i18n.rtl_css(), unsafe_allow_html=True)
NICE = {s: tr(sensor_label(s)) for s in SENSORS}      # friendly names: what each sensor measures
MODEL_PATH = Path("models/emulator.joblib")
PRED_PATH = Path("models/predictor.joblib")
ICON = {"danger": "🚨", "warning": "⚠️", "info": "ℹ️"}


def render_alerts(active, empty="All clear: no anomaly or danger detected."):
    """Alert cards, most severe first."""
    if not active:
        st.success(empty, icon="✅")
    for a in active:
        text = f"**{tr(a['title'])}**  \n{tr(a['detail'])}"
        {"danger": st.error, "warning": st.warning}.get(a["level"], st.info)(text, icon=ICON[a["level"]])


def get_predictor():
    if "predictor" not in ss:
        ss.predictor = Predictor.load(PRED_PATH) if PRED_PATH.exists() else None
    return ss.predictor


def get_baseline(subject):
    """The subject's personal baseline from their post-meal runs in the database (None if too few)."""
    if not ss.get("use_baseline", True) or not subject:
        return None
    try:
        df = db.load_runs(db.connect(ss.dbpath))
        return Predictor.baseline_for(df[df["subject"] == subject])
    except Exception:
        return None


def assess_run(run):
    """Prediction + alerts for one run payload. Never raises: a broken model must not stop data collection."""
    pred = None
    P = get_predictor()
    if P is not None:
        try:
            pred = P.predict(run, get_baseline(run.get("subject")))
        except Exception:
            pred = None
    found = al.analyze_run(run, {"min_rh_jump": cfg.MIN_RH_JUMP})
    if pred is not None:
        found = al.sorted_alerts(found + P.alerts(pred, run))
    return pred, found


def payload_for(conn, rid, label):
    raw = conn.execute("SELECT curves, meta FROM runs WHERE run_id=?", (rid,)).fetchone()
    m = json.loads(raw[1]) if raw[1] else {}
    return {"run_id": rid, "label": label, "curves": json.loads(raw[0]), "temp": m.get("temp", 0.0),
            "rh_base": m.get("rh_base", 0.0), "rh_peak": m.get("rh_peak", 0.0), "meta": m}


def demo_prepare():
    runs = run_campaign({"breath_hours": 100, "clean": 8, "ethanol": 8}, seed=11, n_subjects=8, n_days=5,
                        cfg=cfg, confounder_rate=0.4)
    conn = db.connect("demo_training.db")
    conn.execute("DELETE FROM runs")
    for r in runs:
        db.save_run(conn, r)
    P = Predictor().fit(db.load_runs(conn))
    PRED_PATH.parent.mkdir(exist_ok=True)
    P.save(PRED_PATH)
    ss.predictor = P


def md_table(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
                      + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


HOW_SHAP = ("How to read this: each bar is one measurement feature. Red bars push the model towards this answer, blue bars push "
            "away from it, and the length is how strongly. The bars add up to the difference between this run and an "
            "average training run. SHAP explains what the model does, not why a body behaves this way.")


def shap_bar(df, unit):
    d = df.head(8).copy()
    d["feature"] = d["feature"].map(tr)
    d["direction"] = np.where(d["shap"] > 0, "up", "down")
    return (alt.Chart(d).mark_bar().encode(
        x=alt.X("shap:Q", title=unit), y=alt.Y("feature:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=["#d9534f", "#337ab7"]), legend=None),
        tooltip=["feature", alt.Tooltip("shap:Q", format="+.2f")]).properties(height=240))


def show_prediction(pred, found=None, where="x", run=None):
    if pred is None:
        st.info("No predictor trained yet. Collect data (Campaign tab), then train in the Models tab. "
                "Or train a small one right now:")
        if st.button("Train a quick predictor now (about 10 s)", key=f"quickpred_{where}", type="primary"):
            with st.spinner("Collecting training data and training..."):
                demo_prepare()
            st.rerun()
    else:
        a, b, c, d = st.columns(4)
        a.metric("Predicted sample", pred["label"], f"{pred['confidence']:.0%} sure", delta_color="off")
        if pred["hours_fasted"] is not None:
            lo, hi = pred["hours_band"]
            b.metric("Hours since last meal", f"{pred['hours_fasted']:.1f} h", f"likely {lo:.0f} to {hi:.0f} h",
                     delta_color="off")
        else:
            b.metric("Hours since last meal", "n/a", "needs breath runs with known fasting time", delta_color="off")
        if pred["contamination"] is not None:
            c.metric("Alcohol/acetone on breath", f"{pred['contamination']:.0%}", "chance of contamination",
                     delta_color="off")
        else:
            c.metric("Alcohol/acetone on breath", "n/a", "needs breath runs with and without mouthwash",
                     delta_color="off")
        d.metric("Reliability", tr(pred["reliability"]).upper(), "; ".join(tr(n) for n in pred["notes"]) or "no concerns",
                 delta_color="off")
        if "hours_personal" in pred:
            lo, hi = pred["hours_personal_band"]
            st.write("**" + tr("With this person's own baseline:") + "** "
                     + tr(f"{pred['hours_personal']:.1f} h since the last meal (likely {lo:.0f} to {hi:.0f} h)"))
        st.bar_chart(pd.Series(pred["proba"]), height=180)
        if pred["reasons"]:
            st.write("**" + tr("Why this answer:") + "** " + "; ".join(
                f"{tr(n)} " + tr("is") + f" {tr(d_)}" for n, d_, _ in pred["reasons"]))
        P = get_predictor()
        if run is not None and P is not None:
            with st.expander("Explain this prediction (SHAP)"):
                try:
                    cls, con = explain.explain_class(P, run, pred["label"])
                    st.markdown("**" + tr("Why") + f" {pred['label']}?**")
                    st.altair_chart(shap_bar(con, tr("push on the score (log-odds)")), **STRETCH)
                    st.write(explain.narrate_class(cls, con, T=tr))
                    if pred["hours_fasted"] is not None and P.has_hours:
                        base, ch = explain.explain_hours(P, run)
                        st.markdown("**" + tr("Why this fasting estimate?") + "**")
                        st.altair_chart(shap_bar(ch, tr("hours added or removed")), **STRETCH)
                        st.write(explain.narrate_hours(pred["hours_fasted"], base, ch, T=tr))
                    st.caption(HOW_SHAP)
                except Exception as exc:                      # an explanation must never break the page
                    st.caption(f"{exc}")
        st.caption("Sensor patterns only, not health information. A research prototype, not a diagnosis.")
    if found:
        st.subheader("Alerts for this run")
        render_alerts(found)


def sensor_table(monitor, rs, ref):
    rows = []
    for i, s_ in enumerate(SENSORS):
        mine = [a for a in monitor.active.values() if a["sensor"] == s_]
        lvl = al.worst(mine)
        rows.append({tr("Sensor"): NICE[s_], tr("Chip"): SENSOR_INFO[s_]["chip"],
                     tr("Status"): {"danger": "🚨 " + tr("danger"), "warning": "⚠️ " + tr("check"), None: "✅ ok",
                                    "info": "ℹ️ " + tr("note")}[lvl],
                     tr("Gas reading"): float(max(0.0, min(1.0, 1.0 - rs[i] / ref[i]))),
                     "Detects": tr(SENSOR_INFO[s_]["detects"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH,
                 column_config={tr("Gas reading"): st.column_config.ProgressColumn(
                     tr("Gas reading"), help="relative response 1 - Rs/R0, not ppm", min_value=0.0, max_value=1.0,
                     format="%.2f")})



# ---- session setup ------------------------------------------------------------------------------
def MONITOR_CFG(cfg):
    return {"vcc": float(cfg.VCC_SENSOR), "purge_max_s": float(cfg.PURGE_MAX_S), "min_rh_jump": float(cfg.MIN_RH_JUMP)}


def new_bench(seed=1):
    cfg = load_config()
    world = World(cfg, seed=seed)
    dev = Device(world, cfg, "emu01")
    dev.skip_warmup()
    ss.update(cfg=cfg, world=world, dev=dev, hist=deque(maxlen=3000), last_run=None, n_new=0,
              runs_session=0, monitor=al.LiveMonitor(MONITOR_CFG(cfg)), sec_ticks=0, last_pred=None,
              last_found=[], run_alert_log=[], toast_i=0)


if "dev" not in ss:
    new_bench()
    ss.setdefault("live", False)
cfg, world, dev = ss.cfg, ss.world, ss.dev

# ---- sidebar: the physical world ------------------------------------------------------------------
sb = st.sidebar
DEFAULTS = dict(src="breath_fasted", strength=1.0, leak=0.0, rh_amb=45, noise=1.0, drift=0.0, stuck_sel="none",
                stuck_kohm=10.0, hours=10.0, conf="none", conf_level=0.4, gain=1.0, aged_pct=100, weak_sel="none",
                weak_pct=100, note="", use_baseline=True)
for _k, _v in DEFAULTS.items():
    ss.setdefault(_k, _v)
SCENARIOS = {
    "Normal": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="none", noise=1.0, drift=0.0, rh_amb=45),
    "Alcohol spill": dict(src="ethanol", strength=1.5, leak=0.9, stuck_sel="none", noise=1.0, drift=0.0, rh_amb=45),
    "Hydrogen leak": dict(src="hydrogen", strength=1.0, leak=0.9, stuck_sel="none", noise=1.0, drift=0.0, rh_amb=45),
    "Ammonia in the room": dict(src="ammonia", strength=1.0, leak=0.35, stuck_sel="none", noise=1.0, drift=0.0, rh_amb=45),
    "Sensor wire cut": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="mq3", stuck_kohm=100000.0,
                            noise=1.0, drift=0.0, rh_amb=45),
    "Frozen sensor": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="mq8", stuck_kohm=30.0,
                          noise=1.0, drift=0.0, rh_amb=45),
    "Noisy power supply": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="none", noise=8.0, drift=0.0, rh_amb=45),
    "Drifting sensors": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="none", noise=1.0, drift=6.0, rh_amb=45),
    "Wet chamber": dict(src="clean", strength=1.0, leak=0.0, stuck_sel="none", noise=1.0, drift=0.0, rh_amb=92),
    "Aged sensors": dict(src="ethanol", aged_pct=40),
    "Poisoned alcohol sensor": dict(src="ethanol", weak_sel="mq3", weak_pct=15),
}
RESET = dict(leak=0.0, noise=1.0, drift=0.0, stuck_sel="none", rh_amb=45, aged_pct=100, weak_sel="none", weak_pct=100,
             strength=1.0)


def load_scenario(name):
    for k, v in {**RESET, **SCENARIOS[name]}.items():
        ss[k] = v
    if name == "Normal":
        ss.monitor.reset()


with st.sidebar.expander("Danger scenarios (test the alerts)", expanded=False):
    st.caption("One click sets up a hazard or a fault. Watch the alert banner on the Bench tab. "
               "Press Live or +60 s to let time pass.")
    for nm in SCENARIOS:
        st.button(nm, key=f"sc_{nm}", on_click=load_scenario, args=(nm,), **STRETCH)

# ---- guided demo ----------------------------------------------------------------------------------------
BASE = dict(DEFAULTS, src="breath_hours", gain=1.0, subject="S1")
DEMO = [
    ("Healthy person, just ate", dict(hours=1.0), "run",
     "A breath sample one hour after a meal. Look at the predicted sample type, the low hours-since-meal estimate "
     "and the HIGH reliability."),
    ("Same person after a 14-hour fast", dict(hours=14.0), "run",
     "The Acetone / VOC sensor rises. The predictor now estimates a long fast. This is the metabolic signal "
     "(ketones) the project is built around."),
    ("Mouthwash on the breath", dict(hours=14.0, conf="ethanol", conf_level=0.6), "run",
     "Alcohol vapour from mouthwash fools simple models. Watch the contamination score and the alert: the run is "
     "flagged so you can repeat it later."),
    ("Hydrogen leak in the room", dict(src="hydrogen", leak=0.9, strength=1.0), "wait",
     "Gas appears while the chamber should be idle. The Hydrogen sensor goes to danger within seconds, with "
     "safety advice."),
    ("A sensor wire comes loose", dict(src="clean", stuck_sel="mq3", stuck_kohm=100000.0), "wait",
     "The Alcohol sensor loses its signal. The platform names the sensor and the likely cause."),
    ("Back to normal", dict(src="clean"), "reset",
     "The device is purged and the alerts clear by themselves (the log keeps the history)."),
]


def demo_go(i):
    for k, v in {**BASE, **DEMO[i][1]}.items():
        ss[k] = v
    if i == 5:
        ss.monitor.muted.clear()
    ss.demo_todo = i


if ss.get("autoplay_next") is not None:                  # auto-play: set up the next demo step before any widget exists
    _i = ss.autoplay_next
    for _k, _v in {**BASE, **DEMO[_i][1]}.items():
        ss[_k] = _v
    ss.demo_todo, ss.autoplay_cur, ss.autoplay_next = _i, _i, None

sb.header("What the device sniffs")
sb.selectbox("Sample source", SOURCES, key="src",
             help="clean = room air; ethanol/acetone/ammonia = bottle headspace; breath_* = a person")
sb.slider("Concentration / strength", 0.2, 3.0, step=0.05, key="strength")
if ss.src == "custom":
    for i, s in enumerate(SENSORS):
        sb.slider(f"Response of {NICE[s]} at full chamber", 0.0, 1.0, 0.2, 0.01, key=f"cs{i}")
if ss.src == "breath_hours":
    sb.slider("Hours since last meal", 0.0, 16.0, step=0.5, key="hours",
              help="the acetone-like response of the breath grows with fasting time")
sb.selectbox("Breath confounder", ["none", "ethanol", "acetone"], key="conf",
             help="ethanol = mouthwash or sanitizer on the breath; acetone = nail-polish fumes")
if ss.conf != "none":
    sb.slider("Confounder level", 0.1, 1.0, step=0.05, key="conf_level")
sb.slider("Person's breath gain", 0.5, 1.5, step=0.05, key="gain",
          help="person-to-person variation of breath responses")
sb.slider("Gas leaking into the chamber", 0.0, 1.0, step=0.05, key="leak",
          help="gas of the chosen source seeping in while the pumps are off (a leak or contaminated room air)")
sb.slider("Room humidity (%)", 20, 95, key="rh_amb")
sb.slider("Room temperature (C)", 15, 40, 26, key="temp_c")

sb.header("Labels for the run")
sb.text_input("Subject code", "S1", key="subject")
sb.date_input("Day", date.today(), key="day")
sb.radio("Label", ["same as source", "custom"], key="label_mode", horizontal=True)
sb.text_input("Note for the next runs", key="note", help="saved with every run you start (for example: window open, coffee)")
sb.toggle("Use the subject's personal baseline", key="use_baseline",
          help="measure a person after a meal a few times, then predictions are made relative to their own normal")
if ss.label_mode == "custom":
    sb.text_input("Custom label", "unlabeled", key="label_text")

with sb.expander("Break things (fault injection)"):
    st.slider("Sensor noise x", 1.0, 20.0, step=0.5, key="noise")
    st.slider("Baseline drift (% per hour)", -10.0, 10.0, step=0.5, key="drift")
    st.selectbox("Dead (stuck) sensor", ["none"] + SENSORS, key="stuck_sel",
                 format_func=lambda k: "none" if k == "none" else NICE[k])
    st.number_input("Stuck resistance (kOhm)", 0.5, 100000.0, key="stuck_kohm",
                    help="a very high value (100000) behaves like a cut wire")
    st.slider("Breath pump strength", 0.2, 1.5, 1.0, 0.05, key="dose_scale",
              help="below 1 = weak or blocked pump")
    st.slider("Purge pump strength", 0.2, 1.5, 1.0, 0.05, key="purge_scale")
    st.slider("Sensor sensitivity left (%)", 10, 100, step=5, key="aged_pct", help="ageing: all four sensors respond weaker")
    st.selectbox("Poisoned (weakened) sensor", ["none"] + SENSORS, key="weak_sel",
                 format_func=lambda k: "none" if k == "none" else NICE[k])
    st.slider("Its sensitivity left (%)", 5, 100, step=5, key="weak_pct", help="for example after solvent vapour")
    st.slider("Real 5 V rail (V)", 4.4, 5.2, 4.97, 0.01, key="vcc")
    st.caption("Real load resistor of each MQ module (firmware assumes the value in config.h):")
    for i, s in enumerate(SENSORS):
        st.number_input(f"RL {NICE[s]} (kOhm)", 0.5, 100.0, float(cfg.RL_OHMS[i]) / 1000, key=f"rl{i}")

sb.header("Storage")
sb.text_input("Database file", "emulator.db", key="dbpath")
sb.checkbox("Save every run to the database", True, key="autosave")
with sb.expander("Session (save and load)"):
    st.caption("One file with your data, trained models, settings and alert log.")
    st.download_button("Save the whole session (.zip)", sess_mod.save_session(ss.dbpath, dict(ss), ss.monitor.events_csv()),
                       "enose_session.zip", "application/zip")
    _up = st.file_uploader("Load a session", type="zip", key="sess_up")
    if _up is not None and st.button("Load this session"):
        try:
            ss.pending_settings = sess_mod.load_session(_up.getvalue())
            ss.pop("predictor", None)
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
if sb.button("Reset the virtual device"):
    new_bench(seed=int(time.time()) % 10000)
    st.rerun()


def label_now():
    if ss.label_mode != "same as source":
        return ss.label_text
    if ss.src == "breath_hours":
        return "breath_fasted" if ss.hours >= 8 else "breath_fed"
    return ss.src


def apply_settings():
    w = ss.world
    w.source, w.strength = ss.src, ss.strength
    if ss.src == "custom":
        w.custom_sens = [ss[f"cs{i}"] for i in range(4)]
    w.hours_fasted = float(ss.get("hours", 8.0))
    w.confounder = None if ss.conf == "none" else ss.conf
    w.confounder_level = float(ss.get("conf_level", 0.0)) if ss.conf != "none" else 0.0
    w.subject_gain = ss.gain
    w.rh_amb, w.temp_c = float(ss.rh_amb), float(ss.temp_c)
    w.noise_mult, w.drift_pct_per_h = ss.noise, ss.drift
    w.stuck = [None] * 4
    if ss.stuck_sel != "none":
        w.stuck[SENSORS.index(ss.stuck_sel)] = ss.stuck_kohm * 1000
    w.dose_scale, w.purge_scale, w.vcc = ss.dose_scale, ss.purge_scale, ss.vcc
    w.rl_actual = [ss[f"rl{i}"] * 1000 for i in range(4)]
    w.leak_level = float(ss.leak)
    tuned = ss.get("tuned_scale") or [1.0] * 4                      # from the Study tools tab (tuned to real runs)
    w.sens_scale = [tuned[i] * ss.aged_pct / 100 * (ss.weak_pct / 100 if ss.weak_sel == s_ else 1.0)
                    for i, s_ in enumerate(SENSORS)]


apply_settings()


def store(run):
    if ss.autosave:
        db.save_run(db.connect(ss.dbpath), run)


def advance(seconds):
    """Run the device for `seconds` of simulated time, collecting history and finished runs."""
    n = int(round(seconds * 1000 / cfg.SAMPLE_MS))
    for _ in range(n):
        dev.tick()
        ss.sec_ticks += 1
        if ss.sec_ticks * cfg.SAMPLE_MS >= 1000:                 # the alert monitor looks once per second
            ss.sec_ticks = 0
            ss.monitor.update(world.t, dev.state, dev.rs, dev.ref_rs, dev.volts, dev.rh, dev.temp, dev.duty)
        ss.hist.append({"t": world.t, "state": dev.state, "rh": dev.rh,
                        **{s: dev.rs[i] for i, s in enumerate(SENSORS)}})
        for run in dev.pop_runs():
            if world.source == "breath_hours":
                run["meta"]["hours_fasted"] = world.hours_fasted
            if world.is_breath and world.confounder:
                run["meta"]["confounder"] = world.confounder
            if str(ss.note).strip():
                run["meta"]["note"] = str(ss.note).strip()
            ss.last_run = run
            ss.last_pred, ss.last_found = assess_run(run)
            for a in ss.last_found:
                ss.run_alert_log.insert(0, {"run": run["run_id"], **{k: a[k] for k in ("level", "title", "detail")}})
            ss.runs_session += 1
            ss.n_new += 1
            store(run)


def send(cmd):
    dev.handle({"cmd": cmd, "subject": ss.subject, "label": label_now(), "day": str(ss.day),
                "ts": int(time.time())})


def full_run_now():
    """Wait for READY, start, and fast-forward until the run is published."""
    before = ss.runs_session
    for _ in range(3000):
        if dev.state == "READY":
            break
        advance(1.0)
    if dev.state != "READY":
        st.warning("The device did not become READY (check pump strength and dryness).")
        return
    send("start")
    for _ in range(300):
        advance(1.0)
        if ss.runs_session > before:
            return


# ---- tabs -----------------------------------------------------------------------------------------
(tab_demo, tab_bench, tab_data, tab_train, tab_adv, tab_help) = st.tabs(
    ["Start here", "Bench", "Data and explore", "Models", "Advanced", "Help"])
with tab_adv:
    st.caption("Specialist tools. Nothing here is needed for the guided demo.")
    (tab_alerts, tab_campaign, tab_subj, tab_path, tab_study, tab_link) = st.tabs(
        ["Alerts", "Campaign", "Subjects", "Pathways", "Study tools", "Device link"])

with tab_bench:
    st.title("Electronic nose: virtual bench")
    st.caption("Research prototype emulator. Not a medical device, no diagnosis.")

    @st.fragment(run_every=1.0)
    def live_panel():
        active = ss.monitor.visible()
        render_alerts(active[:4])
        if len(active) > 4:
            st.caption(f"{len(active) - 4} more alerts: see the Alerts tab.")
        for ev in ss.monitor.events[ss.toast_i:]:
            if ev["event"] == "raised" and ev["level"] == "danger":
                st.toast(ev["title"], icon="🚨")
        ss.toast_i = len(ss.monitor.events)
        c1, c2, c3, c4 = st.columns(4)
        c1.toggle("Live", key="live", help="advance the clock automatically")
        c2.select_slider("Speed", [1, 5, 20, 60], value=20, key="speed", format_func=lambda x: f"x{x}")
        if ss.live:
            advance(ss.speed * 1.0)
        b = st.columns(7)
        if b[0].button("Start run", type="primary"):
            send("start")
        if b[1].button("Abort"):
            send("abort")
        if b[2].button("Purge"):
            send("purge")
        if b[3].button("+10 s"):
            advance(10)
        if b[4].button("+60 s"):
            advance(60)
        if b[5].button("Full run now"):
            full_run_now()
        if b[6].button("Skip warm-up"):
            dev.skip_warmup()

        left, mid, right = st.columns([2, 2, 3])
        with left:
            st.code("\n".join(dev.oled_lines()), language=None)
            st.caption("what the OLED shows")
        with mid:
            st.metric("Breath pump P1", f"ON {dev.duty[0]}/255" if dev.duty[0] else "off")
            st.metric("Purge pump P2", f"ON {dev.duty[1]}/255" if dev.duty[1] else "off")
        with right:
            st.metric("Simulated time", f"{world.t:,.0f} s")
            st.metric("Runs this session", ss.runs_session)

        with st.expander("Sensor health", expanded=bool(active)):
            sensor_table(ss.monitor, dev.rs, dev.ref_rs)
        window = st.slider("Chart window (s)", 30, 600, 120, key="window")
        h = [p for p in ss.hist if p["t"] >= world.t - window]
        if h:
            df = pd.DataFrame(h).set_index("t")
            rel = df[SENSORS].div(pd.Series(dev.ref_rs, index=SENSORS))     # one reference for the whole window
            st.line_chart(rel.rename(columns=NICE), height=260)
            st.caption("Sensor resistance relative to the clean-air value at the last READY (below 1 = gas detected).")
            st.line_chart(df[["rh"]].rename(columns={"rh": "Humidity %"}), height=140)
        else:
            st.info("Press +10 s, Live, or Full run now to see data.")
        with st.expander("Serial log"):
            st.code("\n".join(list(dev.log)[-25:]), language=None)
        if ss.n_new:
            ss.n_new = 0
            st.rerun(scope="app")

    live_panel()

    if ss.last_run:
        run = ss.last_run
        st.subheader(f"Last run: {run['run_id']}  (label {run['label']})")
        ok = run["meta"]["breath_ok"]
        st.write(f"Breath detected (humidity jump at least {cfg.MIN_RH_JUMP:g}%): **{'yes' if ok else 'no'}**")
        curves = pd.DataFrame({NICE[s]: 1 - np.array(run["curves"][s]) for s in SENSORS})
        curves.index = curves.index * cfg.SAMPLE_MS / 1000
        curves.index.name = "seconds"
        st.line_chart(curves, height=240)
        st.caption("Response = 1 - Rs/R0 (higher = stronger reaction).")
        feats = extract_features(run["curves"], run["temp"], run["rh_base"], run["rh_peak"])
        show_prediction(ss.last_pred, ss.last_found, 'bench', run)
        with st.expander("The 24 features of this run"):
            st.dataframe(pd.Series({pretty_feature(k): v for k, v in feats.items()}, name="value").to_frame())

with tab_alerts:
    st.header("Alerts: anomalies and dangers")
    st.caption("Advisory only. MQ sensors are uncalibrated and react to many gases, so levels are relative "
               "responses, not ppm. This is a lab prototype, not a gas-safety device.")

    @st.fragment(run_every=2.0)
    def alert_panel():
        active = al.sorted_alerts(ss.monitor.active.values())
        a, b, c = st.columns(3)
        a.metric("Active now", len(active))
        b.metric("Dangers raised (this session)", sum(e["event"] == "raised" and e["level"] == "danger"
                                                      for e in ss.monitor.events))
        c.metric("Warnings raised (this session)", sum(e["event"] == "raised" and e["level"] == "warning"
                                                       for e in ss.monitor.events))
        shown = ss.monitor.visible()
        render_alerts(shown, empty="All clear: no anomaly or danger detected." if not active
                      else "Everything active is muted.")
        if active:
            m1, m2 = st.columns([3, 1])
            pick = m1.multiselect("Acknowledge and mute", [a["key"] for a in shown],
                                  format_func=lambda k: ss.monitor.active[k]["title"] if k in ss.monitor.active else k,
                                  key="mute_pick")
            if m2.button("Mute selected") and pick:
                ss.monitor.mute(pick)
        if ss.monitor.muted and st.button(f"Unmute all ({len(ss.monitor.muted)})"):
            ss.monitor.unmute_all()
        st.subheader("Event log")
        ev = pd.DataFrame(ss.monitor.events[::-1])
        if ev.empty:
            st.info("Nothing yet. Try a scenario in the sidebar (Danger scenarios), then press Live.")
        else:
            ev["time (s)"] = ev["t"].round(0).astype(int)
            ev["level"] = ev["level"].map(lambda l: f"{ICON[l]} {tr(l)}")
            ev["event"] = ev["event"].map(tr)
            ev["title"], ev["detail"] = ev["title"].map(tr), ev["detail"].map(tr)
            ev = ev[["time (s)", "event", "level", "title", "detail"]].head(100)
            ev.columns = [tr(c) for c in ev.columns]
            st.dataframe(ev, hide_index=True, **STRETCH)
        if ss.monitor.events:
            st.download_button("Download the event log (CSV)", ss.monitor.events_csv(), "alert_log.csv", "text/csv")
        if ss.run_alert_log:
            st.subheader("Run alerts (per finished measurement)")
            st.dataframe(pd.DataFrame(ss.run_alert_log).head(100), hide_index=True, **STRETCH)

    alert_panel()

    with st.expander("Thresholds (what counts as a problem)"):
        th = ss.monitor.th
        t1, t2, t3 = st.columns(3)
        th["gas_warn"] = t1.slider("Gas warning at response", 0.05, 0.5, float(th["gas_warn"]), 0.01,
                                   help="1 - Rs/R0 while the chamber should be in clean air")
        th["gas_danger"] = t2.slider("Gas danger at response", 0.1, 0.9, float(th["gas_danger"]), 0.01)
        th["noise_rel"] = t3.slider("Noise limit (relative)", 0.002, 0.05, float(th["noise_rel"]), 0.001, format="%.3f")
        th["drift_pct_h"] = t1.slider("Drift limit (% per hour)", 0.5, 10.0, float(th["drift_pct_h"]), 0.5)
        th["rh_high"] = t2.slider("Humidity limit (%)", 60, 99, int(th["rh_high"]))
        th["rise_10s"] = t3.slider("Sudden rise within 10 s", 0.02, 0.4, float(th["rise_10s"]), 0.01)
        st.caption("Real sensors need real thresholds: after the burn-in, set them from your own noise and drift numbers.")

    with st.expander("What the platform watches for"):
        st.markdown(i18n.block("watch"))

    st.subheader("How good are the alerts?")
    st.write("Measured on the emulator: does clean air stay quiet, and is every hazard caught, and how fast?")
    if st.button("Run the alert performance test (about 20 s)"):
        with st.spinner("Simulating hours of clean air and every scenario..."):
            ss.perf = {"false": selftest.false_alarm_test(hours=4, seeds=(1, 2, 3)),
                       "detect": selftest.detection_test(seeds=(1, 2, 3))}
    if ss.get("perf"):
        fa = ss.perf["false"]
        st.metric("False alarms in clean air", f"{fa['alerts']} in {fa['hours']} simulated hours")
        st.dataframe(pd.DataFrame(ss.perf["detect"]), hide_index=True, **STRETCH)
        st.caption("Delay = simulated seconds from the start of the problem to the first alert. Drift is slow "
                   "by nature: it needs about 10 minutes of quiet idle time to be measured.")

    st.subheader("Check stored runs")
    st.write("Applies the run checks (and the predictor, if trained) to every run in the database.")
    if st.button("Scan the database for problem runs"):
        conn = db.connect(ss.dbpath)
        rows = conn.execute("SELECT run_id, subject, day, label, meta, curves FROM runs ORDER BY ts DESC LIMIT 1000").fetchall()
        P = get_predictor()
        found_rows = []
        for rid, subj, day, lab, meta, curves in rows:
            m = json.loads(meta) if meta else {}
            run = {"run_id": rid, "label": lab, "curves": json.loads(curves), "temp": m.get("temp", 0.0),
                   "rh_base": m.get("rh_base", 0.0), "rh_peak": m.get("rh_peak", 0.0), "meta": m}
            f = al.analyze_run(run, {"min_rh_jump": cfg.MIN_RH_JUMP})
            if P is not None:
                try:
                    f = al.sorted_alerts(f + P.alerts(P.predict(run)))
                except Exception:
                    pass
            if f:
                found_rows.append({"run": rid, "subject": subj, "day": day, "label": lab,
                                   "worst": al.worst(f), "alerts": al.summarize(f)})
        ss.scan = (len(rows), found_rows)
    if ss.get("scan"):
        n, fr = ss.scan
        st.write(f"Scanned {n} runs, **{len(fr)}** with alerts.")
        if fr:
            st.dataframe(pd.DataFrame(fr), hide_index=True, **STRETCH)
            st.caption("Runs with a 'no breath' or 'sensor' alert should be excluded before training.")

with tab_campaign:
    st.header("Automated data collection")
    st.write("Runs many measurements through the virtual device (purge, baseline, dose, measure), "
             "with different subjects, days, humidity and sensor drift, and saves them to the database.")
    presets = {
        "Stage A: gases": STAGE_A,
        "Stage B: breath": STAGE_B,
        "Patient profiles": PROFILE_STUDY,
        "Both": {**STAGE_A, **STAGE_B},
        "Pathway study: breath at 0-16 h fasting": {"breath_hours": 100},
        "Confounder study: breath with mouthwash": {"breath_fed": 40, "breath_fasted": 40},
        "Custom": {k: 10 for k in SOURCES if k != "custom"},
    }
    preset = st.radio("Preset", list(presets), horizontal=True)
    plan = {}
    cols = st.columns(3)
    for i, (lab, n) in enumerate(presets[preset].items()):
        plan[lab] = cols[i % 3].number_input(f"{lab}: runs", 0, 500, n, key=f"plan_{preset}_{lab}")
    c1, c2, c3 = st.columns(3)
    n_sub = c1.number_input("Subjects", 2, 30, 8)
    n_day = c2.number_input("Days", 1, 30, 6)
    seed = c3.number_input("Random seed", 0, 9999, 1)
    default_share = 40 if preset.startswith("Confounder") else 0
    d1, d2 = st.columns(2)
    share = d1.slider("Share of breath runs with a confounder (%)", 0, 100, default_share,
                      key=f"share_{preset}", help="traces of mouthwash or similar on the breath")
    kind = d2.selectbox("Confounder type", ["ethanol", "acetone"], key="conf_kind")
    if st.button("Run the campaign", type="primary"):
        bar = st.progress(0.0)
        if sum(plan.values()) == 0:
            st.warning("Set at least one run.")
        else:
            payloads = run_campaign({k: v for k, v in plan.items() if v}, seed=int(seed),
                                    n_subjects=int(n_sub), n_days=int(n_day), cfg=cfg,
                                    progress=lambda i, n: bar.progress(i / n),
                                    confounder_rate=share / 100, confounder=kind)
            conn = db.connect(ss.dbpath)
            for p in payloads:
                db.save_run(conn, p)
            st.success(f"{len(payloads)} runs saved to {ss.dbpath}. See the Data and explore and Models tabs.")
            st.caption(tr("Backup saved:") + f" {db.backup(ss.dbpath)}")

    st.subheader("Multi-day timelines")
    st.write("Each subject is measured three times a day (08:00, 10:00, 15:00) for several days, with meals, "
             "skipped breakfasts, coffee and mouthwash. Feeds the Subjects tab.")
    tc1, tc2, tc3 = st.columns(3)
    t_sub = tc1.number_input("Subjects ", 1, 12, 4)
    t_day = tc2.number_input("Days ", 2, 30, 7)
    t_seed = tc3.number_input("Seed ", 0, 9999, 1)
    if st.button("Run the timeline study"):
        bar2 = st.progress(0.0)
        tl = run_timeline(int(t_sub), int(t_day), seed=int(t_seed), cfg=cfg, progress=lambda i, n: bar2.progress(i / n))
        conn = db.connect(ss.dbpath)
        for p_ in tl:
            db.save_run(conn, p_)
        st.success(f"{len(tl)} runs saved to {ss.dbpath}. Open the Subjects tab.")
        st.caption(tr("Backup saved:") + f" {db.backup(ss.dbpath)}")
    st.caption("Patient profiles are hypothetical signatures (healthy, ketosis-like, fermentation-like, "
               "infection-like) chosen to overlap realistically. They are modelling assumptions, not physiology.")

with tab_data:
    st.header("Stored runs")
    runs = db.load_runs(db.connect(ss.dbpath))
    if runs.empty:
        st.info("No runs yet. Use Full run now on the Bench tab, or run a Campaign.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Runs", len(runs))
        m2.metric("Subjects", runs["subject"].nunique())
        m3.metric("Days", runs["day"].nunique())
        st.bar_chart(runs["label"].value_counts())
        st.dataframe(runs[["run_id", "subject", "day", "label", "rh_jump", "hours_fasted", "confounder"]]
                     .iloc[::-1].head(200).fillna("").astype(str))
        st.download_button("Download features as CSV", runs.drop(columns=["ts"]).to_csv(index=False),
                           file_name="runs.csv", mime="text/csv")

        st.subheader("Explore before you trust any model")
        shown = st.multiselect("Classes to show", sorted(runs["label"].unique()),
                               default=sorted(runs["label"].unique()), key="explore_classes")
        sub = runs[runs["label"].isin(shown)]
        if len(sub) >= 3:
            fp = analysis.fingerprint(sub)
            fp = fp.rename(columns=NICE)
            long = fp.reset_index().melt(id_vars="label", var_name="sensor", value_name="response")
            base = alt.Chart(long).encode(x=alt.X("sensor:N", sort=list(NICE.values()), title=None),
                                          y=alt.Y("label:N", title=None))
            top = float(long["response"].max()) or 1.0
            heat = base.mark_rect().encode(color=alt.Color("response:Q", scale=alt.Scale(scheme="blues"),
                                                           title="mean peak"))
            txt = base.mark_text().encode(text=alt.Text("response:Q", format=".2f"),
                                          color=alt.condition(alt.datum.response > top * 0.6,
                                                              alt.value("white"), alt.value("black")))
            st.altair_chart(heat + txt)
            st.caption("Smell signature of each class: mean peak response of each sensor. Classes with similar "
                       "rows will be hard to separate.")
            pc, ev = analysis.pca_projection(sub)
            by = st.radio("Colour the points by", ["label", "subject", "day", "confounder"], horizontal=True)
            st.scatter_chart(pc, x="PC1", y="PC2", color=by, height=380)
            st.caption(f"PCA of the 24 features (PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%} of the variance). "
                       "Colour by day or subject: if those separate the points as much as the label does, "
                       "drift or person-to-person differences will break your models.")
        st.subheader("Inspect one run")
        pick = st.selectbox("Run", runs["run_id"].iloc[::-1].tolist(), key="inspect_run")
        if pick:
            conn = db.connect(ss.dbpath)
            row = runs[runs["run_id"] == pick].iloc[0]
            raw = db.load_curves(conn, pick)
            m = json.loads(conn.execute("SELECT meta FROM runs WHERE run_id=?", (pick,)).fetchone()[0] or "{}")
            run = {"run_id": pick, "label": row["label"], "curves": raw, "temp": row["temp"],
                   "rh_base": row["rh_base"], "rh_peak": row["rh_peak"], "meta": m}
            cdf = pd.DataFrame({NICE[s_]: 1 - np.array(raw[s_]) for s_ in SENSORS})
            cdf.index = cdf.index / 5.0
            st.line_chart(cdf, height=220)
            pred, found = assess_run(run)
            show_prediction(pred, found, 'inspect', run)
            if not found and pred is not None:
                st.caption("No problems found with this run.")
        st.subheader("Compare two runs")
        ids = runs["run_id"].iloc[::-1].tolist()
        ca, cb = st.columns(2)
        ra = ca.selectbox("Run A", ids, key="cmp_a")
        rb = cb.selectbox("Run B", ids, index=min(1, len(ids) - 1), key="cmp_b")
        if ra and rb:
            conn = db.connect(ss.dbpath)
            A, B = db.load_curves(conn, ra), db.load_curves(conn, rb)
            n = min(len(A[SENSORS[0]]), len(B[SENSORS[0]]))
            ov = pd.DataFrame({**{f"{NICE[s_]} (A)": 1 - np.array(A[s_][:n]) for s_ in SENSORS},
                               **{f"{NICE[s_]} (B)": 1 - np.array(B[s_][:n]) for s_ in SENSORS}})
            ov.index = ov.index / 5.0
            st.line_chart(ov, height=240)
            diff = pd.DataFrame({NICE[s_]: np.array(B[s_][:n]) * -1 + np.array(A[s_][:n]) for s_ in SENSORS})
            diff.index = ov.index
            st.caption("Difference B minus A (positive = B reacted more)")
            st.line_chart(diff, height=160)
            fa, fb = (runs[runs["run_id"] == x].iloc[0] for x in (ra, rb))
            sd = runs[FEATURE_NAMES].std().replace(0, 1)
            z = ((fb[FEATURE_NAMES].astype(float) - fa[FEATURE_NAMES].astype(float)) / sd).sort_values(key=abs, ascending=False)
            tab_ = pd.DataFrame({"feature": [pretty_feature(k) for k in z.index[:6]], "A": [fa[k] for k in z.index[:6]],
                                 "B": [fb[k] for k in z.index[:6]], "difference (in typical spreads)": z.values[:6].round(2)})
            tab_["feature"] = tab_["feature"].map(tr)
            st.dataframe(tab_.round(3), hide_index=True, **STRETCH)
            pa, pb = assess_run(payload_for(conn, ra, fa["label"]))[0], assess_run(payload_for(conn, rb, fb["label"]))[0]
            if pa and pb:
                st.dataframe(pd.DataFrame({"": ["predicted sample", "confidence", "hours since last meal"],
                                           "A": [pa["label"], f"{pa['confidence']:.0%}", "" if pa["hours_fasted"] is None else f"{pa['hours_fasted']:.1f}"],
                                           "B": [pb["label"], f"{pb['confidence']:.0%}", "" if pb["hours_fasted"] is None else f"{pb['hours_fasted']:.1f}"]}),
                             hide_index=True, **STRETCH)
        with st.expander("Danger zone"):
            if st.checkbox("I want to delete every run in this database") and st.button("Delete all runs"):
                conn = db.connect(ss.dbpath)
                conn.execute("DELETE FROM runs")
                conn.commit()
                st.rerun()

with tab_subj:
    st.header("Subject dashboard")
    st.caption("One person over time: what the model predicts for each measurement, compared with what was true. "
               "Create data with Campaign, 'Multi-day timelines'.")
    all_runs = db.load_runs(db.connect(ss.dbpath))
    br = all_runs[all_runs["label"].str.startswith("breath")] if not all_runs.empty else all_runs
    if br.empty:
        st.info("No breath runs yet.")
    elif get_predictor() is None:
        st.info("Train the models first (Models tab) so the dashboard can show predictions.")
    else:
        who = st.selectbox("Subject", sorted(br["subject"].unique()), key="subj_pick")
        d = br[br["subject"] == who].sort_values("ts").copy()
        if d["clock"].notna().any():                       # timeline study present: show only timed measurements
            d = d[d["clock"].notna()]
        conn, P = db.connect(ss.dbpath), get_predictor()
        base_s = Predictor.baseline_for(br[br["subject"] == who]) if ss.get("use_baseline", True) else None
        rows = []
        for _, r in d.iterrows():
            run = payload_for(conn, r["run_id"], r["label"])
            pr = P.predict(run, base_s)
            found = al.analyze_run(run, {"min_rh_jump": cfg.MIN_RH_JUMP}) + P.alerts(pr)
            clock = r["clock"] if isinstance(r.get("clock"), str) else ""
            rows.append({"when": f"{r['day']} {clock}".strip(), "day": r["day"], "clock": clock,
                         "true hours": r["hours_fasted"], "predicted hours": pr["hours_fasted"],
                         "personal estimate": pr.get("hours_personal"), "note": r["note"] if isinstance(r.get("note"), str) else "",
                         "predicted type": pr["label"], "contamination": pr["contamination"],
                         "reliability": pr["reliability"], "events": r["events"] if isinstance(r.get("events"), str) else "",
                         "alerts": al.summarize(found) if found else "ok"})
        t = pd.DataFrame(rows)
        a, b, c, e = st.columns(4)
        a.metric("Measurements", len(t))
        if t["predicted hours"].notna().any():
            b.metric("Average predicted fast", f"{t['predicted hours'].mean():.1f} h")
            known = t.dropna(subset=["true hours", "predicted hours"])
            if len(known):
                c.metric("Average error", f"{(known['true hours'].astype(float) - known['predicted hours']).abs().mean():.1f} h")
        e.metric("Runs with alerts", int((t["alerts"] != "ok").sum()))
        if t["predicted hours"].notna().any():
            st.subheader("Hours since last meal: true vs predicted")
            cols_ = ["true hours", "predicted hours"] + (["personal estimate"] if t["personal estimate"].notna().any() else [])
            st.line_chart(t.set_index("when")[cols_].astype(float), height=260)
            known2 = t.dropna(subset=["true hours", "personal estimate"])
            if len(known2):
                eg = (known2["true hours"].astype(float) - known2["predicted hours"]).abs().mean()
                ep = (known2["true hours"].astype(float) - known2["personal estimate"].astype(float)).abs().mean()
                st.info(tr(f"For this person the generic model is off by {eg:.1f} h on average and the model with their "
                           f"personal baseline by {ep:.1f} h."))
            morning = t[t["clock"] == "08:00"].dropna(subset=["predicted hours"])
            if len(morning) >= 2:
                st.subheader("Morning ketone score by day")
                st.bar_chart(morning.set_index("day")["predicted hours"].astype(float), height=200)
                st.caption("Predicted fasting hours at 08:00 each day. It rises after skipped breakfasts. A trend, not a diagnosis. "
                           "A constant gap to the true hours is this person's own offset: models trained on many people "
                           "read some individuals high or low, which is why a personal baseline matters.")
        try:
            ind = analysis.indices(d)
            ind["day"] = d["day"].to_numpy()
            with st.expander("Fermentation and nitrogen indices by day (unvalidated)"):
                st.line_chart(ind.groupby("day")[["fermentation_index", "nitrogen_index"]].mean(), height=200)
        except ValueError:
            pass
        st.subheader("All measurements")
        st.dataframe(t.drop(columns=["day", "clock"]).round(2).fillna("").astype(str), hide_index=True, **STRETCH)
        md = (f"# Subject summary: {who}\n\n{len(t)} measurements from {t['day'].min()} to {t['day'].max()}. "
              "Emulated data. Research prototype, not a diagnosis.\n\n"
              + "| when | true hours | predicted hours | predicted type | alerts |\n| --- | --- | --- | --- | --- |\n"
              + "\n".join(f"| {r['when']} | {r['true hours']} | "
                           f"{'' if pd.isna(r['predicted hours']) else round(r['predicted hours'], 1)} | "
                           f"{r['predicted type']} | {r['alerts']} |" for r in rows))
        st.download_button("Download printable summary (HTML)", rpt.to_html(md), f"subject_{who}.html", "text/html")

GLOSSARY = [
    ("VOC", "Volatile organic compound: a gas in breath, such as acetone, that the sensors react to."),
    ("Emulated", "Produced by the simulator, not measured on a person."),
    ("Run", "One measurement cycle: clean air, breath sample, then purge."),
    ("Predictor", "The trained model that turns a run into an estimate."),
    ("Baseline", "A person's usual level, used to judge whether a new run is unusual."),
    ("Drift", "Slow change in a sensor over weeks, which makes old training data less reliable."),
    ("SHAP", "A way to show which measurements pushed the model's answer up or down."),
    ("Hours band", "The range of hours since the last meal that the model is 90% sure contains the truth."),
]


def _setup_all():
    demo_prepare()
    ss.demo_ready = True


with tab_demo:
    st.title("Start here")
    _has_model = get_predictor() is not None
    st.subheader("Getting ready")
    st.write(("✅ " if _has_model else "⬜ ") + ("A trained predictor is loaded." if _has_model
             else "No predictor yet. One click below makes practice data and trains it."))
    st.write("✅ " + "The virtual device is running (nothing to plug in)." )
    if not _has_model:
        st.button("Set everything up for me (about 30 s)", key="setup_all", type="primary",
                  on_click=_setup_all)
    st.info("New here? Press the big button, then use 'Auto-play' below. Next, try the Bench tab to change the "
            "situation yourself, and the Help tab for plain-language word meanings.")
    st.header("Guided demo")
    st.write("Six steps, about five minutes. Each button sets up a situation and runs it on the virtual device. "
             "Results appear below each step. Everything here is emulated.")
    if get_predictor() is None:
        st.warning("The demo needs a trained predictor.")
        if st.button("Prepare the demo model (about 10 s)", type="primary"):
            with st.spinner("Collecting training data and training..."):
                demo_prepare()
            st.rerun()
    else:
        ss.setdefault("demo_done", {})
        auto = ss.get("autoplay_cur") is not None
        b1, b2, _ = st.columns([1.6, 1, 1])
        b1.button("Auto-play all six steps (about 1 minute)", key="autoplay_btn", type="primary", disabled=auto,
                  on_click=lambda: ss.update(autoplay_next=0, demo_done={}))
        b2.button("Stop auto-play", key="autostop_btn", disabled=not auto,
                  on_click=lambda: ss.update(autoplay_next=None, autoplay_cur=None))
        todo = ss.pop("demo_todo", None) if "demo_todo" in ss else None
        if todo is not None:
            kind = DEMO[todo][2]
            if kind == "run":
                full_run_now()
                ss.demo_done[todo] = {"pred": ss.last_pred, "found": ss.last_found, "run": ss.last_run}
            else:
                if kind == "reset":
                    send("purge")
                advance(180 if kind == "reset" else 120)
                ss.demo_done[todo] = {"pred": None, "found": ss.monitor.visible(), "run": None}
        for i, (title, _, kind, blurb) in enumerate(DEMO):
            st.subheader(f"{i + 1}. {title}")
            st.write(blurb)
            st.button("Run this step", key=f"demo_{i}", on_click=demo_go, args=(i,), type="primary" if i not in ss.demo_done else "secondary")
            res = ss.demo_done.get(i)
            if res:
                if res["pred"] is not None or kind == "run":
                    show_prediction(res["pred"], res["found"], f"demo{i}", res.get("run"))
                else:
                    render_alerts(res["found"], empty="No active alerts.")
        st.button("Start the demo over", on_click=lambda: (ss.update(demo_done={}), load_scenario("Normal")))
        if auto and todo is not None:                           # show the result for a few seconds, then the next step
            time.sleep(4)
            nxt = ss.autoplay_cur + 1
            if nxt < len(DEMO):
                ss.autoplay_next = nxt
            else:
                ss.autoplay_cur = None
            st.rerun()

with tab_train:
    st.header("Train, compare and stress-test models")
    runs = db.load_runs(db.connect(ss.dbpath))
    runs = runs[runs["label"] != "unlabeled"] if not runs.empty else runs
    if runs.empty:
        st.info("Collect data first (Campaign tab).")
    else:
        labels = sorted(runs["label"].unique())
        chosen = st.multiselect("Classes to separate", labels, default=labels)
        folds = st.slider("Cross-validation folds", 2, 10, 5)
        if st.button("Train", type="primary"):
            try:
                out = evaluate(runs[runs["label"].isin(chosen)], folds)
            except ValueError as exc:
                st.error(str(exc))
            else:
                ss.train_out = out
                MODEL_PATH.parent.mkdir(exist_ok=True)
                joblib.dump(out["bundle"], MODEL_PATH)
                try:
                    P = Predictor().fit(runs[runs["label"].isin(chosen)])
                    P.save(PRED_PATH)
                    ss.predictor = P
                except ValueError as exc:
                    st.warning(f"Predictor not trained: {exc}")
        out = ss.get("train_out")
        if out:
            st.write(f"{out['n_runs']} runs, {out['n_subjects']} subjects, {out['folds']}-fold cross-validation "
                     f"grouped by subject.")
            st.dataframe(pd.DataFrame([{"model": r["name"], "balanced accuracy": round(r["score"], 3)}
                                       for r in out["results"]]).set_index("model"))
            st.write(f"Best: **{out['best']['name']}**. Confusion matrix (rows = true, columns = predicted):")
            st.dataframe(pd.DataFrame(out["best"]["confusion"], index=out["labels"], columns=out["labels"]))
            st.info(explain.interpret_models(out["results"], out["best"]["name"], T=tr) + " "
                    + explain.interpret_confusion(out["labels"], out["best"]["confusion"], T=tr))
            st.caption("Saved to models/emulator.joblib and models/predictor.joblib. The Bench tab now predicts "
                       "the sample type, hours since the last meal, alcohol contamination and run reliability.")
            P = get_predictor()
            if P is not None:
                sm = P.summary()
                st.write(tr(f"**Predictor** trained on {sm['runs']} runs. ")
                         + (tr(f"Hours-since-meal model: error about {sm['hours_mae']:.1f} h. ") if sm["hours_model"]
                            else tr("No hours-since-meal model (needs breath runs with known fasting time: Campaign, pathway preset). "))
                         + (tr("Contamination model trained.") if sm["contamination_model"]
                            else tr("No contamination model (needs breath runs with and without mouthwash).")))

        st.subheader("Stress tests")
        st.write("Three questions an examiner will ask: does it survive new people, new days, and mouthwash "
                 "on the breath?")
        if st.button("Run stress tests"):
            ss.stress = analysis.stress_tests(runs[runs["label"].isin(chosen)])
        stress = ss.get("stress")
        if stress:
            lk, dr, cf = stress["leakage"], stress["drift"], stress["confounder"]
            a, b, c = st.columns(3)
            with a:
                st.markdown("**New people**")
                if lk["ok"]:
                    st.metric("Split by subject", f"{lk['by_subject']:.2f}",
                              delta=f"{lk['by_subject'] - lk['random_split']:+.2f} vs random split")
                    st.caption("A random split lets the same person appear in training and test. "
                               "A big gap means the model memorises people.")
                else:
                    st.info(lk["why"])
            with b:
                st.markdown("**New days**")
                if dr["ok"]:
                    st.metric("Trained on early days, tested on later", f"{dr['score']:.2f}")
                    st.caption(f"Train {', '.join(dr['train_days'])}; test {', '.join(dr['test_days'])}. "
                               "A drop means sensor drift breaks the model: use a daily clean-air reference.")
                else:
                    st.info(dr["why"])
            with c:
                st.markdown("**Confounders**")
                if cf["ok"]:
                    st.metric(f"On {cf['n_test']} runs with {', '.join(cf['kinds'])}", f"{cf['score']:.2f}")
                    st.caption("Trained without confounders. A drop means mouthwash or alcohol fools the model: "
                               "log them and exclude those runs, or ask volunteers to avoid them.")
                    st.dataframe(pd.DataFrame(cf["confusion"], index=cf["labels"], columns=cf["labels"]))
                else:
                    st.info(cf["why"])
            for txt in explain.interpret_stress(stress, T=tr).values():
                st.info(txt)
        sub_df = runs[runs["label"].isin(chosen)]
        P = get_predictor()
        extra = []                                                   # sections added to the report
        if P is not None:
            st.subheader("What drives the model (SHAP)")
            st.caption("SHAP shares the model's score between the features. Here: the average size of each feature's "
                       "contribution over all your runs, for each class.")
            gi = explain.global_importance(P, sub_df, top=5)
            gi["feature"] = gi["feature"].map(tr)
            st.altair_chart(alt.Chart(gi).mark_bar().encode(
                x=alt.X("mean |SHAP|:Q", title=tr("average contribution")), y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("class:N", legend=None), row=alt.Row("class:N", title=None)).properties(height=110),
                **STRETCH)
            st.info(tr("Long bars are the features the model relies on most for that class. If a class relies on a "
                       "feature you cannot explain physically (for instance humidity), be suspicious of it."))
            cal = P.calibration
            if cal:
                st.subheader("Can you trust the confidence? (calibration)")
                bins = pd.DataFrame(cal["bins_cal" if cal["used"] else "bins_raw"], columns=["said", "was right", "n"])
                line = pd.DataFrame({"said": [0, 1], "was right": [0, 1]})
                st.altair_chart(alt.Chart(line).mark_line(strokeDash=[4, 4], color="gray").encode(x="said:Q", y="was right:Q")
                                + alt.Chart(bins).mark_line(point=True).encode(
                                    x=alt.X("said:Q", title=tr("confidence the model announced")),
                                    y=alt.Y("was right:Q", title=tr("share actually right"))).properties(height=240),
                                **STRETCH)
                st.info(explain.interpret_calibration(cal, T=tr) + " " + tr("The closer the line is to the dashed diagonal, the more honest the confidence."))
                extra.append(("Calibration", explain.interpret_calibration(cal)))

        st.subheader("Compare all models on every stress test")
        if st.button("Compare models"):
            with st.spinner(tr("Training every model on every test...")):
                ss.cmp_models = analysis.compare_models_stress(sub_df)
        if ss.get("cmp_models") is not None:
            cm = ss.cmp_models
            st.dataframe(cm.set_index("model").round(3), **STRETCH)
            st.info(explain.interpret_compare(cm, T=tr))
            extra.append(("Model comparison on the stress tests", md_table(cm.round(3)) + "\n\n" + explain.interpret_compare(cm)))

        st.subheader("Do richer features help?")
        if st.button("Test extra features"):
            try:
                ss.feat_test = analysis.feature_value_test(features_plus.add_extra(db.connect(ss.dbpath), sub_df))
            except ValueError as exc:
                ss.feat_test = None
                st.info(str(exc))
        if ss.get("feat_test") is not None:
            ft = ss.feat_test
            st.dataframe(ft.round(3), hide_index=True, **STRETCH)
            st.info(explain.interpret_features(ft, T=tr))
            extra.append(("Do richer features help?", md_table(ft.round(3)) + "\n\n" + explain.interpret_features(ft)))

        st.subheader("Sample-size planner")
        st.write(tr("How many volunteers do you need? This simulates studies of growing size several times and shows "
                    "how accuracy and its spread change. It takes a few minutes."))
        pc1, pc2 = st.columns(2)
        reps = pc1.slider("Repeats per size", 2, 5, 3, key="pl_reps")
        top_n = pc2.slider("Largest study (subjects)", 8, 24, 16, step=4, key="pl_top")
        if st.button("Run the planner"):
            bar = st.progress(0.0)
            sizes = tuple(sorted({3, 5, 8, top_n // 2 + 2, top_n}))
            ss.planner = planner.sample_size_study(sizes, reps=reps, seed=5, cfg=cfg,
                                                   progress=lambda k, t: bar.progress(k / t))
            bar.empty()
        if ss.get("planner") is not None:
            pdf = ss.planner
            band = pdf.assign(lo=pdf.acc_mean - pdf.acc_sd, hi=(pdf.acc_mean + pdf.acc_sd).clip(upper=1.0))
            st.altair_chart(alt.Chart(band).mark_area(opacity=0.25).encode(x="n_subjects:Q", y="lo:Q", y2="hi:Q")
                            + alt.Chart(band).mark_line(point=True).encode(
                                x=alt.X("n_subjects:Q", title=tr("number of subjects")),
                                y=alt.Y("acc_mean:Q", title=tr("accuracy on new people"), scale=alt.Scale(domain=[0, 1]))),
                            **STRETCH)
            if pdf["mae_mean"].notna().any():
                mb = pdf.assign(lo=(pdf.mae_mean - pdf.mae_sd).clip(lower=0), hi=pdf.mae_mean + pdf.mae_sd)
                st.altair_chart(alt.Chart(mb).mark_area(opacity=0.25, color="orange").encode(x="n_subjects:Q", y="lo:Q", y2="hi:Q")
                                + alt.Chart(mb).mark_line(point=True, color="orange").encode(
                                    x=alt.X("n_subjects:Q", title=tr("number of subjects")),
                                    y=alt.Y("mae_mean:Q", title=tr("fasting-time error (h)"))), **STRETCH)
            st.info(explain.interpret_planner(pdf, T=tr))
            extra.append(("Sample-size planner", md_table(pdf.round(3)) + "\n\n" + explain.interpret_planner(pdf)))
        extra.extend(ss.get("study_extra", {}).values())
        for key_, title_ in (("pers", "Personal baseline"),):
            if ss.get(key_):
                extra.append((title_, explain.interpret_personal(ss[key_])))

        try:
            ket = ss.get("ketone") or analysis.ketone_model(sub_df)
        except ValueError:
            ket = None
        notes = [f"- {r['run_id']} ({r['label']}): {r['note']}" for _, r in runs.iterrows()
                 if isinstance(r.get("note"), str) and r["note"].strip()]
        if notes:
            extra.append(("Notes written on the Bench", "\n".join(notes)))
        perf = ss.get("perf") or {}
        md = rpt.build_full_report(sub_df, ss.get("train_out"), ss.get("stress"), ket, P, ss.monitor.events,
                                   perf.get("detect"), perf.get("false"), ss.dbpath, extra_sections=extra)
        poster = rpt.poster_html(sub_df, ss.get("train_out"), ket, P, perf.get("detect"), perf.get("false"))
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download full report (printable HTML)", rpt.to_html(md), "enose_report.html", "text/html")
        d2.download_button("Download full report (Markdown)", md, "enose_report.md", "text/markdown")
        d3.download_button("Download one-page poster (print to PDF)", poster, "enose_poster.html", "text/html")

with tab_path:
    st.header("Pathway scores")
    st.write("The specification links breath to metabolism. Here the ketone score (acetone, ketone-body pathway) "
             "is learned as **hours fasted** from the breath of people with known fasting time.")
    runs = db.load_runs(db.connect(ss.dbpath))
    if runs.empty:
        st.info("Collect data first. Campaign tab, preset 'Pathway study'.")
    elif st.button("Compute pathway scores", type="primary"):
        try:
            ss.ketone = analysis.ketone_model(runs)
            ss.indices = analysis.indices(runs)
        except ValueError as exc:
            ss.ketone, ss.indices = None, None
            st.info(str(exc))
    k = ss.get("ketone")
    if k:
        a, b, c = st.columns(3)
        a.metric("R2 (by subject)", f"{k['r2']:.2f}")
        b.metric("Mean error", f"{k['mae_h']:.1f} h")
        c.metric("Runs", k["n"])
        st.scatter_chart(pd.DataFrame({"true hours fasted": k["y_true"], "predicted": k["y_pred"]}),
                         x="true hours fasted", y="predicted", height=320)
        st.info(explain.interpret_ketone(k, T=tr))
        st.caption("Each point is one run, predicted by a model that never saw that subject. "
                   "The score uses log sensor ratios, which cancel how hard the person exhaled. "
                   "On emulated data this is optimistic: the emulator's link between fasting and sensors is exact.")
        st.subheader("Personal baseline")
        st.write(tr("If each person is first measured shortly after a meal, subtracting that personal baseline can "
                    "remove their individual offset. Does it help?"))
        if st.button("Test the personal baseline"):
            try:
                ss.pers = analysis.personal_baseline_test(runs)
            except ValueError as exc:
                ss.pers = None
                st.info(str(exc))
        pt = ss.get("pers")
        if pt:
            c1, c2 = st.columns(2)
            c1.metric("Error without baseline", f"{pt['mae_generic']:.2f} h")
            c2.metric("Error with baseline", f"{pt['mae_personal']:.2f} h", delta=f"{pt['mae_personal'] - pt['mae_generic']:+.2f} h",
                      delta_color="inverse")
            pdat = pd.DataFrame({"true hours": pt["y_true"], "without baseline": pt["generic"], "with baseline": pt["personal"]})
            st.altair_chart(alt.Chart(pdat.melt("true hours", var_name="model", value_name="estimate")).mark_circle(opacity=0.6).encode(
                x=alt.X("true hours:Q"), y=alt.Y("estimate:Q"), color="model:N"), **STRETCH)
            st.info(explain.interpret_personal(pt, T=tr))
        idx = ss.get("indices")
        if idx is not None:
            with st.expander("Fermentation and nitrogen indices (unvalidated)"):
                st.dataframe(idx.groupby("label")[["fermentation_index", "nitrogen_index"]].mean().round(2))
                st.caption("Z-scores of MQ-8 plus MQ-3 (gut fermentation) and MQ-135 (protein turnover). "
                           "No ground truth exists for these in this project (it would need e.g. a breath "
                           "hydrogen test), so they are hypotheses to look at, not results.")

with tab_study:
    st.header("Study tools")
    st.write("Tools for the real study: do the results meet the targets of the specification, which sensors are needed, "
             "how far to trust the hours band, what drift does, how to tune the simulator to real runs, and the volunteer sessions. "
             "On emulated data these are rehearsals; on real runs the same buttons give real numbers.")
    ss.setdefault("study_extra", {})
    s_runs = db.load_runs(db.connect(ss.dbpath))
    STATUS = {"pass": "pass", "fail": "fail", "not measured": "not measured"}

    # ---- 1. criteria
    st.subheader("Success criteria (specification)")
    st.write("Repeatability under 10% and at least 75% balanced accuracy for fed vs fasted breath, on people the model has not seen.")
    r1, r2 = st.columns([1, 2])
    n_rep = r1.slider("Repeats of the same sample", 5, 30, 12, key="st_rep")
    if r2.button("Run the repeatability test (about 10 s)"):
        ss.repeat = study_tools.repeatability_study(n_rep, seed=3)
    if s_runs.empty:
        st.info("Collect data first. Campaign tab.")
    else:
        sc = study_tools.criteria_scorecard(s_runs, ss.get("repeat"))
        view = pd.DataFrame({tr("criterion"): sc["criterion"].map(tr), tr("target"): sc["target"].map(tr),
                             tr("measured"): sc["measured"].map(tr), tr("status"): sc["status"].map(tr),
                             tr("note"): sc["note"].map(tr)})
        st.dataframe(view, hide_index=True, **STRETCH)
        if ss.get("repeat"):
            st.info(study_tools.interpret_repeat(ss.repeat, T=tr))
            st.caption(tr("Spread of each sensor over the repeats (percent):"))
            rt = ss.repeat["table"].dropna()
            st.altair_chart(alt.Chart(rt).mark_bar().encode(
                x=alt.X("cv_pct:Q", title=tr("spread (%)")), y=alt.Y("sensor:N", title=None), row=alt.Row("feature:N", title=None),
                color=alt.value("#c0504d")).properties(height=70), **STRETCH)
        st.info(tr("Green on emulated data proves only that the pipeline works. The same table filled with real runs is the result of the project."))
        ss.study_extra["criteria"] = ("Success criteria", md_table(sc.round(3)))

        # ---- 2. ablation
        st.subheader("What does each sensor add?")
        st.write("Accuracy with one sensor removed, and with each sensor alone. Useful for the budget: is the MQ-138 or another part really needed?")
        if st.button("Test the sensors one by one"):
            try:
                ss.ablation = study_tools.sensor_ablation(s_runs)
            except ValueError as exc:
                ss.ablation = None
                st.info(tr(str(exc)))
        ab = ss.get("ablation")
        if ab is not None:
            show = ab[["sensors used", "n_features", "gas identification", "fed vs fasted"]].copy()
            show["sensors used"] = show["sensors used"].map(lambda x: tr(x))
            show.columns = [tr(c) for c in show.columns]
            st.dataframe(show.round(3), hide_index=True, **STRETCH)
            long = ab.melt(id_vars=["sensors used"], value_vars=["gas identification", "fed vs fasted"], var_name="task", value_name="accuracy").dropna()
            long["sensors used"] = long["sensors used"].map(tr)
            long["task"] = long["task"].map(tr)
            st.altair_chart(alt.Chart(long).mark_bar().encode(
                y=alt.Y("sensors used:N", sort=None, title=None), x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1]), title=tr("balanced accuracy")),
                color="task:N", yOffset="task:N"), **STRETCH)
            st.info(study_tools.interpret_ablation(ab, T=tr))
            ss.study_extra["ablation"] = ("What does each sensor add?", md_table(ab.round(3)) + "\n\n" + study_tools.interpret_ablation(ab))

        # ---- 3. interval coverage
        st.subheader("How far to trust the hours band")
        st.write("The band around the fasting-hours estimate is built so that it holds the truth 9 times in 10. This checks it on people the model has not seen.")
        if st.button("Check the hours band"):
            try:
                ss.interval = study_tools.interval_coverage(s_runs)
            except ValueError as exc:
                ss.interval = None
                st.info(tr(str(exc)))
        iv = ss.get("interval")
        if iv:
            i1, i2, i3 = st.columns(3)
            i1.metric(tr("Covered"), f"{iv['coverage']:.0%}", help=tr("share of new people whose true hours fell inside the band"))
            i2.metric(tr("Promised"), f"{iv['target']:.0%}")
            i3.metric(tr("Band width"), f"{iv['mean_width_h']:.1f} h")
            st.info(study_tools.interpret_interval(iv, T=tr))
            ss.study_extra["interval"] = ("How far to trust the hours band", study_tools.interpret_interval(iv))

        # ---- 4. drift
        st.subheader("Drift: is today like the first day?")
        st.write("Compares the clean-air runs of each day with the first day, and tests whether retraining during the study would help.")
        if st.button("Check drift and retraining"):
            for key_, fn_ in (("drift_rep", study_tools.drift_report), ("retrain_rep", study_tools.retrain_simulation)):
                try:
                    ss[key_] = fn_(s_runs)
                except ValueError as exc:
                    ss[key_] = None
                    st.info(tr(str(exc)))
        dr, rt2 = ss.get("drift_rep"), ss.get("retrain_rep")
        if dr is not None:
            d2 = dr[["day", "runs", "worst z", "flag"]].copy()
            d2.columns = [tr(c) for c in d2.columns]
            st.dataframe(d2.round(2), hide_index=True, **STRETCH)
            st.info(study_tools.interpret_drift(dr, T=tr))
            ss.study_extra["drift"] = ("Drift", study_tools.interpret_drift(dr))
        if rt2 is not None:
            m = rt2.melt("day", value_vars=["never retrained", "retrained daily"], var_name="model", value_name="accuracy")
            m["model"] = m["model"].map(tr)
            st.altair_chart(alt.Chart(m).mark_line(point=True).encode(
                x=alt.X("day:N", title=tr("day")), y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1.02]), title=tr("accuracy on that day")),
                color="model:N"), **STRETCH)
            st.info(study_tools.interpret_retrain(rt2, T=tr))

    # ---- 5. tuning
    st.subheader("Tune the simulator to real runs")
    st.write("Put the first real runs in the database (sidebar). The tool adjusts the simulated sensitivity of each sensor until the simulated peaks match the real ones. "
             "Noise, timing and drift are not tuned: compare the curves by eye afterwards.")
    t1, t2, t3 = st.columns(3)
    if t1.button("Tune to the runs in this database"):
        try:
            with st.spinner(tr("Tuning...")):
                ss.tuning = study_tools.tune_emulator(s_runs)
        except ValueError as exc:
            ss.tuning = None
            st.info(tr(str(exc)))
    tu = ss.get("tuning")
    if tu:
        st.dataframe(pd.DataFrame({tr("sensor"): [NICE[x] for x in SENSORS], tr("sensitivity scale"): tu["scales"]}).round(2),
                     hide_index=True, **STRETCH)
        tt = tu["table"].copy()
        tt.columns = [tr(c) for c in tt.columns]
        tt[tr("sensor")] = tt[tr("sensor")].map(lambda x: NICE.get(x, x))
        with st.expander(tr("Real and simulated peaks, before and after")):
            st.dataframe(tt.round(3), hide_index=True, **STRETCH)
        st.info(study_tools.interpret_tuning(tu, T=tr))
        t2.button("Apply to the bench", on_click=lambda: ss.update(tuned_scale=tu["scales"]))
    if ss.get("tuned_scale"):
        st.caption(tr("The bench currently uses tuned sensitivities:") + " " + ", ".join(f"{NICE[x]} {v:.2f}" for x, v in zip(SENSORS, ss.tuned_scale)))
        t3.button("Remove the tuning", on_click=lambda: ss.update(tuned_scale=None))

    # ---- 6. sessions
    st.subheader("Volunteer sessions")
    st.write("A randomised, balanced schedule (each person has as many normal days as skipped-breakfast days), a printable session log for the lab notes, "
             "and DRAFT information sheet and consent form. The drafts must be approved by the supervisor and the ethics committee before any use.")
    v1, v2, v3, v4 = st.columns(4)
    nv = v1.number_input("Volunteers", 2, 30, 6, key="sv_n")
    nd = v2.number_input("Days", 2, 14, 6, key="sv_d")
    sd = v3.date_input("First day", date(2026, 12, 7), key="sv_start")
    mp = v4.number_input("Max people in the room at once", 1, 6, 2, key="sv_max")
    sched = sched_mod.make_schedule(int(nv), int(nd), sd.isoformat(), max_per_slot=int(mp), seed=1)
    problems = sched_mod.check_schedule(sched, int(mp))
    st.dataframe(sched.rename(columns={c: tr(c) for c in sched.columns}).assign(**{tr("day type"): sched["day type"].map(tr),
                 tr("instructions"): sched["instructions"].map(tr)}), hide_index=True, height=260, **STRETCH)
    st.caption(tr("Schedule checked: balanced days, nobody twice, room not over-full.") if not problems else "; ".join(problems))
    w1, w2, w3 = st.columns(3)
    w1.download_button("Download the schedule (CSV)", sched.to_csv(index=False), "session_schedule.csv", "text/csv")
    w2.download_button("Download the printable session log (CSV)", sched_mod.session_log_csv(sched), "session_log.csv", "text/csv")
    doc_lang = w3.selectbox("Language of the draft documents", ["en", "fr", "ar"], format_func=lambda c: i18n.LANGS[c], key="doc_lang")
    st.download_button("Download the DRAFT information sheet and consent form", sched_mod.consent_documents(doc_lang),
                       f"consent_draft_{doc_lang}.md", "text/markdown")
    with st.expander(tr("Preview of the draft")):
        st.markdown(sched_mod.consent_documents(doc_lang))

with tab_link:
    st.header("Real device link")
    st.write("Connect to the real ESP32, or to `python -m emulator.mqtt_device`, through your MQTT broker. "
             "Start labelled runs from here and save every incoming run. Labels come from the sidebar.")
    l1, l2, l3, l4 = st.columns(4)
    l1.text_input("Broker host", "localhost", key="lk_host")
    l2.number_input("Port", 1, 65535, 1883, key="lk_port")
    l3.text_input("Device id", "enose01", key="lk_dev")
    l4.text_input("Save incoming runs to", "enose.db", key="lk_db")
    bc, bd = st.columns(2)
    if bc.button("Connect"):
        try:
            if ss.get("link"):
                ss.link.close()
            ss.link = DeviceLink(ss.lk_host, int(ss.lk_port), ss.lk_dev)
            ss.link_runs, ss.link_state = [], None
            ss.link_monitor = al.LiveMonitor(MONITOR_CFG(cfg))
            ss.link_raw = None
        except OSError as exc:
            ss.link = None
            st.error(f"Could not reach the broker at {ss.lk_host}:{ss.lk_port} ({exc}). Is Mosquitto running?")
    if bd.button("Disconnect") and ss.get("link"):
        ss.link.close()
        ss.link = None

    @st.fragment(run_every=1.0)
    def link_panel():
        link = ss.get("link")
        if link is None:
            st.info("Not connected.")
            return
        for kind, payload, ts in link.drain():
            if kind == "state":
                ss.link_state = payload
                ss.link_seen = ts
            elif kind == "raw":
                ss.link_raw = payload
                ss.link_monitor.update(payload["t"], payload["state"], payload["rs"], payload["ref"],
                                       payload.get("volts"), payload.get("rh"), payload.get("temp"))
            else:
                db.save_run(db.connect(ss.lk_db), payload)
                pred, found = assess_run(payload)
                ss.link_last = (payload, pred, found)
                ss.link_runs.insert(0, {"run_id": payload.get("run_id"), "label": payload.get("label"),
                                        "subject": payload.get("subject"),
                                        "breath_ok": str(payload.get("meta", {}).get("breath_ok")),
                                        "predicted": pred["label"] if pred else "",
                                        "hours": f"{pred['hours_fasted']:.1f}" if pred and pred["hours_fasted"] is not None else "",
                                        "alerts": al.summarize(found)})
        st_ = ss.get("link_state") or {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Broker", "connected" if link.connected else "waiting")
        m2.metric("Device state", st_.get("state", "no message yet"))
        m3.metric("Last heard", f"{time.time() - ss.link_seen:.0f} s ago" if ss.get("link_seen") else "never")
        m4.metric("Runs received", len(ss.link_runs))
        mon = ss.get("link_monitor")
        if mon is not None:
            render_alerts(al.sorted_alerts(mon.active.values())[:4],
                          empty="No anomaly detected in the live readings." if ss.get("link_raw") else
                          "Waiting for live readings (the device sends them once per second).")
            if ss.get("link_raw"):
                with st.expander("Sensor health (live)"):
                    sensor_table(mon, ss.link_raw["rs"], ss.link_raw["ref"])
        b = st.columns(3)
        fields = {"subject": ss.subject, "label": label_now()}
        if b[0].button("Start run on the device", type="primary", key="lk_start"):
            st.write("sent", link.send("start", **fields))
        if b[1].button("Abort", key="lk_abort"):
            link.send("abort")
        if b[2].button("Purge", key="lk_purge"):
            link.send("purge")
        if ss.get("link_last"):
            _, lp, lf = ss.link_last
            st.subheader("Last received run")
            show_prediction(lp, lf, 'link', ss.link_last[0])
        if ss.link_runs:
            st.dataframe(pd.DataFrame(ss.link_runs).head(20))
            st.caption(f"Saved to {ss.lk_db}. Analyse them in the other tabs by setting the database file in the sidebar.")

    link_panel()

with tab_help:
    st.header("What each sensor measures")
    st.dataframe(pd.DataFrame([{"Name in the app": v["name"], "Chip": v["chip"], "Reacts to": v["detects"]}
                               for v in SENSOR_INFO.values()]), hide_index=True, **STRETCH)
    st.caption("The chips are cross-sensitive: every one reacts a little to every gas. That is why the model "
               "looks at the pattern of all four, not at one sensor.")
    st.header("Words used here")
    for _w, _d in GLOSSARY:
        st.markdown(f"**{tr(_w)}**: {tr(_d)}")
    st.header("How this maps to the real hardware")
    st.markdown(i18n.block("help"))
