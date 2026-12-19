"""Agentic FacilityOps AI Platform - Liquid Glass Dashboard (Milestones 1 & 2).
Run: python -m streamlit run app.py"""
import html
import json
import os
import sqlite3
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Also load Streamlit Cloud secrets into os.environ when deployed
try:
    for _sk in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_MODEL"):
        if _sk in st.secrets and _sk not in os.environ:
            os.environ[_sk] = str(st.secrets[_sk])
except Exception:
    pass
import analytics as A
import cost_intelligence as CI
import maintenance as M
import occupancy_security as OS
from agent import EnergyAgent, get_key, offline_briefing
from cost_agent import (
    CostOptimizationAgent,
    FacilityOrchestratorAgent,
    offline_cost_briefing,
    offline_orchestrator_briefing,
)
from cost_data import load_cost_reports
from detector import detect, evaluate
from generate_data import load_energy
from maintenance_agent import MaintenanceAgent, offline_maintenance_briefing
from maintenance_data import (
    add_alert,
    add_maintenance_record,
    load_alerts,
    load_asset_telemetry,
    load_assets,
    load_maintenance_records,
)
from occupancy_security_agents import (
    OccupancyAgent,
    SecurityAgent,
    offline_occupancy_briefing,
    offline_security_briefing,
)
from occupancy_security_data import (
    add_security_alert,
    load_occupancy,
    load_security_events,
)

st.set_page_config(
    page_title="Agentic FacilityOps AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- LIQUID GLASS DESIGN SYSTEM ----------------
LIQUID_GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --glass-bg: rgba(255, 255, 255, 0.055);
    --glass-bg-hover: rgba(255, 255, 255, 0.085);
    --glass-border: rgba(255, 255, 255, 0.14);
    --glass-highlight: rgba(255, 255, 255, 0.22);
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --accent-cyan: #38BDF8;
    --accent-teal: #2DD4BF;
    --accent-amber: #FBBF24;
    --accent-rose: #FB7185;
    --accent-violet: #A78BFA;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

/* Deep ambient mesh canvas */
.stApp {
    background:
        radial-gradient(circle at 12% 15%, rgba(56, 189, 248, 0.18) 0%, transparent 38%),
        radial-gradient(circle at 88% 18%, rgba(167, 139, 250, 0.16) 0%, transparent 40%),
        radial-gradient(circle at 50% 85%, rgba(45, 212, 191, 0.12) 0%, transparent 45%),
        linear-gradient(145deg, #060913 0%, #0B1221 50%, #091526 100%);
    background-attachment: fixed;
}

/* Hide default Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}

/* 3-line hamburger menu icon for sidebar toggle (hide all default arrow SVGs/Material icons) */
[data-testid="stSidebarCollapseButton"] button > *,
[data-testid="collapsedControl"] button > *,
[data-testid="stExpandSidebarButton"] > *,
[data-testid="stExpandSidebarButton"] button > * {
    display: none !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button {
    width: 38px !important;
    height: 38px !important;
    border-radius: 12px !important;
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 0 !important;
    color: transparent !important;
}
[data-testid="stSidebarCollapseButton"] button::after,
[data-testid="collapsedControl"] button::after,
[data-testid="stExpandSidebarButton"]::after {
    content: "";
    display: block;
    width: 16px;
    height: 2px;
    background: #E2E8F0;
    border-radius: 2px;
    box-shadow: 0 5px 0 #E2E8F0, 0 -5px 0 #E2E8F0;
}

/* Chat messages & input */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(18px) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 18px !important;
    padding: 0.9rem 1.1rem !important;
    margin-bottom: 0.65rem !important;
}
[data-testid="stChatInput"] > div {
    background: rgba(15, 23, 42, 0.78) !important;
    backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 18px !important;
}

/* Frosted glass sidebar */
section[data-testid="stSidebar"] {
    background: rgba(10, 17, 32, 0.62) !important;
    backdrop-filter: blur(24px) saturate(160%);
    -webkit-backdrop-filter: blur(24px) saturate(160%);
    border-right: 1px solid var(--glass-border);
}

/* Glass container cards (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--glass-bg) !important;
    backdrop-filter: blur(22px) saturate(170%);
    -webkit-backdrop-filter: blur(22px) saturate(170%);
    border: 1px solid var(--glass-border) !important;
    border-radius: 22px !important;
    box-shadow:
        0 12px 36px rgba(0, 0, 0, 0.35),
        inset 0 1px 0 var(--glass-highlight) !important;
    padding: 1.15rem 1.25rem !important;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(255, 255, 255, 0.24) !important;
}

/* Hero Banner */
.hero-glass {
    background: linear-gradient(135deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0.03) 100%);
    backdrop-filter: blur(24px) saturate(180%);
    -webkit-backdrop-filter: blur(24px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 26px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.25);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 55%, #99F6E4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-sub {
    color: var(--text-secondary);
    font-size: 0.92rem;
    margin-top: 0.25rem;
}
.pill-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.45rem 0.95rem;
    border-radius: 999px;
    background: rgba(45, 212, 191, 0.14);
    border: 1px solid rgba(45, 212, 191, 0.35);
    color: #5EEAD4;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.pill-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #2DD4BF;
    box-shadow: 0 0 10px #2DD4BF;
}

/* Liquid Glass KPI Cards */
.kpi-card {
    background: linear-gradient(160deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0.03) 100%);
    backdrop-filter: blur(20px) saturate(165%);
    -webkit-backdrop-filter: blur(20px) saturate(165%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 20px;
    padding: 1rem 1.05rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.22);
    position: relative;
    overflow: hidden;
    height: 100%;
    min-height: 126px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--kpi-accent, linear-gradient(90deg, #38BDF8, #2DD4BF));
    opacity: 0.9;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.4rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value {
    font-size: clamp(1.1rem, 1.45vw, 1.48rem);
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    line-height: 1.15;
    white-space: nowrap;
}
.kpi-delta {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    width: fit-content;
    max-width: 100%;
    margin-top: 0.5rem;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    font-size: 0.66rem;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.delta-good { background: rgba(45, 212, 191, 0.15); color: #5EEAD4; border: 1px solid rgba(45, 212, 191, 0.28); }
.delta-warn { background: rgba(251, 191, 36, 0.15); color: #FCD34D; border: 1px solid rgba(251, 191, 36, 0.28); }
.delta-bad  { background: rgba(251, 113, 133, 0.15); color: #FDA4AF; border: 1px solid rgba(251, 113, 133, 0.28); }
.delta-info { background: rgba(56, 189, 248, 0.15); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.28); }

/* Section titles inside cards */
.card-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0 0 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Liquid Glass Recommendation Cards */
.rec-card {
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-left: 4px solid var(--rec-color, #38BDF8);
    border-radius: 16px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.65rem;
    backdrop-filter: blur(14px);
}
.rec-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.3rem;
}
.rec-cat { font-weight: 600; font-size: 0.92rem; color: #F8FAFC; }
.rec-pill {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: rgba(255,255,255,0.08);
    color: var(--rec-color, #38BDF8);
}
.rec-body { font-size: 0.85rem; color: #CBD5E1; line-height: 1.45; }
.rec-action { font-size: 0.82rem; color: #94A3B8; margin-top: 0.25rem; }

/* Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(255, 255, 255, 0.045);
    padding: 0.4rem;
    border-radius: 999px !important;
    border: 1px solid var(--glass-border);
    backdrop-filter: blur(16px);
    width: fit-content;
    margin-bottom: 1.25rem;
    overflow: hidden !important;
}
.stTabs [data-baseweb="tab"],
.stTabs [data-baseweb="tab"] > div {
    border-radius: 999px !important;
    overflow: hidden !important;
    outline: none !important;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.5rem 1.35rem !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #F8FAFC !important;
    border-radius: 999px !important;
}
.stTabs [data-baseweb="tab"]:focus,
.stTabs [data-baseweb="tab"]:focus-visible,
.stTabs [data-baseweb="tab"]:active {
    outline: none !important;
    border-radius: 999px !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.42) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(45, 212, 191, 0.24)) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    box-shadow: 0 4px 16px rgba(56, 189, 248, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(45, 212, 191, 0.25)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(125, 211, 252, 0.4) !important;
    border-radius: 16px !important;
    padding: 0.5rem 1.25rem !important;
    font-weight: 600 !important;
    backdrop-filter: blur(12px);
    box-shadow: 0 6px 20px rgba(56, 189, 248, 0.18), inset 0 1px 0 rgba(255,255,255,0.25);
    transition: all 0.2s ease !important;
    outline: none !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    border-color: rgba(125, 211, 252, 0.75) !important;
    box-shadow: 0 8px 24px rgba(56, 189, 248, 0.3) !important;
}
.stButton > button:focus,
.stButton > button:focus-visible {
    outline: none !important;
    border-radius: 16px !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.5) !important;
}

/* Inputs, Selectboxes, Dropdown Popovers, Expanders, Dataframes */
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"],
div[data-baseweb="textarea"] > div {
    background: rgba(15, 23, 42, 0.65) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 16px !important;
    color: #F8FAFC !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: rgba(125, 211, 252, 0.4) !important;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
    border-color: rgba(56, 189, 248, 0.65) !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25) !important;
}
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"] {
    background: rgba(11, 18, 33, 0.9) !important;
    backdrop-filter: blur(24px) saturate(170%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(170%) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 18px !important;
    overflow: hidden !important;
    padding: 0.35rem !important;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5) !important;
}
li[role="option"] {
    border-radius: 12px !important;
    margin: 2px 0 !important;
    transition: background 0.15s ease !important;
}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background: rgba(56, 189, 248, 0.2) !important;
    border-radius: 12px !important;
}
.stNumberInput button {
    border-radius: 12px !important;
}
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 18px !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] summary {
    border-radius: 18px !important;
}
[data-testid="stDataFrame"] {
    border-radius: 16px !important;
    overflow: visible !important;
}
[data-testid="stDataFrameResizable"] {
    border-radius: 16px !important;
    overflow: hidden !important;
}
/* Ensure chart/table toolbar is never clipped and floats cleanly above the element */
[data-testid="stElementContainer"],
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stVerticalBlockBorderWrapper"] {
    overflow: visible !important;
}
[data-testid="stElementToolbar"] {
    top: -2.15rem !important;
    right: 0.25rem !important;
    z-index: 50 !important;
}
[data-testid="stElementToolbar"] button,
[data-testid="stElementToolbar"] svg {
    color: #E2E8F0 !important;
    fill: #E2E8F0 !important;
}

/* Sidebar Brand & Agent Panel */
.sidebar-brand {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14) 0%, rgba(45, 212, 191, 0.08) 100%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 20px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.22);
}
.sidebar-brand-title {
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 60%, #99F6E4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.sidebar-brand-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
}
.agent-reply {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 16px;
    padding: 0.85rem 1rem;
    font-size: 0.84rem;
    color: #E2E8F0;
    line-height: 1.5;
    margin-top: 0.65rem;
    white-space: pre-wrap;
    max-height: 320px;
    overflow-y: auto;
}
</style>
"""
st.markdown(LIQUID_GLASS_CSS, unsafe_allow_html=True)


# ---------------- UI HELPERS ----------------
def render_kpi(col, label, value, delta=None, delta_kind="info", accent="linear-gradient(90deg, #38BDF8, #2DD4BF)"):
    delta_html = f'<span class="kpi-delta delta-{delta_kind}">{html.escape(str(delta))}</span>' if delta else ""
    col.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation(r):
    colors = {"High": "#FB7185", "Medium": "#FBBF24", "Low": "#38BDF8"}
    c = colors.get(r["priority"], "#38BDF8")
    st.markdown(
        f"""
        <div class="rec-card" style="--rec-color: {c};">
            <div class="rec-header">
                <span class="rec-cat">{html.escape(str(r['category']))}</span>
                <span class="rec-pill">{html.escape(str(r['priority']))} Priority</span>
            </div>
            <div class="rec-body">{html.escape(str(r['finding']))}</div>
            <div class="rec-action">Action: {html.escape(str(r['action']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_altair(chart, height=300):
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(148, 163, 184, 0.12)",
            domainColor="rgba(148, 163, 184, 0.2)",
            tickColor="rgba(148, 163, 184, 0.2)",
            labelColor="#94A3B8",
            titleColor="#CBD5E1",
            labelFont="Inter",
            titleFont="Inter",
        )
        .configure_legend(labelColor="#CBD5E1", titleColor="#E2E8F0")
    )


# ---------------- DATA CACHING ----------------
@st.cache_data
def get_energy_data(contamination):
    return detect(load_energy(), contamination)


@st.cache_data
def get_maintenance_data(contamination):
    assets = load_assets()
    telem = load_asset_telemetry()
    return M.score_assets(assets, telem, contamination=contamination)


# ---------------- HERO & SIDEBAR ----------------
st.markdown(
    """
    <div class="hero-glass">
        <div>
            <h1 class="hero-title">Agentic FacilityOps AI Platform</h1>
            <div class="hero-sub">Autonomous Energy &amp; Predictive Maintenance Intelligence</div>
        </div>
        <div class="pill-badge">
            <span class="pill-dot"></span>
            LIVE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

_CHAT_DB = Path(__file__).parent / "data" / "facility.db"


def _ensure_chat_table():
    _CHAT_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(_CHAT_DB)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    con.close()
    if not {"facilities", "energy_usage", "energy_labels"}.issubset(tables):
        from generate_data import generate_and_save
        generate_and_save(_CHAT_DB)
    con = sqlite3.connect(_CHAT_DB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS agent_chats ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, agent_key TEXT, role TEXT, content TEXT, steps_json TEXT)"
    )
    con.commit()
    con.close()


def _load_chat(agent_key):
    _ensure_chat_table()
    con = sqlite3.connect(_CHAT_DB)
    rows = con.execute(
        "SELECT role, content, steps_json FROM agent_chats WHERE agent_key = ? ORDER BY id",
        (agent_key,),
    ).fetchall()
    con.close()
    return [{"role": r, "content": c, "steps": json.loads(s or "[]")} for r, c, s in rows]


def _save_chat_msg(agent_key, role, content, steps=None):
    _ensure_chat_table()
    con = sqlite3.connect(_CHAT_DB)
    con.execute(
        "INSERT INTO agent_chats (agent_key, role, content, steps_json) VALUES (?, ?, ?, ?)",
        (agent_key, role, content, json.dumps(steps or [])),
    )
    con.commit()
    con.close()


def _clear_chat(agent_key):
    _ensure_chat_table()
    con = sqlite3.connect(_CHAT_DB)
    con.execute("DELETE FROM agent_chats WHERE agent_key = ?", (agent_key,))
    con.commit()
    con.close()


if "active_view" not in st.session_state:
    st.session_state.active_view = "dashboard"
for _ck in ("energy_chat", "maint_chat", "occ_chat", "sec_chat", "cost_chat", "orch_chat"):
    if _ck not in st.session_state:
        st.session_state[_ck] = _load_chat(_ck)

with st.sidebar:
    with st.container(border=True):
        st.markdown(
            """
            <div style="margin-bottom: 0.65rem;">
                <div class="sidebar-brand-title">⚡ FacilityOps AI</div>
                <div class="sidebar-brand-sub">Autonomous Operations &amp; Agent Hub</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("⚙️ Tariff Settings", expanded=False):
            days = st.slider("Energy look-back window (days)", 7, 90, 30)
            tariff = st.number_input("Utility tariff (₹ per kWh)", value=A.TARIFF, step=0.01)
            contamination = st.slider("Expected anomaly share", 0.01, 0.10, 0.05, 0.01)

full = get_energy_data(contamination)
d = full[full.timestamp >= full.timestamp.max() - pd.Timedelta(days=days)]
health_df, telem_flagged = get_maintenance_data(contamination)
maint_df = load_maintenance_records()
alerts_df = load_alerts()
occ_df = load_occupancy()
sec_df = load_security_events()
cost_df = load_cost_reports()

with st.sidebar:
    with st.container(border=True):
        st.markdown('<div class="card-title">🤖 Agents</div>', unsafe_allow_html=True)
        if st.button("⚡ Energy Agent", use_container_width=True, key="nav_energy_agent"):
            st.session_state.active_view = "energy_agent"
            st.rerun()
        if st.button("🛠️ Maintenance Agent", use_container_width=True, key="nav_maint_agent"):
            st.session_state.active_view = "maint_agent"
            st.rerun()
        if st.button("👥 Occupancy Agent", use_container_width=True, key="nav_occ_agent"):
            st.session_state.active_view = "occ_agent"
            st.rerun()
        if st.button("🛡️ Security Agent", use_container_width=True, key="nav_sec_agent"):
            st.session_state.active_view = "sec_agent"
            st.rerun()
        if st.button("💰 Cost Agent", use_container_width=True, key="nav_cost_agent"):
            st.session_state.active_view = "cost_agent"
            st.rerun()
        if st.button("🧠 Facility Orchestrator", use_container_width=True, key="nav_orch_agent"):
            st.session_state.active_view = "orch_agent"
            st.rerun()
        if st.session_state.active_view != "dashboard":
            if st.button("📊 Back to Dashboard", use_container_width=True, key="nav_dashboard"):
                st.session_state.active_view = "dashboard"
                st.rerun()

    mode_label = "Gemini + LangGraph" if get_key() else "Offline Rule-Based"
    st.caption(f"Engine: **{mode_label}**")


# ---------------- FULL-SCREEN AGENT CHAT VIEW ----------------
AGENT_META = {
    "energy_agent": (
        "⚡ Energy Agent",
        "Ask about energy consumption, detected anomalies, 7-day demand forecasts, or cost savings.",
        "energy_chat",
        "Hello! I'm the Energy Agent. Ask me for a 7-day briefing, anomaly breakdown, or savings recommendations...",
    ),
    "maint_agent": (
        "🛠️ Maintenance Agent",
        "Ask about equipment health scores, failure risks, maintenance schedules, or create work orders.",
        "maint_chat",
        "Hello! I'm the Maintenance Agent. Ask me which assets are at risk, upcoming schedules, or to create a work order...",
    ),
    "occ_agent": (
        "👥 Occupancy Agent",
        "Ask about zone utilization, overcrowding events, workspace optimization, or occupancy forecasts.",
        "occ_chat",
        "Hello! I'm the Occupancy Agent. Ask me about zone utilization, overcrowding, or the 7-day occupancy forecast...",
    ),
    "sec_agent": (
        "🛡️ Security Agent",
        "Ask about access control logs, unauthorized attempts, CCTV/tailgating events, or trigger security alerts.",
        "sec_chat",
        "Hello! I'm the Security Agent. Ask me about recent security incidents, unauthorized access, or active alerts...",
    ),
    "cost_agent": (
        "💰 Cost Optimization Agent",
        "Ask about operational expenditure (₹), budget compliance, vendor utilization, or ROI savings.",
        "cost_chat",
        "Hello! I'm the Cost Optimization Agent. Ask me where we are over budget, vendor utilization, or top ROI savings...",
    ),
    "orch_agent": (
        "🧠 Facility Intelligence Orchestrator",
        "Cross-agent executive intelligence across Energy, Maintenance, Occupancy, Security, and Cost.",
        "orch_chat",
        "Hello! I'm the Facility Orchestrator. Ask me for an executive facility health briefing, top risks, or ROI roadmap...",
    ),
}

if st.session_state.active_view in AGENT_META:
    view = st.session_state.active_view
    agent_title, agent_desc, chat_key, chat_placeholder = AGENT_META[view]

    with st.container(border=True):
        h_col, b_col, c_col = st.columns([4, 1.2, 1])
        with h_col:
            st.markdown(f"### {agent_title}")
            st.caption(agent_desc)
        with b_col:
            if st.button("← Dashboard", use_container_width=True, key="top_back_dash"):
                st.session_state.active_view = "dashboard"
                st.rerun()
        with c_col:
            if st.button("Clear Chat", use_container_width=True, key="clear_agent_chat"):
                st.session_state[chat_key] = []
                _clear_chat(chat_key)
                st.rerun()

    for msg in st.session_state[chat_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander("Agent Tool Calls"):
                    for s_ in msg["steps"]:
                        st.code(s_)

    prompt = st.chat_input(chat_placeholder)
    if prompt:
        st.session_state[chat_key].append({"role": "user", "content": prompt})
        _save_chat_msg(chat_key, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            steps = []
            if get_key():
                with st.spinner(f"{agent_title} is analyzing..."):
                    try:
                        if view == "energy_agent":
                            answer, steps = EnergyAgent(full).ask(prompt)
                        elif view == "maint_agent":
                            answer, steps = MaintenanceAgent(health_df, maint_df, alerts_df).ask(prompt)
                        elif view == "occ_agent":
                            answer, steps = OccupancyAgent(occ_df, sec_df).ask(prompt)
                        elif view == "sec_agent":
                            answer, steps = SecurityAgent(sec_df, alerts_df).ask(prompt)
                        elif view == "cost_agent":
                            answer, steps = CostOptimizationAgent(cost_df, full, health_df, occ_df, sec_df, tariff).ask(prompt)
                        else:
                            answer, steps = FacilityOrchestratorAgent(cost_df, full, health_df, maint_df, occ_df, sec_df, alerts_df, tariff).ask(prompt)
                    except Exception as e:
                        fallback = (
                            offline_briefing(d) if view == "energy_agent"
                            else offline_maintenance_briefing(health_df, maint_df) if view == "maint_agent"
                            else offline_occupancy_briefing(occ_df, sec_df) if view == "occ_agent"
                            else offline_security_briefing(sec_df) if view == "sec_agent"
                            else offline_cost_briefing(cost_df, full, health_df, occ_df, sec_df, tariff) if view == "cost_agent"
                            else offline_orchestrator_briefing(cost_df, full, health_df, maint_df, occ_df, sec_df, tariff)
                        )
                        answer = f"*Agent call failed ({e}). Showing offline briefing:*\n\n{fallback}"
            else:
                fallback = (
                    offline_briefing(d) if view == "energy_agent"
                    else offline_maintenance_briefing(health_df, maint_df) if view == "maint_agent"
                    else offline_occupancy_briefing(occ_df, sec_df) if view == "occ_agent"
                    else offline_security_briefing(sec_df) if view == "sec_agent"
                    else offline_cost_briefing(cost_df, full, health_df, occ_df, sec_df, tariff) if view == "cost_agent"
                    else offline_orchestrator_briefing(cost_df, full, health_df, maint_df, occ_df, sec_df, tariff)
                )
                answer = f"*Offline rule-based mode (GOOGLE_API_KEY not set):*\n\n{fallback}"

            st.markdown(answer)
            if steps:
                with st.expander("Agent Tool Calls"):
                    for s_ in steps:
                        st.code(s_)

        st.session_state[chat_key].append({"role": "assistant", "content": answer, "steps": steps})
        _save_chat_msg(chat_key, "assistant", answer, steps)

    st.stop()


# ---------------- TABS ----------------
tab_energy, tab_maint, tab_occ_sec, tab_exec, tab_report = st.tabs([
    "⚡ Energy Intelligence",
    "🛠️ Predictive Maintenance",
    "🛡️ Occupancy & Security",
    "📊 Executive Overview",
    "📄 Intelligence Report",
])

# ==================== TAB 1: ENERGY INTELLIGENCE ====================
with tab_energy:
    k = A.kpis(d, tariff)

    k1, k2, k3, k4, k5 = st.columns(5)
    render_kpi(k1, "Total Energy", f"{k['total_kwh'] / 1000:.2f} MWh", f"Peak {k['peak_kwh']} kWh/h", "info")
    render_kpi(k2, "Utility Cost", f"₹{k['cost']:,.0f}", f"-₹{k['wasted_cost']:,.0f} wasted", "warn",
               "linear-gradient(90deg, #FBBF24, #F59E0B)")
    render_kpi(k3, "Efficiency Score", f"{k['efficiency_score']}%", "Target >= 95%",
               "good" if k["efficiency_score"] >= 95 else "warn", "linear-gradient(90deg, #2DD4BF, #10B981)")
    render_kpi(k4, "Carbon Footprint", f"{k['carbon_kg'] / 1000:.1f} t CO2", f"{k['water_litres']:,} L water", "info",
               "linear-gradient(90deg, #A78BFA, #38BDF8)")
    render_kpi(k5, "Anomalies Flagged", k["anomalies"], f"{k['wasted_kwh']:,.0f} kWh excess", "bad",
               "linear-gradient(90deg, #FB7185, #F43F5E)")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="card-title">Electricity Consumption &amp; Detected Anomalies</div>', unsafe_allow_html=True)
        area = alt.Chart(d).mark_area(
            line={"color": "#38BDF8", "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(56, 189, 248, 0.35)", offset=0),
                    alt.GradientStop(color="rgba(56, 189, 248, 0.01)", offset=1),
                ],
                x1=1, x2=1, y1=1, y2=0,
            ),
        ).encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("electricity_usage:Q", title="kWh per hour"),
            tooltip=["timestamp:T", "electricity_usage"],
        )
        pts = alt.Chart(d[d.flagged]).mark_circle(color="#FB7185", size=75, stroke="#FFFFFF", strokeWidth=1).encode(
            x="timestamp:T",
            y="electricity_usage:Q",
            tooltip=["timestamp:T", "reason", "electricity_usage", "excess_kwh"],
        )
        st.altair_chart(style_altair(area + pts, height=320), use_container_width=True)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-title">Energy Distribution (%)</div>', unsafe_allow_html=True)
            bd = A.breakdown(d).reset_index()
            bd.columns = ["System", "Share"]
            bar = alt.Chart(bd).mark_bar(cornerRadiusEnd=8, height=24).encode(
                x=alt.X("Share:Q", title="Share (%)"),
                y=alt.Y("System:N", sort="-x", title=None),
                color=alt.Color("System:N", legend=None, scale=alt.Scale(
                    range=["#38BDF8", "#2DD4BF", "#A78BFA", "#94A3B8"]
                )),
                tooltip=["System", "Share"],
            )
            st.altair_chart(style_altair(bar, height=200), use_container_width=True)
            ph_df = A.peak_hours(d).rename("Avg kWh").reset_index()
            ph_df["hour"] = ph_df["timestamp"].apply(lambda h: f"{int(h):02d}:00")
            st.dataframe(ph_df[["hour", "Avg kWh"]], hide_index=True, use_container_width=True)

    with right:
        with st.container(border=True):
            st.markdown('<div class="card-title">7-Day Demand Forecast</div>', unsafe_allow_html=True)
            fc = A.forecast(full, 7).reset_index()
            fc.columns = ["timestamp", "forecast_kwh"]
            fc_chart = alt.Chart(fc).mark_area(
                line={"color": "#2DD4BF", "strokeWidth": 2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(45, 212, 191, 0.32)", offset=0),
                        alt.GradientStop(color="rgba(45, 212, 191, 0.01)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            ).encode(
                x=alt.X("timestamp:T", title=None),
                y=alt.Y("forecast_kwh:Q", title="Forecast kWh"),
                tooltip=["timestamp:T", "forecast_kwh"],
            )
            st.altair_chart(style_altair(fc_chart, height=270), use_container_width=True)
            st.caption(f"7-day holdout back-test error (MAPE): **{A.forecast_mape(full)}%**")

    rec_col, anom_col = st.columns([1, 1.15])
    with rec_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Energy-Saving Recommendations</div>', unsafe_allow_html=True)
            for r in A.recommendations(d):
                render_recommendation(r)

    with anom_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Detected Anomalies</div>', unsafe_allow_html=True)
            st.dataframe(
                d[d.flagged].sort_values("timestamp", ascending=False)[
                    ["timestamp", "reason", "electricity_usage", "expected", "excess_kwh", "water_usage"]
                ],
                hide_index=True,
                use_container_width=True,
                height=310,
            )
            with st.expander("Model Accuracy (Isolation Forest vs Z-score Baseline)"):
                st.dataframe(evaluate(full), use_container_width=True)


# ==================== TAB 2: PREDICTIVE MAINTENANCE ====================
with tab_maint:
    mk = M.maintenance_kpis(health_df, maint_df)

    m1, m2, m3, m4, m5 = st.columns(5)
    render_kpi(m1, "Assets Monitored", mk["assets_monitored"], "All systems online", "info")
    render_kpi(m2, "Active Work Orders", mk["open_tickets"], "Open & Scheduled", "warn",
               "linear-gradient(90deg, #FBBF24, #F59E0B)")
    render_kpi(m3, "Predicted Failures", mk["predicted_failures"], f"{mk['critical_assets']} Critical", "bad",
               "linear-gradient(90deg, #FB7185, #F43F5E)")
    render_kpi(m4, "Avg Fleet Health", f"{mk['avg_health_score']}/100", "Condition index",
               "good" if mk["avg_health_score"] >= 80 else "warn", "linear-gradient(90deg, #2DD4BF, #10B981)")
    render_kpi(m5, "Downtime Reduction", f"{mk['downtime_reduction_pct']}%", "Proactive coverage", "good",
               "linear-gradient(90deg, #A78BFA, #38BDF8)")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    ml_col, mr_col = st.columns([0.9, 1.3])
    with ml_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Equipment Health Distribution</div>', unsafe_allow_html=True)
            dist = M.health_distribution(health_df).reset_index()
            dist.columns = ["Condition", "Count", "Share"]
            dist_chart = alt.Chart(dist).mark_bar(cornerRadiusEnd=8, height=26).encode(
                x=alt.X("Share:Q", title="Share (%)"),
                y=alt.Y("Condition:N", sort=["Excellent", "Good", "Warning", "Critical"], title=None),
                color=alt.Color("Condition:N", legend=None, scale=alt.Scale(
                    domain=["Excellent", "Good", "Warning", "Critical"],
                    range=["#2DD4BF", "#38BDF8", "#FBBF24", "#FB7185"],
                )),
                tooltip=["Condition", "Count", "Share"],
            )
            st.altair_chart(style_altair(dist_chart, height=210), use_container_width=True)
            st.dataframe(dist, hide_index=True, use_container_width=True)

    with mr_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Predicted Maintenance Schedule (Urgency Order)</div>', unsafe_allow_html=True)
            sched = M.maintenance_schedule(health_df)
            st.dataframe(
                sched[["asset_name", "condition", "health_score", "failure_risk_pct", "predicted_maint_date", "primary_issue"]].head(10),
                hide_index=True,
                use_container_width=True,
                height=340,
            )

    with st.container(border=True):
        st.markdown('<div class="card-title">Asset Sensor Telemetry &amp; Anomaly Detection</div>', unsafe_allow_html=True)
        selected_asset = st.selectbox("Inspect Asset Telemetry", health_df["asset_name"].tolist())
        sel_id = int(health_df.loc[health_df["asset_name"] == selected_asset, "asset_id"].iloc[0])
        sub_t = telem_flagged[telem_flagged["asset_id"] == sel_id]

        tc1, tc2 = st.columns(2)
        with tc1:
            t_line = alt.Chart(sub_t).mark_line(color="#FB7185", strokeWidth=2).encode(
                x=alt.X("timestamp:T", title=None), y=alt.Y("temperature_c:Q", title="Temperature (C)")
            )
            t_anom = alt.Chart(sub_t[sub_t["anom_flagged"]]).mark_circle(color="#FBBF24", size=70, stroke="#FFFFFF", strokeWidth=1).encode(
                x="timestamp:T", y="temperature_c:Q", tooltip=["timestamp:T", "temperature_c", "vibration_mm_s", "fault_count"]
            )
            st.altair_chart(style_altair(t_line + t_anom, height=250), use_container_width=True)
        with tc2:
            v_line = alt.Chart(sub_t).mark_line(color="#38BDF8", strokeWidth=2).encode(
                x=alt.X("timestamp:T", title=None), y=alt.Y("vibration_mm_s:Q", title="Vibration (mm/s)")
            )
            v_anom = alt.Chart(sub_t[sub_t["anom_flagged"]]).mark_circle(color="#FB7185", size=70, stroke="#FFFFFF", strokeWidth=1).encode(
                x="timestamp:T", y="vibration_mm_s:Q", tooltip=["timestamp:T", "vibration_mm_s", "temperature_c", "fault_count"]
            )
            st.altair_chart(style_altair(v_line + v_anom, height=250), use_container_width=True)

    rec_m, wo_m = st.columns(2)
    with rec_m:
        with st.container(border=True):
            st.markdown('<div class="card-title">Maintenance Recommendations &amp; Alerts</div>', unsafe_allow_html=True)
            for r in M.maintenance_recommendations(health_df, maint_df):
                render_recommendation(r)
            with st.expander("Active Maintenance Alerts"):
                st.dataframe(alerts_df[["alert_id", "alert_type", "severity", "created_at"]], hide_index=True, use_container_width=True)

    with wo_m:
        with st.container(border=True):
            st.markdown('<div class="card-title">Work Orders &amp; Scheduling</div>', unsafe_allow_html=True)
            st.dataframe(
                maint_df[["maintenance_id", "asset_name", "asset_type", "issue_type", "maintenance_date", "status"]],
                hide_index=True,
                use_container_width=True,
                height=230,
            )
            with st.expander("Create New Work Order"):
                wo_asset = st.selectbox("Asset", health_df["asset_name"].tolist(), key="wo_asset")
                wo_issue = st.text_input("Issue Type", "Preventive Inspection", key="wo_issue")
                wo_date = st.text_input("Scheduled Date (YYYY-MM-DD)", "2026-11-02", key="wo_date")
                if st.button("Create Work Order"):
                    aid_wo = int(health_df.loc[health_df["asset_name"] == wo_asset, "asset_id"].iloc[0])
                    mid = add_maintenance_record(aid_wo, wo_issue, wo_date, status="Scheduled")
                    add_alert(f"Work Order #{mid}: {wo_asset} ({wo_issue})", severity="Medium")
                    st.success(f"Created Work Order #{mid} and logged alert.")
                    st.rerun()

    with st.container(border=True):
        st.markdown('<div class="card-title">Full Asset Health &amp; Risk Inventory</div>', unsafe_allow_html=True)
        st.dataframe(health_df, hide_index=True, use_container_width=True)


# ==================== TAB 3: OCCUPANCY & SECURITY ====================
with tab_occ_sec:
    ok = OS.occupancy_kpis(occ_df, sec_df)
    occ_acc = OS.occupancy_forecast_accuracy(occ_df)

    o1, o2, o3, o4, o5 = st.columns(5)
    render_kpi(o1, "Occupancy Rate", f"{ok['avg_occupancy_rate_pct']}%", f"Peak {ok['peak_occupancy']}/{ok['total_capacity']}", "info")
    render_kpi(o2, "Active Visitors", ok["active_visitors"], "30-day check-ins", "good",
               "linear-gradient(90deg, #2DD4BF, #10B981)")
    render_kpi(o3, "Security Events", ok["security_events"], f"{ok['high_severity_alerts']} High/Critical", "warn",
               "linear-gradient(90deg, #FBBF24, #F59E0B)")
    render_kpi(o4, "Unauthorized Access", ok["unauthorized_access"], f"{ok['overcrowding_events']} Overcrowding", "bad",
               "linear-gradient(90deg, #FB7185, #F43F5E)")
    render_kpi(o5, "Forecast Accuracy", f"{occ_acc}%", "Target >= 80%",
               "good" if occ_acc >= 80 else "warn", "linear-gradient(90deg, #A78BFA, #38BDF8)")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    oz_left, oz_right = st.columns([0.95, 1.25])
    with oz_left:
        with st.container(border=True):
            st.markdown('<div class="card-title">Zone Occupancy Distribution</div>', unsafe_allow_html=True)
            zu = OS.zone_utilization(occ_df)
            zu_chart = alt.Chart(zu).mark_bar(cornerRadiusEnd=8, height=26).encode(
                x=alt.X("utilization_pct:Q", title="Avg Utilization (%)"),
                y=alt.Y("zone:N", sort="-x", title=None),
                color=alt.Color("zone:N", legend=None, scale=alt.Scale(
                    range=["#38BDF8", "#2DD4BF", "#A78BFA", "#FBBF24"]
                )),
                tooltip=["zone", "utilization_pct", "avg_occupancy", "peak_occupancy", "capacity"],
            )
            st.altair_chart(style_altair(zu_chart, height=200), use_container_width=True)
            st.dataframe(zu, hide_index=True, use_container_width=True)

    with oz_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">Occupancy Heatmap (Zone &times; Hour of Day)</div>', unsafe_allow_html=True)
            hm = OS.occupancy_heatmap_data(occ_df)
            hm_chart = alt.Chart(hm).mark_rect(cornerRadius=4).encode(
                x=alt.X("hour:O", title="Hour of Day"),
                y=alt.Y("zone:N", title=None),
                color=alt.Color(
                    "util_pct:Q",
                    title="Util %",
                    scale=alt.Scale(range=["#131C31", "#7C2D12", "#EA580C", "#F97316", "#EF4444"]),
                ),
                tooltip=["zone", "hour", "util_pct"],
            )
            st.altair_chart(style_altair(hm_chart, height=310), use_container_width=True)

    fc_col, sec_col = st.columns(2)
    with fc_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">7-Day Occupancy Forecast</div>', unsafe_allow_html=True)
            occ_fc = OS.forecast_occupancy(occ_df, 7).reset_index()
            occ_fc.columns = ["timestamp", "forecast_occupancy"]
            occ_fc_chart = alt.Chart(occ_fc).mark_area(
                line={"color": "#A78BFA", "strokeWidth": 2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(167, 139, 250, 0.35)", offset=0),
                        alt.GradientStop(color="rgba(167, 139, 250, 0.01)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            ).encode(
                x=alt.X("timestamp:T", title=None),
                y=alt.Y("forecast_occupancy:Q", title="Predicted Headcount"),
                tooltip=["timestamp:T", "forecast_occupancy"],
            )
            st.altair_chart(style_altair(occ_fc_chart, height=250), use_container_width=True)
            st.caption(f"7-day holdout back-test accuracy: **{occ_acc}%**")

    with sec_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Security Event Breakdown</div>', unsafe_allow_html=True)
            sb = OS.security_breakdown(sec_df)
            sb_chart = alt.Chart(sb).mark_bar(cornerRadiusEnd=8, height=22).encode(
                x=alt.X("count:Q", title="Event Count"),
                y=alt.Y("event_type:N", sort="-x", title=None),
                color=alt.Color("event_type:N", legend=None, scale=alt.Scale(
                    range=["#38BDF8", "#2DD4BF", "#FBBF24", "#A78BFA", "#FB7185", "#F43F5E"]
                )),
                tooltip=["event_type", "count"],
            )
            st.altair_chart(style_altair(sb_chart, height=270), use_container_width=True)

    rec_os, log_os = st.columns(2)
    with rec_os:
        with st.container(border=True):
            st.markdown('<div class="card-title">Occupancy &amp; Security Recommendations</div>', unsafe_allow_html=True)
            for r in OS.occupancy_security_recommendations(occ_df, sec_df):
                render_recommendation(r)
            with st.expander("Overcrowding Events Log"):
                st.dataframe(OS.overcrowding_events(occ_df), hide_index=True, use_container_width=True)

    with log_os:
        with st.container(border=True):
            st.markdown('<div class="card-title">Security Events &amp; Alert Escalation</div>', unsafe_allow_html=True)
            st.dataframe(
                sec_df[["event_id", "event_type", "severity", "timestamp"]].head(25),
                hide_index=True,
                use_container_width=True,
                height=240,
            )
            with st.expander("Trigger Security Alert"):
                sec_ev_type = st.selectbox(
                    "Incident Type",
                    ["Unauthorized Access Attempt", "After-Hours Door Forced", "Tailgating Detected", "CCTV Motion Alert"],
                    key="sec_ev_type",
                )
                sec_sev = st.selectbox("Severity", ["High", "Critical", "Medium"], key="sec_sev")
                if st.button("Log Security Alert", key="log_sec_btn"):
                    ev_id, al_id = add_security_alert(sec_ev_type, severity=sec_sev)
                    st.success(f"Logged Event #{ev_id} and Security Alert #{al_id}.")
                    st.rerun()


# ==================== TAB 4: COST & EXECUTIVE INTELLIGENCE ====================
with tab_exec:
    ekpis = CI.executive_kpis(cost_df, full, health_df, occ_df, sec_df, tariff=tariff)

    e1, e2, e3, e4, e5 = st.columns(5)
    render_kpi(e1, "Cost Reduction", f"{ekpis['cost_reduction_pct']}%", "Annual impact", "good",
               "linear-gradient(90deg, #2DD4BF, #10B981)")
    render_kpi(e2, "Annual ROI Potential", f"₹{ekpis['roi_generated_inr']:,.0f}", "Cross-domain savings", "info",
               "linear-gradient(90deg, #38BDF8, #2DD4BF)")
    render_kpi(e3, "Facility Health", f"{ekpis['facility_health_score']}/100", "Composite index",
               "good" if ekpis["facility_health_score"] >= 80 else "warn", "linear-gradient(90deg, #A78BFA, #38BDF8)")
    render_kpi(e4, "90-Day Spend", f"₹{ekpis['total_90d_spend_inr']:,.0f}", f"Budget OK: {ekpis['budget_categories_ok']}", "warn",
               "linear-gradient(90deg, #FBBF24, #F59E0B)")
    render_kpi(e5, "Optimizations", ekpis["optimizations_count"], "Actionable initiatives", "info")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    ex_left, ex_right = st.columns(2)
    with ex_left:
        with st.container(border=True):
            st.markdown('<div class="card-title">Cost Distribution (₹ &amp; %)</div>', unsafe_allow_html=True)
            cd = CI.cost_distribution(cost_df)
            cd_chart = alt.Chart(cd).mark_bar(cornerRadiusEnd=8, height=26).encode(
                x=alt.X("share_pct:Q", title="Share (%)"),
                y=alt.Y("category:N", sort="-x", title=None),
                color=alt.Color("category:N", legend=None, scale=alt.Scale(
                    range=["#38BDF8", "#FBBF24", "#FB7185", "#A78BFA"]
                )),
                tooltip=["category", "amount_inr", "share_pct"],
            )
            st.altair_chart(style_altair(cd_chart, height=200), use_container_width=True)
            st.dataframe(cd, hide_index=True, use_container_width=True)

    with ex_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">Facility Health Breakdown (Cross-Agent)</div>', unsafe_allow_html=True)
            hb = pd.DataFrame(
                [{"Domain": k_, "Score": v_} for k_, v_ in ekpis["health_breakdown"].items()]
            )
            hb_chart = alt.Chart(hb).mark_bar(cornerRadiusEnd=8, height=26).encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Score / 100"),
                y=alt.Y("Domain:N", sort="-x", title=None),
                color=alt.Color("Domain:N", legend=None, scale=alt.Scale(
                    range=["#2DD4BF", "#38BDF8", "#A78BFA", "#FBBF24", "#10B981"]
                )),
                tooltip=["Domain", "Score"],
            )
            st.altair_chart(style_altair(hb_chart, height=200), use_container_width=True)
            st.dataframe(hb, hide_index=True, use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="card-title">Daily Operational Spend Trend (₹)</div>', unsafe_allow_html=True)
        ct = CI.daily_cost_trend(cost_df)
        ct_chart = alt.Chart(ct).mark_line(strokeWidth=2).encode(
            x=alt.X("report_date:T", title=None),
            y=alt.Y("amount:Q", title="Daily Spend (₹)"),
            color=alt.Color("category:N", title="Category", scale=alt.Scale(
                range=["#38BDF8", "#FBBF24", "#FB7185", "#A78BFA"]
            )),
            tooltip=["report_date:T", "category", "amount"],
        )
        st.altair_chart(style_altair(ct_chart, height=270), use_container_width=True)

    bc_col, opp_col = st.columns(2)
    with bc_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Budget Compliance (Last 30 Days)</div>', unsafe_allow_html=True)
            st.dataframe(CI.budget_compliance(cost_df), hide_index=True, use_container_width=True)
            st.markdown('<div class="card-title" style="margin-top:0.8rem;">Vendor Utilization</div>', unsafe_allow_html=True)
            st.dataframe(CI.vendor_utilization_df(), hide_index=True, use_container_width=True)

    with opp_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">Cost Optimization Opportunities &amp; ROI</div>', unsafe_allow_html=True)
            opps = CI.savings_opportunities(full, health_df, occ_df, cost_df, tariff=tariff)
            for _, r in opps.iterrows():
                render_recommendation({
                    "priority": r["priority"],
                    "category": f"{r['domain']}: {r['opportunity']}",
                    "finding": f"Estimated annual savings: ₹{r['annual_savings_inr']:,.0f}/yr",
                    "action": r["action"],
                })


# ==================== TAB 5: INTELLIGENCE REPORT ====================
with tab_report:
    report_md = CI.generate_intelligence_report(cost_df, full, health_df, maint_df, occ_df, sec_df, tariff=tariff)
    opps_rep = CI.savings_opportunities(full, health_df, occ_df, cost_df, tariff=tariff)

    with st.container(border=True):
        rh_col, rd1, rd2 = st.columns([3.2, 1.4, 1.4])
        with rh_col:
            st.markdown('<div class="card-title">Executive Facility Intelligence Report</div>', unsafe_allow_html=True)
            st.caption("Cross-agent synthesis across Energy, Predictive Maintenance, Occupancy, Security, and Cost.")
        with rd1:
            st.download_button(
                "📄 Download Report (.md)",
                data=report_md,
                file_name="facilityops_executive_report.md",
                mime="text/markdown",
                use_container_width=True,
                key="dl_report_md",
            )
        with rd2:
            st.download_button(
                "📊 Download ROI Plan (.csv)",
                data=opps_rep.to_csv(index=False),
                file_name="facilityops_roi_opportunities.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_report_csv",
            )

    with st.container(border=True):
        st.markdown(report_md)
