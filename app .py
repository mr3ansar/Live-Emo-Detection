import streamlit as st
import json
import os
import pickle
from pathlib import Path
from groq import Groq
from pipeline import run_pipeline

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmoAgent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #f5f7fb; }
.stApp { background: #f5f7fb; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e2e8f0;
}

/* Pipeline cards */
.pipeline-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.pipeline-card h4 {
    margin: 0 0 6px 0;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #94a3b8;
}
.pipeline-card .value {
    font-size: 14px;
    font-weight: 600;
    color: #1e293b;
}
.pipeline-card .sub {
    font-size: 12px;
    color: #64748b;
    margin-top: 2px;
}

/* Mode badge */
.mode-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 99px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.mode-ANSWER      { background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe; }
.mode-RECOMMEND   { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }
.mode-CLARIFY     { background: #fef3c7; color: #b45309; border: 1px solid #fde68a; }
.mode-SUPPORT     { background: #f3e8ff; color: #7c3aed; border: 1px solid #e9d5ff; }
.mode-PUSHBACK    { background: #fee2e2; color: #dc2626; border: 1px solid #fecaca; }

/* Emotion chip */
.emotion-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 99px;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 4px;
}

/* Chat messages */
.user-msg {
    background: #e0e7ff;
    border: 1px solid #c7d2fe;
    border-radius: 14px 14px 4px 14px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #1e293b;
    font-size: 15px;
    max-width: 85%;
    margin-left: auto;
}
.agent-msg {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #6366f1;
    border-radius: 4px 14px 14px 14px;
    padding: 14px 16px;
    margin: 8px 0;
    color: #1e293b;
    font-size: 15px;
    line-height: 1.7;
    max-width: 90%;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}

/* Intensity bar */
.intensity-bar {
    height: 4px;
    border-radius: 99px;
    background: #e2e8f0;
    margin-top: 6px;
    overflow: hidden;
}
.intensity-fill-low    { width: 33%; background: #34d399; height: 100%; border-radius: 99px; }
.intensity-fill-medium { width: 66%; background: #fbbf24; height: 100%; border-radius: 99px; }
.intensity-fill-high   { width: 100%; background: #f87171; height: 100%; border-radius: 99px; }

/* Confidence ring text */
.conf-text {
    font-size: 22px;
    font-weight: 700;
    color: #7c3aed;
}

/* Turn counter */
.turn-tag {
    font-size: 10px;
    color: #94a3b8;
    text-align: center;
    margin: 4px 0;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.stTextInput > div > div > input {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    color: #1e293b !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Persistence helpers ───────────────────────────────────────────────────────
HISTORY_FILE = Path(__file__).parent / "chat_history.pkl"

def _load_history() -> dict:
    """Load persisted chat data from disk, or return empty defaults."""
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass  # corrupted file — start fresh
    return {"messages": [], "pipeline_history": [], "emotion_trend": []}

def _save_history():
    """Write current chat data to disk."""
    data = {
        "messages":         st.session_state.messages,
        "pipeline_history": st.session_state.pipeline_history,
        "emotion_trend":    st.session_state.emotion_trend,
    }
    with open(HISTORY_FILE, "wb") as f:
        pickle.dump(data, f)

def _clear_history():
    """Reset session state and delete the pickle file."""
    st.session_state.messages = []
    st.session_state.pipeline_history = []
    st.session_state.emotion_trend = []
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    _hist = _load_history()
    st.session_state.messages         = _hist["messages"]
    st.session_state.pipeline_history = _hist["pipeline_history"]
    st.session_state.emotion_trend    = _hist["emotion_trend"]
if "groq_client" not in st.session_state:
    st.session_state.groq_client = None

# ── Emotion metadata ───────────────────────────────────────────────────────────
EMOTION_META = {
    "frustrated":   ("😤", "#fc8181"),
    "anxious":      ("😰", "#f6ad55"),
    "confused":     ("🤔", "#fbd38d"),
    "neutral":      ("😐", "#a0aec0"),
    "confident":    ("💪", "#68d391"),
    "excited":      ("🤩", "#76e4f7"),
    "sad":          ("😢", "#90cdf4"),
    "hopeful":      ("🌱", "#9ae6b4"),
    "overwhelmed":  ("😵", "#d6bcfa"),
    "content":      ("😌", "#faf089"),
    "angry":        ("😠", "#fc8181"),
    "hesitant":     ("😬", "#fbd38d"),
}

MODE_DESCRIPTIONS = {
    "ANSWER":    "Providing direct information",
    "RECOMMEND": "Giving a primary recommendation",
    "CLARIFY":   "Asking a clarifying question",
    "SUPPORT":   "Offering emotional support",
    "PUSHBACK":  "Correcting or challenging the input",
}

def emotion_chip(emotion: str):
    e = emotion.lower()
    emoji, color = EMOTION_META.get(e, ("💭", "#a0aec0"))
    return f'<span class="emotion-chip" style="background:{color}22;color:{color};border:1px solid {color}55">{emoji} {emotion.title()}</span>'

def mode_badge(mode: str):
    return f'<span class="mode-badge mode-{mode}">{mode}</span>'

def render_pipeline_sidebar(p: dict):
    """Render full pipeline breakdown in sidebar."""
    st.markdown("---")
    st.markdown("### 🔍 Pipeline Breakdown")

    # Step 1 — Intent
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 1 · Intent</h4>
        <div class="value">📌 {p.get('intent','—').replace('-',' ').title()}</div>
    </div>""", unsafe_allow_html=True)

    # Step 2 — Emotion
    emo = p.get('emotion', 'neutral')
    tone = p.get('tone', '—')
    intensity = p.get('intensity', 'low')
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 2 · Emotion &amp; Tone</h4>
        <div>{emotion_chip(emo)}</div>
        <div class="sub">Tone: {tone.title()} &nbsp;|&nbsp; Intensity: {intensity.title()}</div>
        <div class="intensity-bar"><div class="intensity-fill-{intensity}"></div></div>
    </div>""", unsafe_allow_html=True)

    # Step 3 — Clarity
    conf = p.get('confidence', 'medium')
    risk = p.get('risk', 'low')
    enough = p.get('enough_info', True)
    conf_pct = {"low": "35%", "medium": "65%", "high": "92%"}.get(conf, "65%")
    risk_color = {"low": "#34d399", "medium": "#fbbf24", "high": "#f87171"}.get(risk, "#94a3b8")
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 3 · Clarity Assessment</h4>
        <div class="value">Confidence: {conf.title()} ({conf_pct})</div>
        <div class="sub">Risk: <span style="color:{risk_color};font-weight:600">{risk.title()}</span> &nbsp;|&nbsp; Enough info: {"✅" if enough else "❌"}</div>
    </div>""", unsafe_allow_html=True)

    # Step 4 — Mode
    mode = p.get('mode', 'ANSWER')
    mode_desc = MODE_DESCRIPTIONS.get(mode, '')
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 4 · Decision Mode</h4>
        <div style="margin-bottom:6px">{mode_badge(mode)}</div>
        <div class="sub">{mode_desc}</div>
    </div>""", unsafe_allow_html=True)

    # Step 5 — Assertiveness
    assertiveness = p.get('assertiveness', 'medium')
    assert_color = {"high": "#34d399", "medium": "#fbbf24", "low": "#93c5fd"}.get(assertiveness, "#94a3b8")
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 5 · Assertiveness</h4>
        <div class="value" style="color:{assert_color}">{assertiveness.title()}</div>
    </div>""", unsafe_allow_html=True)

    # Step 6 — Ethics
    ethical = p.get('ethical_pass', True)
    st.markdown(f"""
    <div class="pipeline-card">
        <h4>Step 6 · Ethics Filter</h4>
        <div class="value">{"✅ Passed" if ethical else "⚠️ Flagged"}</div>
        {"<div class='sub' style='color:#dc2626'>"+p.get('ethics_note','')+"</div>" if not ethical else ""}
    </div>""", unsafe_allow_html=True)

    # Self-regulation note
    if p.get('self_regulation_note'):
        st.markdown(f"""
        <div class="pipeline-card" style="border-color:#cbd5e1">
            <h4>⚖️ Self-Regulation</h4>
            <div class="sub">{p['self_regulation_note']}</div>
        </div>""", unsafe_allow_html=True)

# ── Resolve API key (secrets → user override) ────────────────────────────────
_secret_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 EmoAgent")
    st.markdown('<p style="color:#64748b;font-size:13px">Emotionally intelligent decision-making AI</p>', unsafe_allow_html=True)

    if _secret_key:
        st.markdown(
            '<p style="font-size:12px;color:#15803d;margin-bottom:4px">'
            '🔑 Default API key loaded from secrets</p>',
            unsafe_allow_html=True,
        )
    user_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Paste your own key to override the default" if _secret_key else "gsk_...",
    )

    # User-supplied key takes priority; fall back to secret
    api_key = user_key.strip() or _secret_key

    if api_key:
        st.session_state.groq_client = Groq(api_key=api_key)
        if user_key.strip():
            st.success("Using your API key ✓", icon="🔑")
        elif _secret_key:
            st.success("Connected with default key ✓", icon="🔌")

    st.markdown("---")
    st.markdown("**Model:** `llama-3.3-70b-versatile`")
    st.markdown("**Pipeline:** Code-enforced (6 steps)")

    # Show latest pipeline if available
    if st.session_state.pipeline_history:
        render_pipeline_sidebar(st.session_state.pipeline_history[-1])

    # Emotion trend
    if len(st.session_state.emotion_trend) > 1:
        st.markdown("---")
        st.markdown("### 📈 Emotion Trend")
        for i, (emo, intensity) in enumerate(st.session_state.emotion_trend[-5:]):
            e_meta = EMOTION_META.get(emo.lower(), ("💭", "#64748b"))
            st.markdown(f'<div style="font-size:12px;color:#64748b">Turn {i+1}: {e_meta[0]} {emo.title()} <span style="color:{e_meta[1]}">[{intensity}]</span></div>', unsafe_allow_html=True)

    if st.button("🗑 Clear conversation", use_container_width=True):
        _clear_history()
        st.rerun()

# ── Main chat area ─────────────────────────────────────────────────────────────
st.markdown("# Emotionally Intelligent Agent")
st.markdown('<p style="color:#64748b;margin-top:-12px">Analyzes intent, emotion, and context — then decides how to respond.</p>', unsafe_allow_html=True)

if not api_key:
    st.info("👈 Enter your Groq API key in the sidebar to begin.")
    st.stop()

# Render conversation history
chat_container = st.container()
with chat_container:
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(f'<div class="turn-tag">Turn {(i//2)+1}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="user-msg">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="agent-msg">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

# Input
with st.form("chat_form", clear_on_submit=True):
    col1, col2 = st.columns([6, 1])
    with col1:
        user_input = st.text_input(
            "Message",
            placeholder="Say anything — ask, vent, decide, or explore...",
            label_visibility="collapsed"
        )
    with col2:
        submitted = st.form_submit_button("Send →", use_container_width=True)

if submitted and user_input.strip():
    client = st.session_state.groq_client

    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("Running pipeline..."):
        # Build conversation context (last 6 turns)
        history = st.session_state.messages[:-1][-6:]
        result = run_pipeline(client, user_input, history)

    # Store pipeline output
    st.session_state.pipeline_history.append(result["pipeline"])
    st.session_state.emotion_trend.append((
        result["pipeline"].get("emotion", "neutral"),
        result["pipeline"].get("intensity", "low")
    ))

    # Add agent response
    st.session_state.messages.append({"role": "assistant", "content": result["response"]})

    # Persist to disk
    _save_history()

    st.rerun()
