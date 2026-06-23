import streamlit as st
import uuid
from db.sqlite_store import initialize_database
from db.vector_store import get_collection_count
from ui.chat_tab import render_chat_tab
from ui.dashboard_tab import render_dashboard_tab

st.set_page_config(
    page_title="Adaptive Memory Layer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

/* Preserve Streamlit Material Icons */
.material-icons,
.material-symbols-outlined,
.material-symbols-rounded,
.material-symbols-sharp {
    font-family: 'Material Icons',
                 'Material Symbols Outlined',
                 'Material Symbols Rounded',
                 'Material Symbols Sharp' !important;
}

/* ── Base ── */
.stApp {
    background: #080c14;
    color: #e2e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #1e2d3d;
}
[data-testid="stSidebar"] .stMarkdown p {
    color: #8b9ab0;
    font-size: 13px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1117;
    border-bottom: 1px solid #1e2d3d;
    gap: 4px;
    padding: 0 8px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #64748b;
    border-radius: 6px 6px 0 0;
    font-size: 14px;
    font-weight: 500;
    padding: 10px 20px;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: #111827 !important;
    color: #6366f1 !important;
    border-bottom: 2px solid #6366f1 !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s;
}
[data-testid="stMetric"]:hover {
    border-color: #6366f1;
}
[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
[data-testid="stMetricValue"] {
    color: #f1f5f9 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 10px;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}

[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    flex-shrink: 0;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background: #0d1117 !important;
    border: 1px solid #1e2d3d !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #6366f1;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 500;
    font-size: 13px;
    padding: 8px 16px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: #4f46e5;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(99,102,241,0.3);
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 12px;
}
[data-testid="stExpander"]:hover {
    border-color: #334155;
}
[data-testid="stExpander"] summary {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1e2d3d;
    border-radius: 12px;
    overflow: hidden;
}

/* ── Divider ── */
hr { border-color: #1e2d3d; }

/* ── Info/Success boxes ── */
[data-testid="stAlert"] {
    background: #0d1117;
    border-radius: 10px;
    border: 1px solid #1e2d3d;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: #6366f1; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #080c14; }
::-webkit-scrollbar-thumb { background: #1e2d3d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #334155; }
</style>
""", unsafe_allow_html=True)

initialize_database()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

session_id = st.session_state.session_id

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 20px 0;'>
        <div style='font-size:22px; font-weight:700; color:#f1f5f9; letter-spacing:-0.5px;'>
            🧠 MemoryLayer
        </div>
        <div style='font-size:12px; color:#64748b; margin-top:4px;'>
            Adaptive LLM Memory System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#111827; border:1px solid #1e2d3d; border-radius:10px; padding:12px 14px; margin-bottom:16px;'>
        <div style='font-size:11px; color:#64748b; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px;'>Session</div>
        <div style='font-size:13px; color:#6366f1; font-family:monospace;'>
    """ + session_id[:16] + """...
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-bottom:16px;'>
        <div style='font-size:12px; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:10px;'>How it works</div>
    </div>
    """, unsafe_allow_html=True)

    steps = [
        ("💬", "You chat normally"),
        ("🔍", "Facts are extracted automatically"),
        ("📦", "Stored in SQLite + ChromaDB"),
        ("⚡", "Only relevant memories sent to LLM"),
        ("💰", "Token usage stays minimal"),
    ]
    for icon, text in steps:
        st.markdown(f"""
        <div style='display:flex; align-items:center; gap:10px; padding:6px 0; border-bottom:1px solid #1e2d3d;'>
            <span style='font-size:14px;'>{icon}</span>
            <span style='font-size:12px; color:#94a3b8;'>{text}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    if st.button("🔄 New Session", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.markdown("""
    <div style='position:fixed; bottom:20px; font-size:11px; color:#334155; line-height:1.6;'>
        Powered by Gemini · ChromaDB · Streamlit<br>
        Model: gemini-2.5-flash
    </div>
    """, unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div style='padding: 24px 0 8px 0;'>
    <h1 style='font-size:28px; font-weight:700; color:#f1f5f9; margin:0; letter-spacing:-0.5px;'>
        Adaptive Memory Layer
        <span style='font-size:14px; font-weight:400; color:#64748b; margin-left:12px;'>for LLMs</span>
    </h1>
    <p style='color:#64748b; font-size:14px; margin:6px 0 0 0;'>
        Intelligent memory management · Semantic retrieval · Token optimization
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr style='margin: 12px 0 20px 0;'>", unsafe_allow_html=True)

chat_tab, dashboard_tab = st.tabs(["💬  Chat", "📊  Dashboard"])

with chat_tab:
    render_chat_tab(session_id)

with dashboard_tab:
    render_dashboard_tab(session_id)