import streamlit as st
import google.generativeai as genai
import config
from core.prompt_builder import build_prompt
from core.memory_extractor import extract_memories
from core.summarizer import should_summarize, summarize_conversation
from db.sqlite_store import save_message

genai.configure(api_key=config.GEMINI_API_KEY)
model = genai.GenerativeModel(config.GEMINI_MODEL)


def get_llm_response(prompt):
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error: {e}"


def render_chat_tab(session_id):

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_metadata" not in st.session_state:
        st.session_state.last_metadata = None
    if "last_extracted" not in st.session_state:
        st.session_state.last_extracted = []

    # ── Stats bar ─────────────────────────────────────────────
    meta = st.session_state.last_metadata
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages",      len(st.session_state.messages))
    c2.metric("Tokens Used",   meta["total_tokens"] if meta else "—")
    c3.metric("Memories Used", meta["memories_used"] if meta else "—")
    c4.metric("Under Budget",  ("✅ Yes" if meta and meta["under_budget"] else ("❌ No" if meta else "—")))

    st.markdown("<hr style='margin:12px 0;'>", unsafe_allow_html=True)

    # ── Empty state ───────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px;'>
            <div style='font-size:48px; margin-bottom:16px;'>🧠</div>
            <div style='font-size:18px; font-weight:600; color:#f1f5f9; margin-bottom:8px;'>
                Start a conversation
            </div>
            <div style='font-size:14px; color:#64748b; max-width:400px; margin:0 auto;'>
                Chat naturally. The system extracts memories automatically
                and uses only the most relevant context for each response.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Messages ──────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Metadata panels ───────────────────────────────────────
    if meta:
        col_a, col_b = st.columns(2)

        with col_a:
            with st.expander("🔍 Prompt breakdown", expanded=False):
                # Token breakdown bar
                sections = {
                    "System":    (meta["system_tokens"],  "#6366f1"),
                    "Summary":   (meta["summary_tokens"], "#8b5cf6"),
                    "Memories":  (meta["memory_tokens"],  "#06b6d4"),
                    "Recent":    (meta["recent_tokens"],  "#10b981"),
                    "Query":     (meta["query_tokens"],   "#f59e0b"),
                }
                total = max(meta["total_tokens"], 1)
                bar_html = "<div style='display:flex; height:8px; border-radius:4px; overflow:hidden; margin:10px 0 16px 0;'>"
                for label, (tokens, color) in sections.items():
                    pct = (tokens / total) * 100
                    bar_html += f"<div style='width:{pct}%; background:{color};' title='{label}: {tokens} tokens'></div>"
                bar_html += "</div>"
                st.markdown(bar_html, unsafe_allow_html=True)

                for label, (tokens, color) in sections.items():
                    pct = round((tokens / total) * 100, 1)
                    st.markdown(f"""
                    <div style='display:flex; justify-content:space-between; align-items:center;
                                padding:4px 0; border-bottom:1px solid #1e2d3d; font-size:13px;'>
                        <span style='color:#94a3b8;'>
                            <span style='display:inline-block; width:10px; height:10px;
                                         background:{color}; border-radius:2px; margin-right:6px;'></span>
                            {label}
                        </span>
                        <span style='color:#f1f5f9; font-weight:500;'>{tokens} <span style='color:#475569;'>({pct}%)</span></span>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"""
                <div style='display:flex; justify-content:space-between; padding:8px 0 0 0;
                             font-size:13px; font-weight:600;'>
                    <span style='color:#64748b;'>Total</span>
                    <span style='color:#6366f1;'>{meta["total_tokens"]} / {config.MAX_PROMPT_TOKENS}</span>
                </div>
                """, unsafe_allow_html=True)

        with col_b:
            with st.expander("🧠 Extracted memories", expanded=False):
                if st.session_state.last_extracted:
                    for mem in st.session_state.last_extracted:
                        color_map = {
                            "education": "#6366f1", "career": "#06b6d4",
                            "goals": "#10b981",     "personal": "#f59e0b",
                            "projects": "#8b5cf6",  "skills": "#ec4899",
                            "preferences": "#14b8a6"
                        }
                        color = color_map.get(mem["category"], "#64748b")
                        st.markdown(f"""
                        <div style='padding:8px 12px; margin-bottom:6px; border-radius:8px;
                                    background:#111827; border-left:3px solid {color};'>
                            <div style='font-size:11px; color:{color}; font-weight:600;
                                        text-transform:uppercase; letter-spacing:0.05em;'>
                                {mem["category"]}
                            </div>
                            <div style='font-size:13px; color:#e2e8f0; margin-top:2px;'>
                                {mem["memory"]}
                            </div>
                            <div style='font-size:11px; color:#475569; margin-top:2px;'>
                                importance: {mem["importance"]}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style='text-align:center; padding:20px; color:#475569; font-size:13px;'>
                        No memories extracted from last message
                    </div>
                    """, unsafe_allow_html=True)

    # ── Chat input ────────────────────────────────────────────
    user_input = st.chat_input("Message MemoryLayer...")

    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})
        save_message(session_id, "user", user_input)

        with st.spinner("Thinking..."):
            prompt, metadata = build_prompt(session_id, user_input)
            st.session_state.last_metadata = metadata

        with st.spinner("Generating response..."):
            response = get_llm_response(prompt)

        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
        save_message(session_id, "assistant", response)

        with st.spinner("Extracting memories..."):
            extracted = extract_memories(session_id, user_input, response)
            st.session_state.last_extracted = extracted

        if should_summarize(session_id):
            with st.spinner("Summarizing conversation..."):
                summarize_conversation(session_id)

        st.rerun()