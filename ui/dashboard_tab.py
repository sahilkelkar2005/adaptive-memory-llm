import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from db.sqlite_store import get_all_memories, get_message_count, get_latest_summary
from db.vector_store import get_collection_count
from core.decay import run_decay_cycle, get_archived_memories, calculate_decay_score
import config

CHART_THEME = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(0,0,0,0)",
    font          = dict(color="#94a3b8", family="Inter", size=12),
    margin        = dict(l=20, r=20, t=40, b=20),
)

CATEGORY_COLORS = {
    "EDUCATION":   "#6366f1",
    "CAREER":      "#06b6d4",
    "GOALS":       "#10b981",
    "PERSONAL":    "#f59e0b",
    "PROJECTS":    "#8b5cf6",
    "SKILLS":      "#ec4899",
    "PREFERENCES": "#14b8a6",
    "HEALTH":      "#ef4444",
    "FINANCE":     "#84cc16",
    "RELATIONSHIPS": "#f97316",
}


def section_header(title, subtitle=None):
    st.markdown(f"""
    <div style='margin: 24px 0 12px 0;'>
        <div style='font-size:16px; font-weight:600; color:#f1f5f9;'>{title}</div>
        {f'<div style="font-size:12px; color:#64748b; margin-top:2px;">{subtitle}</div>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)


def render_dashboard_tab(session_id):

    # ── Top KPI row ───────────────────────────────────────────
    total_msgs     = get_message_count(session_id)
    active_mems    = get_collection_count()
    summary        = get_latest_summary(session_id)
    meta           = st.session_state.get("last_metadata", None)
    archived       = get_archived_memories(session_id)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Messages",   total_msgs)
    k2.metric("Active Memories",  active_mems)
    k3.metric("Archived",         len(archived))
    k4.metric("Summaries",        1 if summary else 0)
    k5.metric("Token Budget",     config.MAX_PROMPT_TOKENS)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # ── Token savings ─────────────────────────────────────────
    section_header("Token Savings", "Adaptive memory vs full conversation history")

    if meta:
        avg_tokens       = 50
        estimated_full   = avg_tokens * max(total_msgs * 2, 20)
        actual_adaptive  = meta["total_tokens"]
        savings          = max(0, estimated_full - actual_adaptive)
        savings_pct      = round((savings / estimated_full) * 100) if estimated_full > 0 else 0
        cost_full        = round((estimated_full / 1000) * 0.03, 5)
        cost_adaptive    = round((actual_adaptive / 1000) * 0.03, 5)
        cost_saved       = round(cost_full - cost_adaptive, 5)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Full History Tokens",    estimated_full)
        m2.metric("Adaptive Tokens",        actual_adaptive, delta=f"-{savings} tokens")
        m3.metric("Cost (Full History)",    f"${cost_full}")
        m4.metric("Cost (Adaptive)",        f"${cost_adaptive}", delta=f"-${cost_saved}")

        # Token comparison chart
        fig_tokens = go.Figure()
        categories = ["Full History", "Adaptive Memory"]
        values     = [estimated_full, actual_adaptive]
        colors     = ["#ef4444", "#10b981"]

        fig_tokens.add_trace(go.Bar(
            x              = categories,
            y              = values,
            marker_color   = colors,
            text           = [f"{v} tokens" for v in values],
            textposition   = "outside",
            textfont       = dict(color="#e2e8f0", size=13),
            width          = 0.4,
        ))
        fig_tokens.update_layout(
            **CHART_THEME,
            title      = dict(text=f"Token Reduction: <b style='color:#10b981'>{savings_pct}% saved</b>", font=dict(color="#f1f5f9", size=14)),
            yaxis      = dict(gridcolor="#1e2d3d", title="Tokens"),
            xaxis      = dict(gridcolor="rgba(0,0,0,0)"),
            showlegend = False,
            height     = 300,
        )
        st.plotly_chart(fig_tokens, use_container_width=True)

        # Prompt composition donut
        section_header("Prompt Composition", "How the current prompt token budget is allocated")
        labels = ["System", "Summary", "Memories", "Recent Messages", "Query"]
        values = [
            meta["system_tokens"], meta["summary_tokens"],
            meta["memory_tokens"], meta["recent_tokens"], meta["query_tokens"]
        ]
        colors_donut = ["#6366f1", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b"]

        fig_donut = go.Figure(go.Pie(
            labels      = labels,
            values      = values,
            hole        = 0.65,
            marker_colors = colors_donut,
            textinfo    = "label+percent",
            textfont    = dict(size=11),
        ))
        fig_donut.update_layout(
            **CHART_THEME,
            height      = 320,
            annotations = [dict(
                text      = f"<b style='font-size:18px'>{meta['total_tokens']}</b><br>tokens",
                x=0.5, y=0.5, font_size=13, showarrow=False,
                font_color = "#f1f5f9"
            )]
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:40px; background:#0d1117;
                    border:1px solid #1e2d3d; border-radius:12px; color:#475569;'>
            Send a message in the Chat tab to see token analytics
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # ── Active memories table ─────────────────────────────────
    section_header("Active Memories", f"{active_mems} memories stored for this session")

    memories = get_all_memories(session_id)
    if memories:
        rows = []
        for mem in memories:
            decay = calculate_decay_score(
                importance    = mem["importance_score"],
                timestamp_str = mem["timestamp"],
                access_count  = mem["access_count"]
            )
            rows.append({
                "Category":     mem["category"].upper(),
                "Memory":       mem["memory_text"],
                "Importance":   mem["importance_score"],
                "Decay Score":  decay,
                "Retrievals":   mem["access_count"],
                "Created":      mem["timestamp"][:10],
            })

        df = pd.DataFrame(rows)
        st.dataframe(
            df,
            use_container_width = True,
            height              = 280,
            column_config       = {
                "Importance":  st.column_config.ProgressColumn("Importance",  min_value=0, max_value=1, format="%.2f"),
                "Decay Score": st.column_config.ProgressColumn("Decay Score", min_value=0, max_value=1, format="%.2f"),
                "Retrievals":  st.column_config.NumberColumn("Retrievals", help="Times this memory was retrieved"),
            }
        )

        # Charts row
        left, right = st.columns(2)

        with left:
            # Category distribution
            cat_counts = {}
            for m in memories:
                cat = m["category"].upper()
                cat_counts[cat] = cat_counts.get(cat, 0) + 1

            fig_cat = go.Figure(go.Bar(
                x            = list(cat_counts.values()),
                y            = list(cat_counts.keys()),
                orientation  = "h",
                marker_color = [CATEGORY_COLORS.get(c, "#6366f1") for c in cat_counts.keys()],
                text         = list(cat_counts.values()),
                textposition = "outside",
                textfont     = dict(color="#e2e8f0"),
            ))
            fig_cat.update_layout(
                **CHART_THEME,
                title  = dict(text="Memories by Category", font=dict(color="#f1f5f9", size=14)),
                xaxis  = dict(gridcolor="#1e2d3d"),
                yaxis  = dict(gridcolor="rgba(0,0,0,0)"),
                height = 300,
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with right:
            # Importance vs decay scatter
            fig_scatter = go.Figure(go.Scatter(
                x      = [m["importance_score"] for m in memories],
                y      = [calculate_decay_score(m["importance_score"], m["timestamp"], m["access_count"]) for m in memories],
                mode   = "markers+text",
                text   = [m["memory_text"][:20] + "..." for m in memories],
                textposition = "top center",
                textfont     = dict(size=9, color="#64748b"),
                marker = dict(
                    size  = [10 + m["access_count"] * 3 for m in memories],
                    color = [m["importance_score"] for m in memories],
                    colorscale = "Viridis",
                    showscale  = True,
                    colorbar   = dict(title="Importance", tickfont=dict(color="#94a3b8")),
                    line       = dict(color="#1e2d3d", width=1)
                )
            ))
            fig_scatter.update_layout(
                **CHART_THEME,
                title  = dict(text="Importance vs Decay Score", font=dict(color="#f1f5f9", size=14)),
                xaxis  = dict(title="Original Importance", gridcolor="#1e2d3d"),
                yaxis  = dict(title="Current Decay Score",  gridcolor="#1e2d3d"),
                height = 300,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:40px; background:#0d1117;
                    border:1px solid #1e2d3d; border-radius:12px; color:#475569;'>
            No memories yet — start chatting to build your memory store
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # ── Summary ───────────────────────────────────────────────
    section_header("Conversation Summary", "Auto-generated every 50 messages")

    if summary:
        st.markdown(f"""
        <div style='background:#0d1117; border:1px solid #1e2d3d; border-left:3px solid #6366f1;
                    border-radius:10px; padding:16px 20px;'>
            <div style='font-size:13px; color:#e2e8f0; line-height:1.7;'>{summary["summary"]}</div>
            <div style='font-size:11px; color:#475569; margin-top:10px;'>
                Covers messages {summary["message_range"]} · Generated {summary["timestamp"][:10]}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='text-align:center; padding:30px; background:#0d1117;
                    border:1px solid #1e2d3d; border-radius:12px; color:#475569; font-size:13px;'>
            Summary will be generated after {config.SUMMARIZE_EVERY_N_MESSAGES} messages
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # ── Decay controls ────────────────────────────────────────
    section_header("Memory Decay", "Archive old low-importance memories to keep the store lean")

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("🗑️ Run Decay Cycle", use_container_width=True):
            with st.spinner("Running decay cycle..."):
                result = run_decay_cycle(session_id)
            st.success(f"✅ Checked {result['checked']} · Kept {result['kept']} · Archived {result['archived']}")
            st.rerun()

    with col_info:
        st.markdown(f"""
        <div style='background:#0d1117; border:1px solid #1e2d3d; border-radius:10px;
                    padding:12px 16px; font-size:12px; color:#64748b; line-height:1.8;'>
            Decay formula: <code style='color:#6366f1'>score = importance × e^(−λ × days_old) × access_bonus</code><br>
            λ = {config.DECAY_LAMBDA} · Threshold = {config.IMPORTANCE_THRESHOLD} · Access bonus = +5% per retrieval
        </div>
        """, unsafe_allow_html=True)

    if archived:
        with st.expander(f"🗄️ Archived Memories ({len(archived)})", expanded=False):
            for mem in archived:
                cat   = mem["category"].upper()
                color = CATEGORY_COLORS.get(cat, "#64748b")
                st.markdown(f"""
                <div style='padding:8px 12px; margin-bottom:6px; border-radius:8px;
                            background:#111827; border-left:3px solid {color}; opacity:0.7;'>
                    <div style='font-size:11px; color:{color}; font-weight:600;'>{cat}</div>
                    <div style='font-size:13px; color:#94a3b8; margin-top:2px;'>{mem["memory_text"]}</div>
                    <div style='font-size:11px; color:#334155; margin-top:2px;'>
                        Archived {mem["archived_at"][:10]}
                    </div>
                </div>
                """, unsafe_allow_html=True)