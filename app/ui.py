import os
import sys
import uuid
import sqlite3
import pandas as pd
import streamlit as st

# Ensure root project directory is importable locally and on Streamlit Cloud
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from app.graph import triage_agent

# Bridge Streamlit Cloud Secrets into os.environ for ChatGroq
if "GROQ_API_KEY" in st.secrets and not os.getenv("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

DB_PATH = os.path.join(ROOT_DIR, "support.db")


def ensure_db_ready() -> None:
    if not os.path.exists(DB_PATH):
        try:
            from app import database

            for fn_name in ("init_db", "setup_database", "create_tables", "seed_db"):
                if hasattr(database, fn_name):
                    getattr(database, fn_name)()
        except Exception as exc:
            st.sidebar.warning(f"DB init notice: {exc}")


ensure_db_ready()

st.set_page_config(
    page_title="Support Ticket Triage & Action Agent",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            color: #f8fafc;
            margin-bottom: 1rem;
        }
        .hero-title { font-size: 1.55rem; font-weight: 700; margin: 0 0 0.25rem 0; }
        .hero-sub { color: #cbd5e1; font-size: 0.95rem; margin: 0; }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.5rem;
            background: rgba(255, 255, 255, 0.12);
            color: #e2e8f0;
        }
        div[data-testid="stMetric"] {
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: #f8fafc !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Support Ticket Triage &amp; Action Agent</div>
        <div class="hero-sub">
            Autonomous LangGraph triage, SQLite order verification, TF-IDF policy RAG,
            human-in-the-loop approval gates, and audit traces.
        </div>
        <span class="pill">Groq + LangGraph</span>
        <span class="pill">Policy RAG</span>
        <span class="pill">HITL Guardrail</span>
        <span class="pill">SQLite Audit</span>
    </div>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Custom Input": (
        "shreerupa693@gmail.com",
        "",
        "",
    ),
    "Refund Request (Damaged Item)": (
        "alice@example.com",
        "ORD-101",
        "My headphones arrived yesterday with a cracked earcup. I would like a full refund please.",
    ),
    "Technical Bug Report": (
        "bob@example.com",
        "ORD-102",
        "The mobile app crashes immediately with Error 502 whenever I try to open settings.",
    ),
    "High-Value / Escalation Case": (
        "charlie@example.com",
        "ORD-105",
        "I was billed twice for our enterprise subscription and need an immediate ₹12,000 refund.",
    ),
    "General Policy Query": (
        "dana@example.com",
        "",
        "What is your return policy for damaged electronics?",
    ),
}

with st.sidebar:
    st.header("System Status")
    if os.getenv("GROQ_API_KEY"):
        st.success("LangGraph Engine: Online")
    else:
        st.error("GROQ_API_KEY Missing")
        st.info("Add `GROQ_API_KEY` in `.env` or Streamlit Secrets.")

    st.divider()
    st.subheader("Quick Sample Presets")
    preset = st.selectbox("Load a test scenario:", list(PRESETS.keys()))
    default_email, default_order, default_text = PRESETS[preset]

tab_triage, tab_db = st.tabs(["Triage Workspace", "Live Database Inspector"])

with tab_triage:
    col_form, col_result = st.columns([1, 1.35], gap="large")

    with col_form:
        st.subheader("Submit Support Ticket")
        with st.form("ticket_form"):
            ticket_id = st.text_input(
                "Ticket ID (Optional)",
                placeholder="Auto-generated if left blank",
            )
            customer_email = st.text_input("Customer Email *", value=default_email)
            order_id = st.text_input("Order ID (Optional)", value=default_order)
            ticket_text = st.text_area(
                "Ticket Message *",
                value=default_text,
                height=165,
            )
            submitted = st.form_submit_button(
                "Run Triage Agent",
                type="primary",
                use_container_width=True,
            )

    with col_result:
        st.subheader("Agent Analysis & Execution")

        if not submitted:
            st.info(
                "Pick a preset on the left or enter a ticket, then click **Run Triage Agent**."
            )
        elif not customer_email.strip() or len(ticket_text.strip()) < 5:
            st.warning(
                "Please enter a valid customer email and a message of at least 5 characters."
            )
        else:
            final_ticket_id = ticket_id.strip() or f"TKT-{uuid.uuid4().hex[:6].upper()}"
            initial_state = {
                "ticket_id": final_ticket_id,
                "customer_email": customer_email.strip(),
                "order_id": order_id.strip() or None,
                "ticket_text": ticket_text.strip(),
                "trace_logs": [],
            }

            with st.spinner("Running LangGraph triage workflow..."):
                try:
                    raw_result = triage_agent.invoke(initial_state)

                    category = raw_result.get("category") or "General"
                    urgency = raw_result.get("urgency") or "Medium"
                    action = (
                        raw_result.get("recommended_action")
                        or raw_result.get("action_type")
                        or (
                            "human_review"
                            if raw_result.get("requires_human_approval")
                            else "general_reply"
                        )
                    )
                    execution_result = (
                        raw_result.get("execution_result") or "No DB write executed."
                    )
                    reply_text = (
                        raw_result.get("draft_response")
                        or raw_result.get("draft_reply")
                        or raw_result.get("final_response")
                        or "No response generated."
                    )
                    refund_amt = float(raw_result.get("refund_amount") or 0.0)
                    needs_approval = bool(
                        raw_result.get("requires_human_approval", False)
                        or (action in {"refund", "auto_refund"} and refund_amt > 5000.0)
                        or action in {"escalate", "human_approval_refund"}
                    )

                    if needs_approval:
                        st.warning(
                            f"⚠️ Human-in-the-Loop Gate Triggered: Paused for manual approval "
                            f"(Amount: ₹{refund_amt:,.0f})."
                        )

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Category", str(category).title())
                    m2.metric("Urgency", str(urgency).upper())
                    m3.metric("Action", str(action).replace("_", " ").title())

                    st.info(f"**System Action Executed:** {execution_result}")

                    st.markdown("#### Customer Reply Draft")
                    st.success(reply_text)

                    with st.expander("Agent Execution Trace Logs", expanded=True):
                        logs = raw_result.get("trace_logs") or []
                        if logs:
                            for idx, step in enumerate(logs, start=1):
                                st.code(f"{idx}. {step}", language="text")
                        else:
                            st.caption("No trace_logs returned by graph nodes yet.")

                    with st.expander("Retrieved DB & Policy Context"):
                        st.markdown("**Customer & Order DB Record:**")
                        db_context = (
                            raw_result.get("customer_data")
                            or raw_result.get("db_context")
                            or "No DB context returned."
                        )
                        st.text(str(db_context))

                        st.markdown("**Matched Support Policies (TF-IDF):**")
                        st.markdown(
                            str(raw_result.get("policy_context") or "No policy context returned.")
                        )

                    with st.expander("Raw State Payload (Debug)", expanded=False):
                        st.json(
                            {
                                "ticket_id": final_ticket_id,
                                "category": category,
                                "urgency": urgency,
                                "order_id": raw_result.get("order_id"),
                                "recommended_action": action,
                                "refund_amount": refund_amt,
                                "requires_human_approval": needs_approval,
                                "execution_result": execution_result,
                                "draft_response": reply_text,
                            }
                        )

                except Exception as err:
                    st.exception(err)

with tab_db:
    st.subheader("Live SQLite Records (`support.db`)")
    if "db_refreshes" not in st.session_state:
        st.session_state.db_refreshes = 0

    if st.button("Refresh Database Tables"):
        st.session_state.db_refreshes += 1

    st.caption(f"Refreshes: {st.session_state.db_refreshes}")

    if os.path.exists(DB_PATH):
        try:
            with sqlite3.connect(DB_PATH) as conn:
                tables = pd.read_sql_query(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;",
                    conn,
                )["name"].tolist()

                if not tables:
                    st.info("Connected to `support.db`, but no tables exist yet.")

                for table_name in tables:
                    st.markdown(f"#### `{table_name}`")
                    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
                    st.dataframe(df, use_container_width=True)
        except Exception as db_err:
            st.error(f"Database read error: {db_err}")
    else:
        st.warning("`support.db` not found yet. Submit a ticket or initialize the DB.")