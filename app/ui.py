import os
import sys
import uuid
import sqlite3
import pandas as pd
import streamlit as st

# Ensure root project directory is importable on Streamlit Cloud
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from app.graph import triage_agent

# Bridge Streamlit Cloud Secrets into os.environ for ChatGroq
if "GROQ_API_KEY" in st.secrets and not os.getenv("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

DB_PATH = os.path.join(ROOT_DIR, "support.db")

def ensure_db_ready():
    if not os.path.exists(DB_PATH):
        try:
            from app import database
            for fn_name in ("init_db", "setup_database", "create_tables", "seed_db"):
                if hasattr(database, fn_name):
                    getattr(database, fn_name)()
        except Exception as e:
            st.sidebar.warning(f"DB init notice: {e}")

ensure_db_ready()

st.set_page_config(
    page_title="Support Ticket Triage & Action Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Support Ticket Triage & Action Agent")
st.caption("Autonomous triage, policy RAG, and backend action execution powered by Groq + LangGraph")

with st.sidebar:
    st.header("System Status")
    if os.getenv("GROQ_API_KEY"):
        st.success("LangGraph Engine: Online (Cloud Direct)")
    else:
        st.error("GROQ_API_KEY Missing")
        st.info("Add `GROQ_API_KEY` in Streamlit App Settings → Secrets.")

    st.divider()
    st.subheader("Quick Sample Presets")
    preset = st.selectbox(
        "Load a test scenario:",
        [
            "Custom Input",
            "Refund Request (Damaged Item)",
            "Technical Bug Report",
            "High-Value / Escalation Case",
        ],
    )

default_email = "alice@example.com"
default_order = "ORD-101"
default_text = ""

if preset == "Refund Request (Damaged Item)":
    default_email = "alice@example.com"
    default_order = "ORD-101"
    default_text = "My headphones arrived yesterday with a cracked earcup. I would like a full refund please."
elif preset == "Technical Bug Report":
    default_email = "bob@example.com"
    default_order = ""
    default_text = "The mobile app crashes immediately with Error 502 whenever I try to export my monthly invoice PDF."
elif preset == "High-Value / Escalation Case":
    default_email = "charlie@example.com"
    default_order = "ORD-105"
    default_text = "I was billed $1,200 twice for our enterprise subscription and our legal team needs this resolved immediately."

tab_triage, tab_db = st.tabs(["📩 Triage Workspace", "🗄️ Live Database Inspector"])

with tab_triage:
    col_form, col_result = st.columns([1, 1.3], gap="large")

    with col_form:
        st.subheader("Submit Support Ticket")
        with st.form("ticket_form"):
            ticket_id = st.text_input("Ticket ID (Optional)", placeholder="Auto-generated if left blank")
            customer_email = st.text_input("Customer Email *", value=default_email)
            order_id = st.text_input("Order ID (Optional)", value=default_order)
            ticket_text = st.text_area("Ticket Message *", value=default_text, height=160)
            submitted = st.form_submit_button("Run Triage Agent", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Agent Analysis & Execution")
        if submitted:
            if not customer_email.strip() or len(ticket_text.strip()) < 5:
                st.warning("Please enter a valid customer email and a message of at least 5 characters.")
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

                        # Normalize Pydantic objects to dicts if needed
                        classification = raw_result.get("classification") or raw_result.get("triage") or {}
                        if hasattr(classification, "model_dump"):
                            classification = classification.model_dump()

                        decision = raw_result.get("decision") or raw_result.get("action_decision") or {}
                        if hasattr(decision, "model_dump"):
                            decision = decision.model_dump()

                        action_label = (
                            decision.get("recommended_action")
                            or decision.get("action_type")
                            or "N/A"
                        )

                        c1, c2, c3 = st.columns(3)
                        c1.metric("Category", str(classification.get("category", "N/A")).title())
                        c2.metric("Urgency", str(classification.get("urgency", "N/A")).upper())
                        c3.metric("Action", str(action_label).replace("_", " ").title())

                        if raw_result.get("execution_result"):
                            st.info(f"**System Action Executed:** {raw_result['execution_result']}")

                        reply_text = (
                            raw_result.get("final_response")
                            or decision.get("draft_reply")
                            or "No response generated."
                        )
                        st.markdown("#### ✉️ Customer Reply Draft")
                        st.success(reply_text)

                        with st.expander("🔍 Agent Execution Trace Logs", expanded=True):
                            logs = raw_result.get("trace_logs", [])
                            if logs:
                                for step in logs:
                                    st.code(step, language="text")
                            else:
                                st.write("Workflow completed cleanly.")

                        with st.expander("📚 Retrieved DB & Policy Context"):
                            st.markdown("**Customer & Order DB Record:**")
                            st.text(str(raw_result.get("db_context") or raw_result.get("customer_context") or "N/A"))
                            st.markdown("**Matched Support Policies (TF-IDF):**")
                            st.markdown(str(raw_result.get("policy_context") or "N/A"))

                        with st.expander("🧾 Raw Structured JSON Output"):
                            st.json({
                                "ticket_id": final_ticket_id,
                                "classification": classification,
                                "decision": decision,
                                "execution_result": raw_result.get("execution_result"),
                                "final_response": reply_text,
                            })
                    except Exception as err:
                        st.error(f"Agent execution error: {err}")
        else:
            st.info("Fill out the ticket form on the left and click **Run Triage Agent** to see the workflow in action.")

with tab_db:
    st.subheader("Live SQLite Records (`support.db`)")
    if st.button("🔄 Refresh Database Tables"):
        st.rerun()

    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)["name"].tolist()

            st.markdown("#### Orders Table")
            if "orders" in tables:
                st.dataframe(pd.read_sql_query("SELECT * FROM orders", conn), use_container_width=True)
            else:
                st.write("No `orders` table found.")

            st.markdown("#### Engineering Tickets Table")
            if "engineering_tickets" in tables:
                st.dataframe(pd.read_sql_query("SELECT * FROM engineering_tickets", conn), use_container_width=True)
            else:
                st.write("No `engineering_tickets` table found.")

            conn.close()
        except Exception as db_err:
            st.error(f"Database read error: {db_err}")
    else:
        st.warning("`support.db` not found yet. Submit a ticket or run `app/database.py` to initialize it.")
