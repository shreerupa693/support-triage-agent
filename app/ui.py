import requests
import pandas as pd
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Support Ticket Triage & Action Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Support Ticket Triage & Action Agent")
st.caption("Autonomous triage, policy RAG, and backend action execution powered by Groq + LangGraph + FastAPI")

with st.sidebar:
    st.header("System Status")
    try:
        health = requests.get(f"{API_BASE_URL}/", timeout=2)
        if health.status_code == 200:
            st.success("FastAPI Backend: Online")
        else:
            st.error("FastAPI Backend: Error")
    except requests.exceptions.RequestException:
        st.error("FastAPI Backend: Offline")
        st.info("Run: `uvicorn app.main:app --reload --port 8000`")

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
                payload = {
                    "ticket_id": ticket_id.strip() or None,
                    "customer_email": customer_email.strip(),
                    "order_id": order_id.strip() or None,
                    "ticket_text": ticket_text.strip(),
                }

                with st.spinner("Running LangGraph triage workflow..."):
                    try:
                        res = requests.post(f"{API_BASE_URL}/triage", json=payload, timeout=30)
                        if res.status_code == 200:
                            data = res.json()

                            c1, c2, c3 = st.columns(3)
                            c1.metric("Category", str(data["classification"].get("category", "N/A")).title())
                            c2.metric("Urgency", str(data["classification"].get("urgency", "N/A")).upper())
                            c3.metric("Action", str(data["decision"].get("action_type", "N/A")).replace("_", " ").title())

                            if data.get("execution_result"):
                                st.info(f"**System Action Executed:** {data['execution_result']}")

                            st.markdown("#### ✉️ Customer Reply Draft")
                            st.success(data["final_response"])

                            with st.expander("🔍 Agent Execution Trace Logs", expanded=True):
                                for step in data.get("trace_logs", []):
                                    st.code(step, language="text")

                            with st.expander("📚 Retrieved DB & Policy Context"):
                                st.markdown("**Customer & Order DB Record:**")
                                st.text(data["db_context"])
                                st.markdown("**Matched Support Policies (TF-IDF):**")
                                st.markdown(data["policy_context"])

                            with st.expander("🧾 Raw Structured JSON Output"):
                                st.json(data)
                        else:
                            st.error(f"Backend returned {res.status_code}: {res.text}")
                    except requests.exceptions.RequestException as err:
                        st.error(f"Could not connect to FastAPI backend: {err}")
        else:
            st.info("Fill out the ticket form on the left and click **Run Triage Agent** to see the workflow in action.")

with tab_db:
    st.subheader("Live SQLite Records (`support.db`)")
    if st.button("🔄 Refresh Database Tables"):
        st.rerun()

    try:
        hist_res = requests.get(f"{API_BASE_URL}/tickets/history", timeout=5)
        if hist_res.status_code == 200:
            hist_data = hist_res.json()

            st.markdown("#### Orders Table")
            if hist_data.get("orders"):
                st.dataframe(pd.DataFrame(hist_data["orders"]), use_container_width=True)
            else:
                st.write("No orders found.")

            st.markdown("#### Engineering Tickets Table")
            if hist_data.get("engineering_tickets"):
                st.dataframe(pd.DataFrame(hist_data["engineering_tickets"]), use_container_width=True)
            else:
                st.write("No engineering tickets logged yet.")
        else:
            st.error("Failed to fetch database history.")
    except requests.exceptions.RequestException:
        st.warning("Start the FastAPI backend to inspect live database records.")
