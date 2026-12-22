# 🎫 Autonomous Support Ticket Triage & Action Agent

An end-to-end **Agentic AI workflow system** that ingests customer support tickets, classifies urgency and intent, retrieves customer/order history from SQLite and company policies via local TF-IDF RAG, and autonomously executes schema-validated backend actions—or safely routes high-risk cases to a human review queue.

[![Python](https://shields.io)](https://python.org)
[![LangGraph](https://shields.io)](https://langchain.com)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![Groq](https://shields.io)](https://groq.com)

---

## 🚀 Key Highlights & Engineering Decisions

Unlike basic conversational chatbots that only generate free-form text, this project is built as a **stateful, deterministic-plus-LLM state machine**:

* **Hybrid Deterministic + LLM Graph (`LangGraph`)**: Separates LLM reasoning (`triage_node`, `decide_node`) from deterministic data enrichment (`context_node`). Database lookups and policy searches execute in Python without wasting LLM tokens or risking hallucinated queries.
* **Lightweight Local Policy RAG (`scikit-learn` TF-IDF)**: Uses in-memory TF-IDF vectorization and cosine similarity over `data/support_policies.md` for sub-2ms keyword-accurate policy retrieval with zero external vector-database overhead.
* **Strict Pydantic Guardrails (`TriageClassification` & `ActionDecision`)**: Enforces structured JSON outputs (`with_structured_output`) before any database mutation occurs, eliminating malformed tool arguments.
* **Human-in-the-Loop (HITL) Safety Branch**: Conditionally routes high-value refunds, expired return windows, or ambiguous requests to a `human_review` queue instead of executing automated write actions blindly.
* **Decoupled Architecture & Cloud-Ready UI**: Exposes a REST API via **FastAPI** (`app/main.py`) alongside an interactive **Streamlit** operations dashboard (`ui/app.py`) with live SQLite table inspection.

---

## 🏗️ System Architecture

```text
                       ┌─────────────────────┐
                       │        START        │
                       └──────────┬──────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │      1. triage_node (LLM)       │
                 │  Extracts category, urgency &   │
                 │  summary via Pydantic schema    │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │  2. context_node (Deterministic) │
                 │  • SQLite customer/order lookup │
                 │  • TF-IDF policy retrieval      │
                 └────────────────┬────────────────┘
                                  │
                                  ▼
                 ┌─────────────────────────────────┐
                 │      3. decide_node (LLM)       │
                 │  Evaluates context + policies   │
                 │  Outputs ActionDecision JSON    │
                 └────────────────┬────────────────┘
                                  │
                     ┌────────────┴────────────┐
                     │  route_after_decision   │
                     └────────────┬────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                                                 ▼
┌─────────────────┐                               ┌─────────────────┐
│ execute_action  │                               │  human_review   │
│ Runs DB refund  │                               │ Queues ticket   │
│ or eng ticket   │                               │ for supervisor  │
└────────┬────────┘                               └────────┬────────┘
         │                                                 │
         └────────────────────────┬────────────────────────┘
                                  ▼
                       ┌─────────────────────┐
                       │         END         │
                       └─────────────────────┘
```

---

## 📂 Project Structure

```text
support-triage-agent/
├── app/
│   ├── __init__.py
│   ├── database.py        # SQLite initialization & mock customer/order seeding
│   ├── rag.py             # TF-IDF policy chunking and cosine similarity retriever
│   ├── schemas.py         # Pydantic structured output schemas (TriageClassification, ActionDecision)
│   ├── tools.py           # LangChain @tool functions (lookup, execute_refund, create_engineering_ticket)
│   ├── graph.py           # LangGraph StateGraph workflow, nodes, and conditional routing
│   └── main.py            # FastAPI REST endpoints (POST /triage, GET /tickets/history)
├── data/
│   └── support_policies.md # Company refund windows, SLA thresholds, and escalation rules
├── ui/
│   └── app.py             # Streamlit dashboard with presets, trace logs & live DB inspector
├── requirements.txt       # Python dependencies
└── README.md
```

---

## 🛠️ Local Setup & Execution (Windows / macOS / Linux)

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone https://github.com
cd support-triage-agent

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory and add your [Groq API Key](https://groq.com):
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 4. Initialize the SQLite Database
```bash
python -m app.database
```

### 5. Run the Application

**Option A — Streamlit Dashboard (Standalone Mode):**
```bash
streamlit run ui/app.py
```
Open **`http://localhost:8501`** in your browser.

**Option B — FastAPI REST Server + Swagger Docs:**
```bash
uvicorn app.main:app --reload --port 8000
```
Open **`http://127.0.0`** to test `POST /triage` interactively.

---

## 🧪 Example Test Scenarios

| Scenario | Customer Email | Order ID | Sample Ticket Text | Expected Routing |
| :--- | :--- | :--- | :--- | :--- |
| **Eligible Refund** | `alice@example.com` | `ORD-101` | *"My headphones arrived yesterday with a cracked earcup. I would like a full refund please."* | `auto_refund` → Updates `orders` table in `support.db` |
| **Technical Bug** | `bob@example.com` | `None` | *"The mobile app crashes immediately with Error 502 whenever I try to export my monthly invoice PDF."* | `escalate_engineering` → Logs issue in `engineering_tickets` |
| **High-Value Escalation** | `charlie@example.com` | `ORD-105` | *"I was billed $1,200 twice for our enterprise subscription and our legal team needs this resolved immediately."* | `human_review` → Halts auto-execution & flags supervisor |

---

## 🔮 Future Enhancements
* Migrate SQLite persistence (`app/database.py`) to **PostgreSQL** with SQLAlchemy for multi-worker concurrency.
* Add **LangGraph Checkpointers** (`SqliteSaver` / `PostgresSaver`) to support pause-and-resume supervisor approvals inside the UI.
* Expand retrieval (`app/rag.py`) to hybrid sparse + dense search for multi-thousand-document knowledge bases.
