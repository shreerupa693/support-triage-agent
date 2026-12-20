import uuid
import sqlite3
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.graph import triage_agent
from app.database import DB_PATH

app = FastAPI(
    title="Support Ticket Triage & Action Agent API",
    description="Autonomous customer support triage, policy RAG, and action execution service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TicketRequest(BaseModel):
    ticket_id: Optional[str] = Field(default=None, description="Optional custom ticket ID")
    customer_email: str = Field(..., description="Customer's registered email address")
    order_id: Optional[str] = Field(default=None, description="Related order ID, if applicable")
    ticket_text: str = Field(..., min_length=5, description="The customer's support message")


class TicketResponse(BaseModel):
    ticket_id: str
    classification: dict
    db_context: str
    policy_context: str
    decision: dict
    execution_result: Optional[str]
    final_response: str
    trace_logs: List[str]


@app.get("/")
def health_check():
    return {"status": "online", "service": "Support Triage Agent"}


@app.post("/triage", response_model=TicketResponse)
def process_ticket(request: TicketRequest):
    generated_id = request.ticket_id or f"TKT-{uuid.uuid4().hex[:6].upper()}"

    initial_state = {
        "ticket_id": generated_id,
        "customer_email": request.customer_email,
        "order_id": request.order_id,
        "ticket_text": request.ticket_text,
        "classification": None,
        "db_context": None,
        "policy_context": None,
        "decision": None,
        "execution_result": None,
        "final_response": None,
        "trace_logs": [],
    }

    try:
        final_state = triage_agent.invoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")

    return TicketResponse(
        ticket_id=final_state["ticket_id"],
        classification=final_state["classification"],
        db_context=final_state["db_context"] or "No database record found.",
        policy_context=final_state["policy_context"] or "No matching policies found.",
        decision=final_state["decision"],
        execution_result=final_state.get("execution_result"),
        final_response=final_state["final_response"],
        trace_logs=final_state.get("trace_logs", []),
    )


@app.get("/tickets/history")
def get_recent_records():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM orders LIMIT 10")
        orders = [dict(row) for row in cursor.fetchall()]

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='engineering_tickets'")
        eng_tickets = []
        if cursor.fetchone():
            cursor.execute("SELECT * FROM engineering_tickets ORDER BY rowid DESC LIMIT 10")
            eng_tickets = [dict(row) for row in cursor.fetchall()]

        conn.close()
        return {"orders": orders, "engineering_tickets": eng_tickets}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database read error: {str(e)}")
