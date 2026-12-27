from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph


from pydantic import BaseModel, Field
import app.schemas as schemas
from pydantic import BaseModel
import app.schemas as schemas

TriageOutput = (
    getattr(schemas, "TriageOutput", None)
    or getattr(schemas, "ClassificationOutput", None)
    or getattr(schemas, "TicketClassification", None)
)
DecisionOutput = (
    getattr(schemas, "DecisionOutput", None)
    or getattr(schemas, "TriageDecision", None)
    or getattr(schemas, "ActionDecision", None)
)

if TriageOutput is None:
    class TriageOutput(BaseModel):
        category: str = "general"
        urgency: str = "medium"

if DecisionOutput is None:
    class DecisionOutput(BaseModel):
        recommended_action: str = "general_reply"
        reasoning: str = ""
        refund_amount: float = 0.0
        draft_response: str = "Thank you for contacting support."
        requires_human_approval: bool = False

TriageOutput = getattr(schemas, "TriageOutput", None) or getattr(schemas, "ClassificationOutput", None)
DecisionOutput = getattr(schemas, "DecisionOutput", None)

if TriageOutput is None:
    class TriageOutput(BaseModel):
        category: str = "general"
        urgency: str = "medium"

if DecisionOutput is None:
    class DecisionOutput(BaseModel):
        recommended_action: str = "general_reply"
        reasoning: str = ""
        refund_amount: float = 0.0
        draft_response: str = "Thank you for contacting support."
        requires_human_approval: bool = FalseS

# Optional helpers depending on how your repo modules are structured
try:
    from app.database import (
        create_engineering_ticket,
        create_refund_record,
        get_customer_order_context,
        upsert_support_ticket,
    )
except ImportError:
    create_engineering_ticket = None
    create_refund_record = None
    get_customer_order_context = None
    upsert_support_ticket = None

try:
    from app.rag import retrieve_policy_context
except ImportError:
    retrieve_policy_context = None


class AgentState(TypedDict, total=False):
    ticket_id: str
    customer_email: str
    order_id: Optional[str]
    ticket_text: str

    # Classification & context
    category: str
    urgency: str
    customer_data: str
    policy_context: str

    # Decision & routing
    recommended_action: str
    reasoning: str
    refund_amount: float
    draft_response: str
    requires_human_approval: bool

    # Execution & observability
    execution_result: str
    trace_logs: List[str]


def _append_trace(state: AgentState, message: str) -> List[str]:
    trace = list(state.get("trace_logs") or [])
    trace.append(message)
    return trace


def _get_llm(temperature: float = 0.0) -> ChatGroq:
    model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    return ChatGroq(model=model_name, temperature=temperature)


def classify_node(state: AgentState) -> Dict[str, Any]:
    llm = _get_llm(temperature=0.0).with_structured_output(TriageOutput)
    prompt = f"""
Classify this customer support ticket.
Ticket ID: {state.get("ticket_id", "")}
Customer Email: {state.get("customer_email", "")}
Order ID: {state.get("order_id") or "N/A"}
Message: {state.get("ticket_text", "")}

Return a concise category (e.g. refund, technical, billing, policy, escalation)
and urgency (low, medium, high, critical).
""".strip()

    result: TriageOutput = llm.invoke(prompt)
    category = (getattr(result, "category", None) or "general").strip().lower()
    urgency = (getattr(result, "urgency", None) or "medium").strip().lower()

    trace = _append_trace(state, f"Classified category={category}, urgency={urgency}")
    return {
        "category": category,
        "urgency": urgency,
        "trace_logs": trace,
    }


def context_node(state: AgentState) -> Dict[str, Any]:
    email = (state.get("customer_email") or "").strip()
    order_id = (state.get("order_id") or "").strip() or None
    ticket_text = state.get("ticket_text") or ""

    if callable(get_customer_order_context):
        try:
            customer_data = str(get_customer_order_context(email=email, order_id=order_id))
        except Exception as exc:
            customer_data = f"DB lookup fallback (error: {exc})"
    else:
        customer_data = f"Email={email}, OrderID={order_id or 'None'}"

    if callable(retrieve_policy_context):
        try:
            policy_context = str(retrieve_policy_context(ticket_text))
        except Exception as exc:
            policy_context = f"Policy RAG fallback (error: {exc})"
    else:
        policy_context = (
            "Refunds > ₹5,000 require manual approval. Damaged items are eligible for return/refund."
        )

    trace = _append_trace(
        state,
        f"Loaded context (order_id={order_id or 'none'}, rag_chars={len(policy_context)})",
    )
    return {
        "customer_data": customer_data,
        "policy_context": policy_context,
        "trace_logs": trace,
    }


def decide_node(state: AgentState) -> Dict[str, Any]:
    llm = _get_llm(temperature=0.1).with_structured_output(DecisionOutput)
    prompt = f"""
You are a customer support triage decision engine.
Decide the best action, refund_amount (in INR, 0.0 if not a refund), reasoning,
whether human approval is required, and a polite draft_response.

Rule: Any refund above 5000 INR or major escalation requires human approval.

Ticket ID: {state.get("ticket_id", "")}
Category: {state.get("category", "general")}
Urgency: {state.get("urgency", "medium")}
Message: {state.get("ticket_text", "")}
Customer/Order Context: {state.get("customer_data", "")}
Policy Context: {state.get("policy_context", "")}
""".strip()

    decision: DecisionOutput = llm.invoke(prompt)

    action = (getattr(decision, "recommended_action", None) or "general_reply").strip().lower()
    amount = float(getattr(decision, "refund_amount", 0.0) or 0.0)
    reasoning = getattr(decision, "reasoning", "") or ""
    draft_response = getattr(decision, "draft_response", "") or "Thank you for contacting support."
    requires_approval = bool(getattr(decision, "requires_human_approval", False))

    # Enforce deterministic HITL threshold in code too
    if action in {"escalate", "human_approval_refund"} or (
        action in {"refund", "auto_refund"} and amount > 5000.0
    ):
        requires_approval = True

    trace = list(state.get("trace_logs") or [])
    trace.append(f"Decided action={action}, amount={amount}")

    return {
        "recommended_action": action,
        "reasoning": reasoning,
        "refund_amount": amount,
        "draft_response": draft_response,
        "requires_human_approval": requires_approval,
        "trace_logs": trace,
    }


def route_after_decision(state: AgentState) -> str:
    action = (state.get("recommended_action") or "").lower().strip()
    amount = float(state.get("refund_amount") or 0.0)

    if action in {"escalate", "human_approval_refund"} or (
        action in {"refund", "auto_refund"} and amount > 5000.0
    ):
        return "human_review"
    return "execute_action"


def execute_node(state: AgentState) -> Dict[str, Any]:
    ticket_id = state.get("ticket_id", "")
    email = state.get("customer_email", "")
    order_id = state.get("order_id")
    category = state.get("category", "general")
    urgency = state.get("urgency", "medium")
    action = (state.get("recommended_action") or "general_reply").lower().strip()
    amount = float(state.get("refund_amount") or 0.0)
    draft_response = state.get("draft_response") or ""

    result_msg = f"Logged ticket {ticket_id} with action={action}."

    try:
        if callable(upsert_support_ticket):
            upsert_support_ticket(
                ticket_id=ticket_id,
                customer_email=email,
                order_id=order_id,
                category=category,
                urgency=urgency,
                action=action,
                status="resolved",
                draft_response=draft_response,
            )

        if action in {"refund", "auto_refund"} and callable(create_refund_record):
            create_refund_record(ticket_id=ticket_id, order_id=order_id, amount=amount)
            result_msg = f"Recorded auto-refund of ₹{amount:,.0f} for {order_id or ticket_id}."
        elif action in {"technical", "engineering_ticket", "bug"} and callable(
            create_engineering_ticket
        ):
            create_engineering_ticket(
                ticket_id=ticket_id,
                order_id=order_id,
                urgency=urgency,
                summary=state.get("ticket_text", "")[:240],
            )
            result_msg = f"Created engineering ticket for {ticket_id}."
    except Exception as exc:
        result_msg = f"Execution completed with DB warning: {exc}"

    trace = _append_trace(state, f"Executed action={action} -> {result_msg}")
    return {
        "requires_human_approval": False,
        "execution_result": result_msg,
        "trace_logs": trace,
    }


def human_review_node(state: AgentState) -> Dict[str, Any]:
    ticket_id = state.get("ticket_id", "")
    email = state.get("customer_email", "")
    order_id = state.get("order_id")
    category = state.get("category", "escalation")
    urgency = state.get("urgency", "high")
    action = state.get("recommended_action", "escalate")
    amount = float(state.get("refund_amount") or 0.0)
    draft_response = state.get("draft_response") or ""

    try:
        if callable(upsert_support_ticket):
            upsert_support_ticket(
                ticket_id=ticket_id,
                customer_email=email,
                order_id=order_id,
                category=category,
                urgency=urgency,
                action=action,
                status="pending_human_approval",
                draft_response=draft_response,
            )
    except Exception:
        pass

    trace = list(state.get("trace_logs") or [])
    trace.append("Paused at human_review_node (approval required)")

    return {
        "requires_human_approval": True,
        "execution_result": (
            f"PAUSED: Refund > ₹5,000 or escalation requires human approval "
            f"(Amount: ₹{amount:,.0f})."
        ),
        "trace_logs": trace,
    }


def build_triage_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("classify", classify_node)
    workflow.add_node("context", context_node)
    workflow.add_node("decide", decide_node)
    workflow.add_node("execute_action", execute_node)
    workflow.add_node("human_review", human_review_node)

    workflow.set_entry_point("classify")
    workflow.add_edge("classify", "context")
    workflow.add_edge("context", "decide")

    workflow.add_conditional_edges(
        "decide",
        route_after_decision,
        {
            "human_review": "human_review",
            "execute_action": "execute_action",
        },
    )

    workflow.add_edge("execute_action", END)
    workflow.add_edge("human_review", END)

    return workflow.compile()


triage_agent = build_triage_graph()