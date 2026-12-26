import os
from typing import TypedDict, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from app.schemas import TriageClassification, ActionDecision
from app.rag import query_policies
from app.tools import (
    lookup_customer_and_order,
    execute_refund,
    create_engineering_ticket,
)

# 1. Load environment variables (GROQ_API_KEY)
load_dotenv()

# 2. Initialize Groq LLM and Policy Retriever
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_retries=2,
    api_key=os.getenv("GROQ_API_KEY")
)

# Create structured-output wrappers using your Day 2 Pydantic schemas
classifier_llm = llm.with_structured_output(TriageClassification)
decision_llm = llm.with_structured_output(ActionDecision)

# Instantiate the local TF-IDF retriever
def execute_node(state: AgentState) -> dict:
    action = (state.get("recommended_action") or "").lower().strip()

    if action == "refund":
        res = execute_refund.invoke({
            "order_id": state.get("order_id") or "",
            "amount": state.get("refund_amount") or 0.0,
            "reason": state.get("reasoning") or "Approved per support policy",
        })
    elif action == "engineering_ticket":
        res = create_engineering_ticket.invoke({
            "ticket_id": state["ticket_id"],
            "summary": state["ticket_text"],
            "urgency": state.get("urgency") or "medium",
        })
    else:
        res = "No database action required; standard reply drafted."

    return {"execution_result": res, "requires_human_approval": False}


# 3. Define the Shared State (Memory passed between nodes)
class AgentState(TypedDict):
    ticket_id: str
    customer_email: str
    ticket_text: str
    # Populated by Node 1 (classify_node)
    category: Optional[str]
    urgency: Optional[str]
    order_id: Optional[str]
    # Populated by Node 2 (context_node)
    customer_data: Optional[str]
    policy_context: Optional[str]
    # Populated by Node 3 (decide_node)
    recommended_action: Optional[str]
    reasoning: Optional[str]
    refund_amount: Optional[float]
    draft_response: Optional[str]
    # Populated by Node 4 (execute_node)
    execution_result: Optional[str]
    requires_human_approval: bool


# 4. Node 1: Triage & Entity Extraction
def classify_node(state: AgentState) -> dict:
    prompt = f"""
    Analyze the following customer support ticket.
    Classify its category, urgency, and extract any order ID if mentioned.
    
    Ticket Text: {state['ticket_text']}
    """
    result: TriageClassification = classifier_llm.invoke(prompt)
    return {
        "category": result.category,
        "urgency": result.urgency,
        "order_id": result.order_id,
    }


# 5. Node 2: Context Gathering (Database Lookup + Local TF-IDF RAG)
def context_node(state: AgentState) -> dict:
    # Fetch customer & order history from SQLite
    customer_info = lookup_customer_and_order.invoke({
        "customer_id": state["customer_email"],
        "order_id": state.get("order_id") or "",
    })
    # Retrieve relevant policy rules via scikit-learn TF-IDF
    policies = query_policies(state["ticket_text"], k=2)

    return {
        "customer_data": customer_info,
        "policy_context": policies,
    }


# 6. Node 3: Policy Reasoning & Action Decision
def decide_node(state: AgentState) -> dict:
    prompt = f"""
    You are an autonomous customer support resolution agent.
    Based strictly on the company policies and customer data below, decide the exact next action.
    
    --- COMPANY POLICIES ---
    {state['policy_context']}
    
    --- CUSTOMER & ORDER DATA ---
    {state['customer_data']}
    
    --- TICKET DETAILS ---
    Ticket ID: {state['ticket_id']}
    Category: {state['category']}
    Urgency: {state['urgency']}
    Message: {state['ticket_text']}
    """
    decision: ActionDecision = decision_llm.invoke(prompt)
    return {
        "recommended_action": decision.recommended_action,
        "reasoning": decision.reasoning,
        "refund_amount": getattr(decision,"refund_amount",0.0),
        "draft_response": decision.draft_response
    }


# 7. Conditional Router: Decide whether to execute automatically or pause for human approval
def route_after_decision(state: AgentState) -> str:
    action = state.get("recommended_action")
    amount = state.get("refund_amount") or 0.0

    # Guardrail: Refunds over $50 or explicit escalations require human review
    if action == "escalate" or (action == "refund" and amount > 50.0):
        return "human_review"
    return "execute_action"


# 8. Node 4A: Autonomous Tool Execution
def execute_node(state: AgentState) -> dict:
    action = state.get("recommended_action")

    if action == "refund":
        res = execute_refund.invoke({
            "order_id":decision.get("order_id"),
         
            "amount":getattr("decision,refund_amount", 0.0),
            "reason":decision.get("reason", "Approved per support policy"),
        })
    elif action == "engineering_ticket":
        res = create_engineering_ticket.invoke({
            "ticket_id":state["ticket_id"],
            "summary":decision.get("issue_summary", state["ticket_text"]),
            "urgency":state.get("urgency", "medium"),
        })
    else:
        res = "No database action required; standard reply drafted."

    return {
        "execution_result": res,
        "requires_human_approval": False,
    }


# 9. Node 4B: Human-in-the-Loop Escalation Flag
def human_review_node(state: AgentState) -> dict:
    return {
        "execution_result": "PAUSED: Flagged for human agent approval before executing action.",
        "requires_human_approval": True,
    }


# 10. Compile the LangGraph State Machine
workflow = StateGraph(AgentState)

workflow.add_node("classify", classify_node)
workflow.add_node("gather_context", context_node)
workflow.add_node("decide", decide_node)
workflow.add_node("execute_action", execute_node)
workflow.add_node("human_review", human_review_node)

# Define execution edges
workflow.set_entry_point("classify")
workflow.add_edge("classify", "gather_context")
workflow.add_edge("gather_context", "decide")

# Conditional branching after decision
workflow.add_conditional_edges(
    "decide",
    route_after_decision,
    {
        "execute_action": "execute_action",
        "human_review": "human_review",
    },
)

workflow.add_edge("execute_action", END)
workflow.add_edge("human_review", END)

# Export compiled runnable graph
triage_agent = workflow.compile()
