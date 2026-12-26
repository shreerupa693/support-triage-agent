from typing import Literal, Optional
from pydantic import BaseModel, Field


class TriageClassification(BaseModel):
    category: Literal["Billing", "Technical", "Account", "General"]
    urgency: Literal["Low", "Medium", "High", "Critical"]
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    intent_summary: str


class ActionDecision(BaseModel):
    recommended_action: Literal["refund", "engineering_ticket", "escalate", "general_reply"]
    refund_amount: float = 0.0
    requires_human_approval: bool = False
    reasoning: str
    draft_response: str