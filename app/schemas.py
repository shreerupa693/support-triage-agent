from typing import Literal, Optional
from pydantic import BaseModel, Field

class TriageClassification(BaseModel):
    category: Literal["Billing", "Technical", "Account", "General"] = Field(
        description="The primary department category for the support ticket."
    )
    urgency: Literal["Low", "Medium", "High", "Critical"] = Field(
        description="Urgency level based on business impact and customer tone."
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Extracted customer ID (e.g., CUST-101) if mentioned in the ticket."
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Extracted order ID (e.g., ORD-5001) if mentioned in the ticket."
    )
    intent_summary: str = Field(
        description="A concise one-sentence summary of what the customer is asking for."
    )

class ActionDecision(BaseModel):
    recommended_action: Literal["auto_refund", "human_approval_refund", "escalate_engineering", "general_reply"] = Field(
        description="The exact action the agent should take based on company policy."
    )
    requires_human_approval: bool = Field(
        description="True if the action requires manager sign-off (e.g., refund >= 4000, expired window, VIP complaint, or P1 bug)."
    )
    reasoning: str = Field(
        description="Step-by-step explanation referencing the retrieved policy and order details."
    )
    draft_reply: str = Field(
        description="Polite, clear response message to send to the customer."
    )
    
    draft_response: str = Field(description="The final polite message to send to the customer")