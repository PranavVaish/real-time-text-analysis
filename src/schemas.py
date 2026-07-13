"""
src/schemas.py
Shared Pydantic models used across producer, consumer, and simulator.
"""
from pydantic import BaseModel, Field

class FeedbackMessage(BaseModel):
    feedback_id: str = Field(..., min_length=1, max_length=100)
    text:        str = Field(..., min_length=1, max_length=5000)
    source:      str = Field(..., min_length=1, max_length=100)
    timestamp:   str = Field(..., min_length=1)