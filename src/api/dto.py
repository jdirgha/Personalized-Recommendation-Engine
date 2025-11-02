"""
Data Transfer Objects (DTOs) for API requests and responses.

Defines Pydantic models for request/response validation.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    """Request model for recommendations (query params)."""

    k: int = Field(default=20, ge=1, le=1000, description="Number of recommendations")
    strategy: str = Field(default="hybrid", pattern="^(hybrid|als|content)$")
    alpha: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Blending weight for hybrid (0=content, 1=ALS)",
    )


class RecommendationItem(BaseModel):
    """Single recommendation item."""

    item_id: str
    title: Optional[str] = None
    category: Optional[str] = None
    als_score: float
    content_score: float
    hybrid_score: float


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""

    user_id: str
    strategy: str
    k: int
    recommendations: List[RecommendationItem]


class ItemMetadata(BaseModel):
    """Item metadata response."""

    item_id: str
    title: str
    description: str
    category: Optional[str] = None


class FeedbackRequest(BaseModel):
    """Feedback submission request."""

    item_id: str
    action: str = Field(pattern="^(click|purchase|view)$")


class FeedbackResponse(BaseModel):
    """Feedback submission response."""

    user_id: str
    item_id: str
    action: str
    status: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    models_loaded: bool

