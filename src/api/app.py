"""
FastAPI application for serving recommendations.

Provides REST endpoints for recommendations, item lookup, and feedback.
"""

from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.dto import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ItemMetadata,
    RecommendationItem,
    RecommendationResponse,
)
from src.api.service import get_service
from src.api.storage import Storage
from src.config import load_config

# Initialize FastAPI app
app = FastAPI(
    title="RecSys-BERT-ALS API",
    description="Hybrid recommendation system with ALS and BERT",
    version="0.1.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
service = None
storage = None


@app.on_event("startup")
async def startup_event():
    """Initialize service and storage on startup."""
    global service, storage

    # Load configuration
    config = load_config()

    # Initialize service
    service = get_service()

    # Initialize storage
    storage = Storage(items_path=config.paths.items_processed)


@app.get("/", tags=["root"])
async def root():
    """Root endpoint."""
    return {
        "message": "RecSys-BERT-ALS API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        models_loaded=service is not None,
    )


@app.get(
    "/users/{user_id}/recommendations",
    response_model=RecommendationResponse,
    tags=["recommendations"],
)
async def get_recommendations(
    user_id: str,
    k: int = Query(default=20, ge=1, le=1000, description="Number of recommendations"),
    strategy: str = Query(
        default="hybrid",
        pattern="^(hybrid|als|content)$",
        description="Recommendation strategy",
    ),
    alpha: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Blending weight (0=content, 1=ALS)",
    ),
    exclude_seen: bool = Query(default=True, description="Exclude already-seen items"),
):
    """
    Get personalized recommendations for a user.

    - **user_id**: User identifier
    - **k**: Number of recommendations (1-1000)
    - **strategy**: Recommendation strategy (hybrid, als, or content)
    - **alpha**: Blending weight for hybrid (0=content-only, 1=ALS-only)
    - **exclude_seen**: Whether to exclude already-interacted items
    """
    if service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        # Get recommendations
        recs_df = service.get_recommendations(
            user_id=user_id,
            k=k,
            strategy=strategy,
            alpha=alpha,
            exclude_seen=exclude_seen,
        )

        # Enrich with item metadata
        recommendations = []
        for _, row in recs_df.iterrows():
            item_id = row["item_id"]
            item_meta = storage.get_item(item_id)

            rec_item = RecommendationItem(
                item_id=item_id,
                title=item_meta.get("title") if item_meta else None,
                category=item_meta.get("category") if item_meta else None,
                als_score=float(row["als_score"]),
                content_score=float(row["content_score"]),
                hybrid_score=float(row["hybrid_score"]),
            )
            recommendations.append(rec_item)

        return RecommendationResponse(
            user_id=user_id,
            strategy=strategy,
            k=k,
            recommendations=recommendations,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")


@app.get("/items/{item_id}", response_model=ItemMetadata, tags=["items"])
async def get_item(item_id: str):
    """
    Get item metadata by ID.

    - **item_id**: Item identifier
    """
    if storage is None:
        raise HTTPException(status_code=503, detail="Storage not initialized")

    item = storage.get_item(item_id)

    if item is None:
        raise HTTPException(status_code=404, detail=f"Item not found: {item_id}")

    return ItemMetadata(
        item_id=item["item_id"],
        title=item.get("title", ""),
        description=item.get("description", ""),
        category=item.get("category"),
    )


@app.post(
    "/users/{user_id}/feedback",
    response_model=FeedbackResponse,
    tags=["feedback"],
)
async def submit_feedback(user_id: str, feedback: FeedbackRequest):
    """
    Submit user feedback (click, purchase, etc.).

    - **user_id**: User identifier
    - **item_id**: Item identifier
    - **action**: Action type (click, purchase, view)
    """
    if storage is None:
        raise HTTPException(status_code=503, detail="Storage not initialized")

    try:
        success = storage.add_feedback(user_id, feedback.item_id, feedback.action)

        if success:
            return FeedbackResponse(
                user_id=user_id,
                item_id=feedback.item_id,
                action=feedback.action,
                status="recorded",
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to record feedback")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error recording feedback: {str(e)}")


@app.post("/cache/clear", tags=["admin"])
async def clear_cache():
    """Clear recommendation cache (admin endpoint)."""
    if service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    service.clear_cache()
    return {"status": "cache cleared"}


# For local development
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

