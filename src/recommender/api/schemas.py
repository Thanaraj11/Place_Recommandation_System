from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime

class RecommendationRequest(BaseModel):
    """Request model for recommendations"""
    user_id: int = Field(..., description="User ID", ge=1)
    city: str = Field("New York", description="City name")
    search_query: Optional[str] = Field(None, description="Optional search filter")
    top_n: int = Field(10, description="Number of recommendations", ge=1, le=50)
    
    @validator('city')
    def validate_city(cls, v):
        if not v or not v.strip():
            return "New York"
        return v.strip()

class PlaceRecommendation(BaseModel):
    """Recommendation response model"""
    place_id: int
    name: str
    place_type: str
    indoor_outdoor: str
    rating: float
    price: str
    weather_score: float
    user_score: float
    similarity_score: float
    hybrid_score: float

class WeatherInfo(BaseModel):
    """Weather information model"""
    condition: str
    temperature: float
    city: str
    source: str
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None

class UserProfile(BaseModel):
    """User profile model"""
    user_id: int
    total_reviews: int
    avg_rating: float
    unique_places: int
    preferred_categories: List[str]
    top_rated_places: List[dict]

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    version: str