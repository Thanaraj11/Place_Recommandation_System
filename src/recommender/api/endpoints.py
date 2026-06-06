from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from datetime import datetime
import logging
import numpy as np

from src.recommender.api.schemas import (
    RecommendationRequest, PlaceRecommendation, WeatherInfo,
    UserProfile, HealthResponse
)
from src.recommender.api.weather_service import WeatherService
from config.settings import settings

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Place Recommender System API",
    description="Hybrid recommendation system for places with weather integration",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables (will be initialized on startup)
recommender = None
places_df = None
user_history_df = None
weather_service = WeatherService()

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global recommender, places_df, user_history_df
    
    logger.info("Starting up API server...")
    
    try:
        # Load pre-trained models and data
        import joblib
        import pandas as pd
        
        # Load data
        places_df = pd.read_csv(f"{settings.processed_data_path}/places.csv")
        user_history_df = pd.read_csv(f"{settings.processed_data_path}/user_history.csv")
        
        # Load models
        feature_engineer = joblib.load(f"{settings.model_path}/feature_engineer.pkl")
        similarity_matrix = np.load(f"{settings.model_path}/similarity_matrix.npy")
        
        # Initialize models
        from src.recommender.models.similarity import PlaceSimilarity
        from src.recommender.models.user_preference import UserPreferenceModel
        from src.recommender.models.weather_impact import WeatherImpactModel
        from src.recommender.models.hybrid_recommender import HybridRecommender
        
        place_similarity = PlaceSimilarity(places_df, similarity_matrix)
        user_preference = UserPreferenceModel(user_history_df, places_df)
        weather_model = WeatherImpactModel()
        
        weights = {
            'weather': settings.weather_weight,
            'user': settings.user_weight,
            'similarity': settings.similarity_weight
        }
        
        recommender = HybridRecommender(places_df, user_preference, place_similarity, weather_model, weights)
        
        logger.info("All models loaded successfully!")
        
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        version="1.0.0"
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if recommender else "degraded",
        timestamp=datetime.now(),
        version="1.0.0"
    )

@app.post("/recommend", response_model=List[PlaceRecommendation])
async def get_recommendations(request: RecommendationRequest):
    """Get place recommendations for a user"""
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    try:
        # Get current weather
        weather = weather_service.get_weather(request.city)
        
        # Generate recommendations
        recommendations_df = recommender.recommend(
            user_id=request.user_id,
            current_weather=weather,
            search_query=request.search_query,
            top_n=request.top_n
        )
        
        if recommendations_df.empty:
            return []
        
        return recommendations_df.to_dict('records')
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/weather/{city}", response_model=WeatherInfo)
async def get_weather(city: str):
    """Get current weather for a city"""
    try:
        weather = weather_service.get_weather(city)
        return WeatherInfo(**weather)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/user/{user_id}/profile", response_model=UserProfile)
async def get_user_profile(user_id: int):
    """Get user profile and preferences"""
    if user_history_df is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        user_data = user_history_df[user_history_df['user_id'] == user_id]
        
        if len(user_data) == 0:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        
        # Get top rated places
        top_places = user_data.nlargest(3, 'rating')[['place_id', 'rating']].to_dict('records')
        
        # Get preferred categories
        merged = user_data.merge(places_df[['place_id', 'place_type']], on='place_id')
        category_avg = merged.groupby('place_type')['rating'].mean().nlargest(3).index.tolist()
        
        return UserProfile(
            user_id=user_id,
            total_reviews=len(user_data),
            avg_rating=round(user_data['rating'].mean(), 2),
            unique_places=user_data['place_id'].nunique(),
            preferred_categories=category_avg,
            top_rated_places=top_places
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/places/search")
async def search_places(
    query: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50)
):
    """Search places by name or type"""
    if places_df is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        mask = (
            places_df['title'].str.lower().str.contains(query.lower(), na=False) |
            places_df['place_type'].str.lower().str.contains(query.lower(), na=False)
        )
        
        results = places_df[mask][['place_id', 'title', 'place_type', 'city', 'avg_rating']]
        results = results.head(limit)
        
        return results.to_dict('records')
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))