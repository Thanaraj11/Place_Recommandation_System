import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class RecommendationResult:
    """Data class for recommendation results"""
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
    
    def to_dict(self) -> Dict:
        return asdict(self)

class HybridRecommender:
    """Main hybrid recommendation engine combining multiple signals"""
    
    def __init__(self, places_df: pd.DataFrame, user_preference, 
                 place_similarity, weather_model, weights: Optional[Dict] = None):
        self.places_df = places_df.reset_index(drop=True)
        self.user_pref = user_preference
        self.place_sim = place_similarity
        self.weather_model = weather_model
        
        self.weights = weights or {
            'weather': 0.35,
            'user': 0.35,
            'similarity': 0.30
        }
        
        logger.info(f"Initialized HybridRecommender with weights: {self.weights}")
    
    def recommend(self, user_id: int, current_weather: Dict, 
                  search_query: Optional[str] = None, 
                  top_n: int = 10) -> pd.DataFrame:
        """Generate top-N recommendations for a user"""
        
        # Filter places based on search query
        filtered_places = self._filter_places(search_query)
        
        if len(filtered_places) == 0:
            logger.warning(f"No places found for query: {search_query}")
            return pd.DataFrame()
        
        recommendations = []
        
        for _, place in filtered_places.iterrows():
            scores = self._calculate_scores(place, user_id, current_weather)
            
            recommendations.append(RecommendationResult(
                place_id=int(place['place_id']),
                name=str(place['title']),
                place_type=str(place['place_type']),
                indoor_outdoor=str(place['indoor_outdoor']),
                rating=float(round(place['avg_rating'], 1)),
                price=str(place['price_level']),
                **scores
            ))
        
        # Sort by hybrid score and return top N
        results = sorted(recommendations, key=lambda x: x.hybrid_score, reverse=True)[:top_n]
        
        logger.info(f"Generated {len(results)} recommendations for user {user_id}")
        return pd.DataFrame([r.to_dict() for r in results])
    
    def _filter_places(self, search_query: Optional[str]) -> pd.DataFrame:
        """Apply search filter if provided"""
        if not search_query:
            return self.places_df.copy()
        
        search_query_lower = search_query.lower()
        
        mask = (
            self.places_df['title'].str.lower().str.contains(search_query_lower, na=False) |
            self.places_df['place_type'].str.lower().str.contains(search_query_lower, na=False) |
            self.places_df['city'].str.lower().str.contains(search_query_lower, na=False)
        )
        
        filtered = self.places_df[mask].copy()
        
        if len(filtered) == 0:
            logger.warning(f"No matches for '{search_query}', returning all places")
            return self.places_df.copy()
        
        return filtered
    
    def _calculate_scores(self, place: pd.Series, user_id: int, 
                         weather: Dict) -> Dict[str, float]:
        """Calculate individual and hybrid scores"""
        # Weather score (0-10)
        weather_factor = self.weather_model.get_weather_factor(
            weather['condition'],
            place['indoor_outdoor'],
            place['place_type']
        )
        weather_score = min(10.0, weather_factor * 5)
        
        # User score (0-10)
        user_rating = self.user_pref.get_user_rating_for_place(user_id, place['place_id'])
        if user_rating:
            user_score = user_rating * 2
        else:
            predicted = self.user_pref.predict_user_rating(user_id, place['place_id'], self.place_sim)
            user_score = predicted * 2
        
        # Similarity score (0-10)
        user_liked = self.user_pref.user_history[
            (self.user_pref.user_history['user_id'] == user_id) &
            (self.user_pref.user_history['rating'] >= 4)
        ]['place_id'].values
        
        if len(user_liked) > 0:
            similarities = [self.place_sim.get_similarity_score(liked, place['place_id']) 
                          for liked in user_liked[:10]]
            similarity_score = np.mean(similarities) * 10
        else:
            similarity_score = 5.0
        
        # Hybrid score
        hybrid_score = (
            self.weights['weather'] * weather_score +
            self.weights['user'] * user_score +
            self.weights['similarity'] * similarity_score
        )
        
        return {
            'weather_score': round(weather_score, 1),
            'user_score': round(user_score, 1),
            'similarity_score': round(similarity_score, 1),
            'hybrid_score': round(hybrid_score, 1)
        }
    
    def explain_recommendation(self, user_id: int, place_id: int, 
                              current_weather: Dict) -> str:
        """Generate explanation for a recommendation"""
        place = self.places_df[self.places_df['place_id'] == place_id]
        
        if len(place) == 0:
            return f"Place {place_id} not found"
        
        place = place.iloc[0]
        scores = self._calculate_scores(place, user_id, current_weather)
        
        explanation = f"""
{'='*60}
📍 {place['title']} ({place['place_type'].upper()})
{'='*60}
🌤️ Weather Suitability: {scores['weather_score']:.1f}/10
   → Perfect for {current_weather['condition']} weather
   → {place['indoor_outdoor'].upper()} location

👤 Based on your history: {scores['user_score']:.1f}/10

🔄 Similar to places you like: {scores['similarity_score']:.1f}/10

⭐ Rating: {place['avg_rating']:.1f}/5.0 | 💰 Price: {place['price_level']}
{'='*60}
"""
        return explanation