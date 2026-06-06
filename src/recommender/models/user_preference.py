import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict, List

logger = logging.getLogger(__name__)

class UserPreferenceModel:
    """User preference modeling and rating prediction"""
    
    def __init__(self, user_history_df: pd.DataFrame, places_df: pd.DataFrame):
        self.user_history = user_history_df
        self.places_df = places_df
        self.user_profiles = self._build_user_profiles()
        
        logger.info(f"Initialized UserPreferenceModel with {user_history_df['user_id'].nunique()} users")
    
    def _build_user_profiles(self) -> Dict:
        """Build user profiles from history"""
        merged = self.user_history.merge(
            self.places_df[['place_id', 'place_type', 'indoor_outdoor']],
            on='place_id'
        )
        
        user_stats = self.user_history.groupby('user_id').agg({
            'rating': ['mean', 'count'],
            'place_id': 'nunique'
        })
        
        user_stats.columns = ['avg_rating', 'review_count', 'unique_places']
        
        # Category preferences
        category_prefs = merged.groupby(['user_id', 'place_type'])['rating'].mean().unstack().fillna(0)
        
        return {
            'statistics': user_stats,
            'category_preferences': category_prefs
        }
    
    def get_user_rating_for_place(self, user_id: int, place_id: int) -> Optional[float]:
        """Get user's rating for a specific place"""
        user_place = self.user_history[
            (self.user_history['user_id'] == user_id) &
            (self.user_history['place_id'] == place_id)
        ]
        
        if len(user_place) > 0:
            return float(user_place['rating'].values[0])
        return None
    
    def predict_user_rating(self, user_id: int, place_id: int, place_similarity) -> float:
        """Predict user rating for a place using similarity-based approach"""
        user_places = self.user_history[self.user_history['user_id'] == user_id]['place_id'].values
        
        if len(user_places) == 0:
            logger.warning(f"No history for user {user_id}, returning default rating")
            return 3.0
        
        total_score = 0.0
        total_weight = 0.0
        
        # Use up to 20 most recent interactions
        for user_place in user_places[:20]:
            rating = self.get_user_rating_for_place(user_id, user_place)
            if rating:
                similarity = place_similarity.get_similarity_score(user_place, place_id)
                total_score += rating * similarity
                total_weight += similarity
        
        predicted = total_score / total_weight if total_weight > 0 else 3.0
        return min(5.0, max(1.0, predicted))
    
    def get_user_preferred_categories(self, user_id: int, top_n: int = 5) -> List[str]:
        """Get user's top preferred categories"""
        if user_id in self.user_profiles['category_preferences'].index:
            prefs = self.user_profiles['category_preferences'].loc[user_id]
            return prefs.nlargest(top_n).index.tolist()
        return []