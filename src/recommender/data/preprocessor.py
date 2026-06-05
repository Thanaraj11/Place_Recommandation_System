import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Data preprocessing and feature extraction"""
    
    def __init__(self):
        self.places_df = None
        self.user_history_df = None
        
    def create_places_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create unique places dataset from reviews"""
        logger.info("Creating places dataset...")
        
        places_df = df.groupby('Location_Name').agg({
            'Location_Name': 'first',
            'Located_City': 'first',
            'Location': 'first',
            'Location_Type': 'first',
            'Rating': ['mean', 'count', 'std'],
            'User_ID': 'nunique'
        }).reset_index(drop=True)
        
        places_df.columns = ['title', 'city', 'address', 'place_type',
                           'avg_rating', 'review_count', 'rating_std', 'unique_visitors']
        
        places_df['place_id'] = range(1, len(places_df) + 1)
        
        # Add indoor/outdoor classification
        places_df['indoor_outdoor'] = places_df['place_type'].apply(self._get_indoor_outdoor)
        
        # Add price level
        sample_texts = df.groupby('Location_Name')['Text'].first()
        places_df['price_level'] = places_df['title'].map(
            lambda x: self._extract_price(sample_texts.get(x, ''))
        )
        
        # Create text features
        places_df['genres'] = places_df['place_type']
        places_df['keywords'] = places_df['place_type'] + ' ' + places_df['city'] + ' ' + places_df['address'].fillna('')
        places_df['tagline'] = df.groupby('Location_Name')['Title'].first().values
        places_df['tagline'] = places_df['tagline'].fillna(places_df['title'])
        
        self.places_df = places_df
        logger.info(f"Created {len(places_df)} unique places")
        
        return places_df
    
    def create_user_history(self, df: pd.DataFrame, places_df: pd.DataFrame) -> pd.DataFrame:
        """Create user interaction history"""
        logger.info("Creating user history dataset...")
        
        place_name_to_id = dict(zip(places_df['title'], places_df['place_id']))
        
        user_history_df = df.copy()
        user_history_df['place_id'] = user_history_df['Location_Name'].map(place_name_to_id)
        
        # Select relevant columns
        user_history_df = user_history_df[[
            'User_ID', 'place_id', 'Rating', 'Travel_Date',
            'User_Location', 'User_Locale', 'User_Contributions', 'Title', 'Text'
        ]].copy()
        
        user_history_df.columns = [
            'user_id', 'place_id', 'rating', 'travel_date',
            'user_city', 'user_locale', 'user_contributions', 'review_title', 'review_text'
        ]
        
        # Clean data
        user_history_df = user_history_df.dropna(subset=['place_id'])
        user_history_df['place_id'] = user_history_df['place_id'].astype(int)
        user_history_df['travel_date'] = pd.to_datetime(user_history_df['travel_date'], errors='coerce')
        
        self.user_history_df = user_history_df
        logger.info(f"Created {len(user_history_df)} user interactions")
        logger.info(f"Unique users: {user_history_df['user_id'].nunique()}")
        
        return user_history_df
    
    def _get_indoor_outdoor(self, place_type: str) -> str:
        """Classify place as indoor/outdoor/both"""
        place_type_lower = str(place_type).lower()
        
        indoor_types = ['cafe', 'restaurant', 'museum', 'mall', 'cinema', 
                       'theater', 'hotel', 'spa', 'salon', 'gym', 'library', 'shop']
        outdoor_types = ['park', 'garden', 'beach', 'zoo', 'playground', 'stadium', 'square']
        
        if any(cat in place_type_lower for cat in indoor_types):
            if any(cat in place_type_lower for cat in outdoor_types):
                return 'both'
            return 'indoor'
        elif any(cat in place_type_lower for cat in outdoor_types):
            return 'outdoor'
        else:
            return 'both'
    
    def _extract_price(self, text: str) -> str:
        """Extract price level from text"""
        if pd.isna(text):
            return '$$'
        
        text_lower = str(text).lower()
        
        if any(word in text_lower for word in ['expensive', 'pricey', '$$$', '$$$$']):
            return '$$$'
        elif any(word in text_lower for word in ['cheap', 'budget', '$', 'affordable']):
            return '$'
        else:
            return '$$'