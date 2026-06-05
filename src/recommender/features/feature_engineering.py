import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.sparse import hstack, csr_matrix
import logging
import pickle
from typing import Tuple, Dict
import pandas as pd

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Feature engineering pipeline"""
    
    def __init__(self, max_features: int = 100):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=max_features)
        self.max_features = max_features
        
    def create_place_features(self, places_df: pd.DataFrame) -> Tuple[csr_matrix, csr_matrix]:
        """Create feature vectors for places"""
        logger.info("Building feature vectors...")
        
        # Create combined text features
        combined_text = (
            places_df['genres'].fillna('') + ' ' +
            places_df['keywords'].fillna('') + ' ' +
            places_df['tagline'].fillna('')
        )
        
        # TF-IDF features
        text_features = self.tfidf.fit_transform(combined_text)
        logger.info(f"Created text features: {text_features.shape}")
        
        # Categorical features
        places_encoded = self._encode_categorical(
            places_df, 
            ['place_type', 'indoor_outdoor']
        )
        
        # Numerical features
        numerical_features = self.scaler.fit_transform(
            places_encoded[['avg_rating']].fillna(0)
        )
        numerical_features_sparse = csr_matrix(numerical_features)
        
        # Combine all features
        combined_features = hstack([text_features, numerical_features_sparse])
        logger.info(f"Combined features shape: {combined_features.shape}")
        
        return text_features, combined_features
    
    def _encode_categorical(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """Encode categorical variables"""
        df_encoded = df.copy()
        
        for col in columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[f'{col}_encoded'] = self.label_encoders[col].fit_transform(
                    df_encoded[col].fillna('unknown')
                )
            else:
                df_encoded[f'{col}_encoded'] = self.label_encoders[col].transform(
                    df_encoded[col].fillna('unknown')
                )
        
        return df_encoded
    
    def save(self, filepath: str):
        """Save feature engineer artifacts"""
        artifacts = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'tfidf': self.tfidf,
            'max_features': self.max_features
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(artifacts, f)
        
        logger.info(f"Feature engineer saved to {filepath}")
    
    def load(self, filepath: str):
        """Load feature engineer artifacts"""
        with open(filepath, 'rb') as f:
            artifacts = pickle.load(f)
        
        self.scaler = artifacts['scaler']
        self.label_encoders = artifacts['label_encoders']
        self.tfidf = artifacts['tfidf']
        self.max_features = artifacts['max_features']
        
        logger.info(f"Feature engineer loaded from {filepath}")