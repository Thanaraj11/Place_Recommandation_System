#!/usr/bin/env python
"""
Training script for the place recommender system
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path

from src.recommender.data.loader import DataLoader
from src.recommender.data.preprocessor import DataPreprocessor
from src.recommender.features.feature_engineering import FeatureEngineer
from src.recommender.models.similarity import PlaceSimilarity
from src.recommender.models.user_preference import UserPreferenceModel
from src.recommender.models.weather_impact import WeatherImpactModel
from config.settings import settings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories"""
    Path(settings.processed_data_path).mkdir(parents=True, exist_ok=True)
    Path(settings.model_path).mkdir(parents=True, exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

def train():
    """Main training pipeline"""
    logger.info("="*60)
    logger.info("Starting training pipeline")
    logger.info("="*60)
    
    # Create directories
    create_directories()
    
    # Step 1: Load data
    logger.info("\n📂 Step 1: Loading data...")
    loader = DataLoader()
    
    try:
        df = loader.load_reviews()
        logger.info(f"✅ Loaded {len(df)} records")
    except FileNotFoundError:
        logger.error(f"❌ Data file not found at {settings.data_path}")
        logger.info("Please place your Reviews.csv in data/raw/ directory")
        return
    
    # Step 2: Preprocess data
    logger.info("\n🔧 Step 2: Preprocessing data...")
    preprocessor = DataPreprocessor()
    
    places_df = preprocessor.create_places_dataset(df)
    user_history_df = preprocessor.create_user_history(df, places_df)
    
    # Save processed data
    places_df.to_csv(f"{settings.processed_data_path}/places.csv", index=False)
    user_history_df.to_csv(f"{settings.processed_data_path}/user_history.csv", index=False)
    logger.info(f"✅ Saved processed data to {settings.processed_data_path}")
    
    # Step 3: Feature engineering
    logger.info("\n🔧 Step 3: Feature engineering...")
    feature_engineer = FeatureEngineer(max_features=settings.tfidf_max_features)
    text_features, combined_features = feature_engineer.create_place_features(places_df)
    
    # Save feature engineer
    joblib.dump(feature_engineer, f"{settings.model_path}/feature_engineer.pkl")
    logger.info(f"✅ Saved feature engineer to {settings.model_path}")
    
    # Step 4: Compute similarity matrix
    logger.info("\n📊 Step 4: Computing similarity matrix...")
    from sklearn.metrics.pairwise import cosine_similarity
    
    similarity_matrix = cosine_similarity(combined_features)
    np.save(f"{settings.model_path}/similarity_matrix.npy", similarity_matrix)
    logger.info(f"✅ Saved similarity matrix: {similarity_matrix.shape}")
    
    # Step 5: Initialize models
    logger.info("\n🤖 Step 5: Initializing models...")
    place_similarity = PlaceSimilarity(places_df, similarity_matrix)
    user_preference = UserPreferenceModel(user_history_df, places_df)
    weather_model = WeatherImpactModel()
    
    # Save models
    joblib.dump(place_similarity, f"{settings.model_path}/place_similarity.pkl")
    joblib.dump(user_preference, f"{settings.model_path}/user_preference.pkl")
    joblib.dump(weather_model, f"{settings.model_path}/weather_model.pkl")
    
    logger.info("✅ All models saved")
    
    # Step 6: Generate sample recommendations
    logger.info("\n🎯 Step 6: Testing recommendations...")
    from src.recommender.models.hybrid_recommender import HybridRecommender
    
    weights = {
        'weather': settings.weather_weight,
        'user': settings.user_weight,
        'similarity': settings.similarity_weight
    }
    
    recommender = HybridRecommender(
        places_df, user_preference, place_similarity, weather_model, weights
    )
    
    # Test with a sample user
    sample_user = user_history_df['user_id'].iloc[0]
    sample_weather = {'condition': 'sunny', 'temperature': 25}
    
    recommendations = recommender.recommend(sample_user, sample_weather, top_n=5)
    
    logger.info("\n📋 Sample recommendations for user {}:".format(sample_user))
    logger.info("="*60)
    for idx, row in recommendations.iterrows():
        logger.info(f"{idx+1}. {row['name']} - {row['place_type']} - Score: {row['hybrid_score']}/10")
    
    logger.info("\n✅ Training completed successfully!")
    logger.info(f"📁 Models saved to: {settings.model_path}")
    logger.info(f"📁 Processed data saved to: {settings.processed_data_path}")

if __name__ == "__main__":
    train()