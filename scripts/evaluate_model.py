#!/usr/bin/env python
"""
Model evaluation script
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate():
    """Evaluate model performance"""
    logger.info("Loading data and models...")
    
    # Load data
    places_df = pd.read_csv("data/processed/places.csv")
    user_history_df = pd.read_csv("data/processed/user_history.csv")
    similarity_matrix = np.load("models/similarity_matrix.npy")
    
    from src.recommender.models.similarity import PlaceSimilarity
    from src.recommender.models.user_preference import UserPreferenceModel
    from src.recommender.models.hybrid_recommender import HybridRecommender
    
    place_similarity = PlaceSimilarity(places_df, similarity_matrix)
    user_preference = UserPreferenceModel(user_history_df, places_df)
    
    # Evaluate rating prediction
    logger.info("\n📊 Evaluating rating prediction...")
    
    test_users = user_history_df['user_id'].unique()[:100]
    predictions = []
    actuals = []
    
    for user_id in test_users:
        user_data = user_history_df[user_history_df['user_id'] == user_id]
        
        for _, row in user_data.iterrows():
            actual = row['rating']
            predicted = user_preference.predict_user_rating(
                user_id, row['place_id'], place_similarity
            )
            
            predictions.append(predicted)
            actuals.append(actual)
    
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    
    logger.info(f"Rating Prediction Evaluation:")
    logger.info(f"  MAE: {mae:.3f}")
    logger.info(f"  RMSE: {rmse:.3f}")
    logger.info(f"  Samples: {len(predictions)}")
    
    # Evaluate similarity
    logger.info("\n📊 Evaluating place similarity...")
    
    sample_place = places_df.iloc[0]
    similar = place_similarity.get_similar_places(sample_place['place_id'], top_n=5)
    
    logger.info(f"Similar places to '{sample_place['title']}':")
    for _, row in similar.iterrows():
        logger.info(f"  • {row['title']} (similarity: {row['similarity_score']:.3f})")
    
    logger.info("\n✅ Evaluation complete!")

if __name__ == "__main__":
    evaluate()