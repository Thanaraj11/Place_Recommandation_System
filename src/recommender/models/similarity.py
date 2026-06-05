import numpy as np
import pandas as pd
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

class PlaceSimilarity:
    """Place similarity engine using cosine similarity"""
    
    def __init__(self, places_df: pd.DataFrame, similarity_matrix: np.ndarray):
        self.places_df = places_df.reset_index(drop=True)
        self.similarity_matrix = similarity_matrix
        self.n_places = len(places_df)
        
        logger.info(f"Initialized PlaceSimilarity with {self.n_places} places")
        
    def get_similar_places(self, place_id: int, top_n: int = 10) -> pd.DataFrame:
        """Get top N similar places to a given place"""
        if place_id < 1 or place_id > self.n_places:
            raise ValueError(f"Invalid place_id: {place_id}. Must be between 1 and {self.n_places}")
        
        idx = place_id - 1
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        
        place_indices = [i[0] for i in sim_scores]
        similarities = [i[1] for i in sim_scores]
        
        similar_places = self.places_df.iloc[place_indices][
            ['place_id', 'title', 'place_type', 'avg_rating']
        ].copy()
        similar_places['similarity_score'] = similarities
        
        logger.info(f"Found {len(similar_places)} similar places to place_id {place_id}")
        return similar_places
    
    def get_similarity_score(self, place1_id: int, place2_id: int) -> float:
        """Get similarity score between two places"""
        if place1_id == place2_id:
            return 1.0
        
        return float(self.similarity_matrix[place1_id-1][place2_id-1])
    
    def get_most_similar_place(self, place_id: int) -> Tuple[int, float]:
        """Get the most similar place"""
        similar = self.get_similar_places(place_id, top_n=1)
        if len(similar) > 0:
            return int(similar.iloc[0]['place_id']), float(similar.iloc[0]['similarity_score'])
        return -1, 0.0