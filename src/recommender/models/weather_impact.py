import logging
from typing import Dict

logger = logging.getLogger(__name__)

class WeatherImpactModel:
    """Weather impact on place suitability"""
    
    def __init__(self):
        self.suitability = {
            'sunny': {'indoor': 0.7, 'outdoor': 1.8, 'both': 1.2},
            'rainy': {'indoor': 1.8, 'outdoor': 0.2, 'both': 0.9},
            'snowy': {'indoor': 1.9, 'outdoor': 0.1, 'both': 0.8},
            'cloudy': {'indoor': 1.0, 'outdoor': 1.2, 'both': 1.1},
        }
        
        self.category_pref = {
            'sunny': {'cafe': 1.1, 'restaurant': 1.0, 'park': 1.8, 
                     'museum': 0.7, 'mall': 0.8, 'beach': 2.0},
            'rainy': {'cafe': 1.3, 'restaurant': 1.2, 'park': 0.2, 
                     'museum': 1.6, 'mall': 1.4, 'cinema': 1.7},
            'snowy': {'cafe': 1.3, 'restaurant': 1.2, 'park': 0.1, 
                     'museum': 1.5, 'mall': 1.3, 'cinema': 1.4},
            'cloudy': {'cafe': 1.0, 'restaurant': 1.0, 'park': 1.1, 
                      'museum': 1.0, 'mall': 1.0, 'beach': 0.8},
        }
        
        logger.info("Initialized WeatherImpactModel")
    
    def get_weather_factor(self, weather_condition: str, indoor_outdoor: str, place_type: str) -> float:
        """Calculate weather suitability factor"""
        weather_condition = weather_condition.lower()
        indoor_outdoor = indoor_outdoor.lower()
        place_type = str(place_type).lower()
        
        # Get base suitability score
        suit_score = self.suitability.get(weather_condition, {}).get(indoor_outdoor, 1.0)
        
        # Get category preference
        cat_score = 1.0
        for cat, score in self.category_pref.get(weather_condition, {}).items():
            if cat in place_type:
                cat_score = score
                break
        
        return suit_score * cat_score
    
    def get_weather_recommendation(self, weather_condition: str) -> Dict:
        """Get general weather-based recommendations"""
        weather_condition = weather_condition.lower()
        
        recommendations = {
            'sunny': "Great day for outdoor activities! Visit parks, beaches, or gardens.",
            'rainy': "Perfect weather for indoor activities like museums, cafes, or shopping malls.",
            'snowy': "Best to stay indoors. Visit museums, cafes, or indoor entertainment centers.",
            'cloudy': "Good for both indoor and outdoor activities. A balanced day!"
        }
        
        return {
            'condition': weather_condition,
            'recommendation': recommendations.get(weather_condition, "Check the weather and plan accordingly!"),
            'best_type': 'outdoor' if weather_condition in ['sunny', 'cloudy'] else 'indoor'
        }