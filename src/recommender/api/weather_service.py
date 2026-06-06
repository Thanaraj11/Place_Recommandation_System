import requests
import random
import logging
from typing import Dict, Optional
from datetime import datetime
from config.settings import settings

logger = logging.getLogger(__name__)

class WeatherService:
    """Weather API integration service"""
    
    def __init__(self):
        self.api_key = settings.weather_api_key
        self.use_real_api = settings.use_real_api
        self.cache = {}
        
        logger.info(f"WeatherService initialized (API: {self.use_real_api})")
    
    def get_weather(self, city: str) -> Dict:
        """Get current weather for a city"""
        # Check cache first (5 minute TTL)
        cache_key = f"{city.lower()}_{datetime.now().strftime('%Y-%m-%d_%H:%M')}"
        
        if cache_key in self.cache:
            logger.info(f"Returning cached weather for {city}")
            return self.cache[cache_key]
        
        if self.use_real_api and self.api_key and self.api_key != "52b95cce2a87d24c13c145d5718ce1c7":
            weather = self._get_real_weather(city)
        else:
            weather = self._simulate_weather(city)
        
        # Cache the result
        self.cache[cache_key] = weather
        return weather
    
    def _get_real_weather(self, city: str) -> Dict:
        """Get real weather from OpenWeatherMap API"""
        try:
            url = f"http://api.openweathermap.org/data/2.5/weather"
            params = {
                'q': city,
                'appid': self.api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            weather_main = data['weather'][0]['main'].lower()
            temperature = data['main']['temp']
            
            # Map weather condition
            if 'rain' in weather_main:
                condition = 'rainy'
            elif 'snow' in weather_main:
                condition = 'snowy'
            elif 'cloud' in weather_main:
                condition = 'cloudy'
            elif 'clear' in weather_main:
                condition = 'sunny'
            else:
                condition = 'sunny'
            
            weather_data = {
                'condition': condition,
                'temperature': round(temperature, 1),
                'city': city,
                'source': 'OpenWeatherMap API',
                'humidity': data['main'].get('humidity'),
                'wind_speed': data['wind'].get('speed')
            }
            
            logger.info(f"Real weather fetched for {city}: {condition}, {temperature}°C")
            return weather_data
            
        except Exception as e:
            logger.error(f"Error fetching real weather: {str(e)}")
            return self._simulate_weather(city)
    
    def _simulate_weather(self, city: str) -> Dict:
        """Simulate weather for demo purposes"""
        conditions = ['sunny', 'cloudy', 'rainy', 'snowy']
        weights = [0.4, 0.3, 0.2, 0.1]
        
        selected_condition = random.choices(conditions, weights=weights)[0]
        
        temp_ranges = {
            'sunny': (20, 30),
            'cloudy': (15, 25),
            'rainy': (10, 20),
            'snowy': (-5, 5)
        }
        
        temp = random.uniform(*temp_ranges[selected_condition])
        
        weather_data = {
            'condition': selected_condition,
            'temperature': round(temp, 1),
            'city': city,
            'source': 'Simulation'
        }
        
        logger.info(f"Simulated weather for {city}: {selected_condition}, {temp}°C")
        return weather_data