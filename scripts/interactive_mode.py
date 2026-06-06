#!/usr/bin/env python
"""
Interactive CLI mode for the recommender system
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from src.recommender.api.weather_service import WeatherService
from src.recommender.models.hybrid_recommender import HybridRecommender
from config.settings import settings

def load_models():
    """Load trained models"""
    print("Loading models...")
    
    places_df = pd.read_csv(f"{settings.processed_data_path}/places.csv")
    user_history_df = pd.read_csv(f"{settings.processed_data_path}/user_history.csv")
    similarity_matrix = np.load(f"{settings.model_path}/similarity_matrix.npy")
    
    from src.recommender.models.similarity import PlaceSimilarity
    from src.recommender.models.user_preference import UserPreferenceModel
    from src.recommender.models.weather_impact import WeatherImpactModel
    
    place_similarity = PlaceSimilarity(places_df, similarity_matrix)
    user_preference = UserPreferenceModel(user_history_df, places_df)
    weather_model = WeatherImpactModel()
    
    weights = {
        'weather': settings.weather_weight,
        'user': settings.user_weight,
        'similarity': settings.similarity_weight
    }
    
    recommender = HybridRecommender(
        places_df, user_preference, place_similarity, weather_model, weights
    )
    
    weather_service = WeatherService()
    
    return recommender, weather_service, places_df, user_history_df

def interactive_mode():
    """Run interactive CLI mode"""
    print("\n" + "="*60)
    print("🏨 PLACE RECOMMENDER SYSTEM - INTERACTIVE MODE")
    print("="*60)
    
    try:
        recommender, weather_service, places_df, user_history_df = load_models()
        print("✅ Models loaded successfully!\n")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("Please run 'python scripts/train_model.py' first")
        return
    
    while True:
        print("\n" + "-"*40)
        print("OPTIONS:")
        print("1. Get recommendations")
        print("2. Search by category (cafe, park, museum, restaurant)")
        print("3. Search by place name")
        print("4. View user profile")
        print("5. Compare weather impact")
        print("6. List available cities")
        print("7. Exit")
        
        choice = input("\n👉 Choose (1-7): ").strip()
        
        if choice == '1':
            try:
                user_id = int(input("User ID: "))
                city = input("City (default NYC): ").strip() or "New York"
                
                weather = weather_service.get_weather(city)
                recs = recommender.recommend(user_id, weather, top_n=10)
                
                print(f"\n🌤️ Weather: {weather['condition'].upper()}, {weather['temperature']}°C")
                print("\n🏆 TOP RECOMMENDATIONS:")
                print("="*60)
                
                for idx, row in recs.iterrows():
                    stars = '⭐' * int(row['rating'])
                    print(f"\n{idx+1}. {row['name']}")
                    print(f"   Type: {row['place_type'].upper()} | {row['indoor_outdoor'].upper()}")
                    print(f"   {stars} {row['rating']}/5.0 | 💰 {row['price']}")
                    print(f"   Score: {row['hybrid_score']}/10")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '2':
            try:
                user_id = int(input("User ID: "))
                category = input("Category (cafe/park/museum/restaurant): ").strip().lower()
                city = input("City (default NYC): ").strip() or "New York"
                
                weather = weather_service.get_weather(city)
                recs = recommender.recommend(user_id, weather, search_query=category, top_n=10)
                
                print(f"\n🔍 Results for '{category}':")
                for idx, row in recs.iterrows():
                    print(f"{idx+1}. {row['name']} - Score: {row['hybrid_score']}/10")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '3':
            try:
                user_id = int(input("User ID: "))
                place_name = input("Place name: ").strip()
                city = input("City (default NYC): ").strip() or "New York"
                
                weather = weather_service.get_weather(city)
                recs = recommender.recommend(user_id, weather, search_query=place_name, top_n=10)
                
                print(f"\n🔍 Results for '{place_name}':")
                for idx, row in recs.iterrows():
                    print(f"{idx+1}. {row['name']} - Score: {row['hybrid_score']}/10")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '4':
            try:
                user_id = int(input("User ID: "))
                user_data = user_history_df[user_history_df['user_id'] == user_id]
                
                if len(user_data) == 0:
                    print(f"❌ User {user_id} not found")
                    continue
                
                print(f"\n👤 USER {user_id} PROFILE")
                print("="*40)
                print(f"Total reviews: {len(user_data)}")
                print(f"Average rating: {user_data['rating'].mean():.2f}/5.0")
                print(f"Unique places: {user_data['place_id'].nunique()}")
                
                # Top rated places
                top_places = user_data.merge(places_df[['place_id', 'title', 'place_type']], on='place_id')
                top_rated = top_places.nlargest(3, 'rating')[['title', 'place_type', 'rating']]
                
                print("\n⭐ Top rated places:")
                for _, row in top_rated.iterrows():
                    print(f"   • {row['title']} ({row['place_type']}) - {row['rating']}⭐")
                
                # Preferred categories
                category_avg = top_places.groupby('place_type')['rating'].mean().sort_values(ascending=False)
                print("\n📊 Preferred categories:")
                for cat, rating in category_avg.head(3).items():
                    print(f"   • {cat}: {rating:.1f}⭐")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '5':
            try:
                user_id = int(input("User ID: "))
                place_name = input("Place name to compare: ").strip()
                
                weathers = ['sunny', 'rainy', 'snowy', 'cloudy']
                
                print(f"\n📍 Comparing '{place_name}' for User {user_id}")
                print("="*60)
                
                for weather_cond in weathers:
                    mock_weather = {'condition': weather_cond, 'temperature': 20}
                    results = recommender.recommend(user_id, mock_weather, search_query=place_name, top_n=3)
                    
                    print(f"\n🌤️ {weather_cond.upper()} WEATHER:")
                    if len(results) > 0:
                        for idx, row in results.iterrows():
                            icon = "✓" if row['weather_score'] > 7 else "⚠️"
                            print(f"   {icon} {row['name']} - Score: {row['hybrid_score']:.1f} (Weather: {row['weather_score']:.1f})")
                    else:
                        print("   No results found")
                        
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif choice == '6':
            cities = places_df['city'].dropna().unique()
            print("\n📍 Available cities:")
            for city in sorted(cities)[:20]:
                count = len(places_df[places_df['city'] == city])
                print(f"   • {city}: {count} places")
        
        elif choice == '7':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    interactive_mode()