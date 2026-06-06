import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import your recommender
from src.recommender.models.hybrid_recommender import HybridRecommender
from src.recommender.api.weather_service import WeatherService
from src.recommender.models.similarity import PlaceSimilarity
from src.recommender.models.user_preference import UserPreferenceModel
from src.recommender.models.weather_impact import WeatherImpactModel
from config.settings import settings
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Place Recommender System",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stButton > button {
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
        padding: 10px 24px;
        border-radius: 8px;
    }
    .recommendation-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .weather-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
    }
    .score-high {
        color: #4CAF50;
        font-weight: bold;
    }
    .score-mid {
        color: #FFA500;
        font-weight: bold;
    }
    .score-low {
        color: #f44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'recommender' not in st.session_state:
    st.session_state.recommender = None
if 'weather_service' not in st.session_state:
    st.session_state.weather_service = None
if 'places_df' not in st.session_state:
    st.session_state.places_df = None
if 'user_history_df' not in st.session_state:
    st.session_state.user_history_df = None

@st.cache_resource
def load_models():
    """Load all models and data"""
    with st.spinner("Loading models... This may take a few seconds..."):
        try:
            # Load data
            places_df = pd.read_csv(f"{settings.processed_data_path}/places.csv")
            user_history_df = pd.read_csv(f"{settings.processed_data_path}/user_history.csv")
            similarity_matrix = np.load(f"{settings.model_path}/similarity_matrix.npy")
            
            # Initialize models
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
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            st.info("Please run 'python scripts/train_model.py' first")
            return None, None, None, None

def show_weather_card(weather):
    """Display weather information card"""
    weather_icons = {
        'sunny': '☀️',
        'cloudy': '☁️',
        'rainy': '🌧️',
        'snowy': '❄️'
    }
    
    icon = weather_icons.get(weather['condition'], '🌤️')
    
    st.markdown(f"""
    <div class="weather-card">
        <h2>{icon} {weather['city']}</h2>
        <h1>{weather['temperature']}°C</h1>
        <h3>{weather['condition'].upper()}</h3>
        <p>Source: {weather['source']}</p>
    </div>
    """, unsafe_allow_html=True)

def show_recommendation_card(place, idx):
    """Display single recommendation card"""
    # Determine score color
    if place['hybrid_score'] >= 7:
        score_class = "score-high"
    elif place['hybrid_score'] >= 5:
        score_class = "score-mid"
    else:
        score_class = "score-low"
    
    stars = "⭐" * int(place['rating'])
    
    with st.container():
        st.markdown(f"""
        <div class="recommendation-card">
            <h3>{idx}. {place['name']}</h3>
            <p><strong>Type:</strong> {place['place_type'].upper()} | 
               <strong>Location:</strong> {place['indoor_outdoor'].upper()}</p>
            <p>{stars} {place['rating']}/5.0 | 💰 {place['price']}</p>
            <p><strong>Hybrid Score:</strong> <span class="{score_class}">{place['hybrid_score']}/10</span></p>
            <details>
                <summary>📊 Detailed Scores</summary>
                <ul>
                    <li>🌤️ Weather Suitability: {place['weather_score']}/10</li>
                    <li>👤 Based on Your History: {place['user_score']}/10</li>
                    <li>🔄 Similar to Your Likes: {place['similarity_score']}/10</li>
                </ul>
            </details>
        </div>
        """, unsafe_allow_html=True)

def show_user_profile(user_id, user_history_df, places_df):
    """Display user profile statistics"""
    user_data = user_history_df[user_history_df['user_id'] == user_id]
    
    if len(user_data) == 0:
        st.warning(f"User {user_id} not found")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Reviews", len(user_data))
    with col2:
        st.metric("Average Rating", f"{user_data['rating'].mean():.2f}/5.0")
    with col3:
        st.metric("Unique Places", user_data['place_id'].nunique())
    with col4:
        st.metric("Favorite Type", get_favorite_type(user_data, places_df))
    
    # Rating distribution chart
    rating_dist = user_data['rating'].value_counts().sort_index()
    fig = px.bar(x=rating_dist.index, y=rating_dist.values, 
                 title="Your Rating Distribution",
                 labels={'x': 'Rating', 'y': 'Count'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Top places
    st.subheader("⭐ Your Top Rated Places")
    top_places = user_data.merge(places_df[['place_id', 'title', 'place_type']], on='place_id')
    top_places = top_places.nlargest(5, 'rating')[['title', 'place_type', 'rating']]
    
    for _, row in top_places.iterrows():
        st.write(f"• **{row['title']}** ({row['place_type']}) - {row['rating']}⭐")

def get_favorite_type(user_data, places_df):
    """Get user's favorite place type"""
    merged = user_data.merge(places_df[['place_id', 'place_type']], on='place_id')
    favorite = merged.groupby('place_type')['rating'].mean().idxmax()
    return favorite

def main():
    st.title("🏨 AI-Powered Place Recommender System")
    st.markdown("*Personalized recommendations based on your preferences and weather conditions*")
    
    # Load models
    if st.session_state.recommender is None:
        recommender, weather_service, places_df, user_history_df = load_models()
        if recommender:
            st.session_state.recommender = recommender
            st.session_state.weather_service = weather_service
            st.session_state.places_df = places_df
            st.session_state.user_history_df = user_history_df
            st.success("✅ Models loaded successfully!")
        else:
            st.stop()
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/tripadvisor.png", width=80)
        st.title("Controls")
        
        # User selection
        user_id = st.number_input("👤 User ID", min_value=1, value=1, step=1)
        
        # City selection
        cities = st.session_state.places_df['city'].dropna().unique()
        city = st.selectbox("📍 City", cities, index=0 if len(cities) > 0 else None)
        
        # Search filter
        search_query = st.text_input("🔍 Search (optional)", placeholder="e.g., park, cafe, museum")
        
        # Number of recommendations
        top_n = st.slider("Number of recommendations", 5, 20, 10)
        
        # Refresh weather
        if st.button("🔄 Refresh Weather"):
            st.cache_data.clear()
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Get weather
        weather = st.session_state.weather_service.get_weather(city)
        show_weather_card(weather)
        
        # Show weather recommendation
        from src.recommender.models.weather_impact import WeatherImpactModel
        weather_model = WeatherImpactModel()
        weather_tip = weather_model.get_weather_recommendation(weather['condition'])
        st.info(f"💡 **Tip:** {weather_tip['recommendation']}")
        
        # Show user profile button
        if st.button("👤 View My Profile"):
            show_user_profile(user_id, st.session_state.user_history_df, st.session_state.places_df)
    
    with col2:
        # Generate recommendations
        if st.button("🎯 Get Recommendations", use_container_width=True):
            with st.spinner("Finding the best places for you..."):
                recommendations = st.session_state.recommender.recommend(
                    user_id=user_id,
                    current_weather=weather,
                    search_query=search_query if search_query else None,
                    top_n=top_n
                )
                
                if len(recommendations) > 0:
                    st.success(f"🎉 Found {len(recommendations)} recommendations!")
                    
                    # Tabs for different views
                    tab1, tab2, tab3 = st.tabs(["📋 List View", "📊 Analysis", "🗺️ Map View"])
                    
                    with tab1:
                        for idx, row in recommendations.iterrows():
                            show_recommendation_card(row, idx+1)
                    
                    with tab2:
                        # Score distribution chart
                        fig = go.Figure()
                        fig.add_trace(go.Bar(
                            x=recommendations['name'][:10],
                            y=recommendations['hybrid_score'][:10],
                            marker_color=recommendations['hybrid_score'],
                            text=recommendations['hybrid_score'],
                            textposition='auto',
                        ))
                        fig.update_layout(
                            title="Top 10 Recommendations by Score",
                            xaxis_title="Place",
                            yaxis_title="Hybrid Score",
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Category distribution
                        category_counts = recommendations['place_type'].value_counts()
                        fig2 = px.pie(values=category_counts.values, names=category_counts.index, 
                                     title="Recommendations by Category")
                        st.plotly_chart(fig2, use_container_width=True)
                    
                    with tab3:
                        # Simple map view (would need coordinates in your data)
                        st.info("🗺️ Map view would show locations if coordinate data is available")
                        st.map(pd.DataFrame({
                            'lat': [40.7128] * len(recommendations),
                            'lon': [-74.0060] * len(recommendations)
                        }))
                else:
                    st.warning("No recommendations found. Try different search criteria.")
    
    # Footer
    st.markdown("---")
    st.markdown("*Powered by AI | Weather-integrated Recommendations | Real-time Updates*")

if __name__ == "__main__":
    main()