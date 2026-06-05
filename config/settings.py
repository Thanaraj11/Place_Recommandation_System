from pydantic import BaseSettings, Field
from typing import Optional

class Settings(BaseSettings):
    """Application settings"""
    
    # API Keys
    weather_api_key: str = Field("52b95cce2a87d24c13c145d5718ce1c7", env="WEATHER_API_KEY")
    use_real_api: bool = Field(False, env="USE_REAL_API")
    
    # Data paths
    data_path: str = Field("data/raw/Reviews.csv", env="DATA_PATH")
    processed_data_path: str = Field("data/processed/", env="PROCESSED_DATA_PATH")
    model_path: str = Field("models/", env="MODEL_PATH")
    
    # Model parameters
    tfidf_max_features: int = Field(100, env="TFIDF_MAX_FEATURES")
    default_top_k: int = Field(10, env="DEFAULT_TOP_K")
    
    # Recommendation weights
    weather_weight: float = Field(0.35, env="WEATHER_WEIGHT")
    user_weight: float = Field(0.35, env="USER_WEIGHT")
    similarity_weight: float = Field(0.30, env="SIMILARITY_WEIGHT")
    
    # Weather simulation
    use_weather_simulation: bool = Field(True, env="USE_WEATHER_SIMULATION")
    
    # Logging
    log_level: str = Field("INFO", env="LOG_LEVEL")
    
    # Server
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()