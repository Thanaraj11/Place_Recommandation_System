import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Tuple
from config.settings import settings

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles data loading with multiple encoding fallbacks"""
    
    def __init__(self, data_path: Optional[str] = None):
        self.data_path = Path(data_path or settings.data_path)
        
    def load_reviews(self) -> pd.DataFrame:
        """Load reviews dataset with encoding handling"""
        try:
            logger.info(f"Loading data from {self.data_path}")
            
            if not self.data_path.exists():
                raise FileNotFoundError(f"File not found: {self.data_path}")
            
            # Try different encodings
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(self.data_path, encoding=encoding)
                    logger.info(f"Successfully loaded with {encoding} encoding")
                    logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
                    return df
                except UnicodeDecodeError:
                    continue
            
            raise UnicodeDecodeError("Failed to load with all encodings")
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def load_sample_data(self, n_rows: int = 1000) -> pd.DataFrame:
        """Load sample of data for testing"""
        try:
            df = pd.read_csv(self.data_path, nrows=n_rows)
            logger.info(f"Loaded sample of {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading sample: {str(e)}")
            raise
    
    def validate_columns(self, df: pd.DataFrame, required_columns: list) -> bool:
        """Validate required columns exist"""
        missing = [col for col in required_columns if col not in df.columns]
        
        if missing:
            logger.error(f"Missing required columns: {missing}")
            return False
        
        logger.info(f"All required columns present: {required_columns}")
        return True