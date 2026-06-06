#!/usr/bin/env python
"""
Run the FastAPI server
"""
import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn
from config.settings import settings

if __name__ == "__main__":
    uvicorn.run(
        "src.recommender.api.endpoints:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower()
    )