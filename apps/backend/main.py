#!/usr/bin/env python3
"""
A.R.G.O.S Backend Entry Point
FastAPI application for real-time object detection and recognition
"""

import uvicorn
from api import app as fastapi_app

if __name__ == "__main__":
    uvicorn.run(
        fastapi_app,
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload in development
        log_level="info"
    )
