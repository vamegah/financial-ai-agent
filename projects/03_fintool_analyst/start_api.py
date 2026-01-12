#!/usr/bin/env python3
"""
Direct API startup bypassing main.py initialization issues
"""
import os
import sys

# Force UTF-8 encoding
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Set environment variables
os.environ["API_HOST"] = "0.0.0.0"
os.environ["API_PORT"] = "8002"

print("[*] Starting FinTool Analyst API...")
print(f"[*] Host: {os.environ['API_HOST']}")
print(f"[*] Port: {os.environ['API_PORT']}")

# Start Uvicorn
import uvicorn
from src.api.main import app

uvicorn.run(
    app, host=os.environ["API_HOST"], port=int(os.environ["API_PORT"]), log_level="info"
)
