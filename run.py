#!/usr/bin/env python3
"""ML Automation Platform - Entry Point.

Run with: streamlit run run.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.main import main

if __name__ == "__main__":
    main()
