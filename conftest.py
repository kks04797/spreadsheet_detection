"""
Root conftest.py
================
Adds the project root to sys.path so that all modules (utils, models,
data, scripts) are importable when running pytest from any directory.
"""

import sys
from pathlib import Path

# Insert the project root (this file's directory) at the front of sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))