"""Vercel's FastAPI entrypoint. The research package remains under v2/src."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'v2'/'src'))
from rock_tortuosity.public_api import app
