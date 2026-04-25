from ai_models import AIModel
from BartBotModel import BartBotModel
import streamlit as st
import os

def get_model(model_type: str = "BartBot") -> "AIModel":
    # We still need the key for the background Gemini vision/video functions
    api_key = st.secrets.get("GEMINI_KEY") or os.getenv("GEMINI_KEY")
    
    if not api_key:
        st.warning("GEMINI_KEY not found. Video and Vision features will be disabled.")
        
    return BartBotModel()