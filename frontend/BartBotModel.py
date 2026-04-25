from ai_models import AIModel
from typing import List, Dict, Optional, Generator
import requests
import os
import time
import io
import streamlit as st
from PIL import Image as PILImage
from google import genai
from google.genai import types

class BartBotModel(AIModel):
    def __init__(self):
        self.local_api_url = "http://127.0.0.1:8000/api/generate"
        
        try:
            self.api_key = st.secrets["GEMINI_KEY"]
        except (KeyError, AttributeError):
            self.api_key = os.getenv("GEMINI_KEY")
            
        self.veo_client = genai.Client(api_key=self.api_key)

def generate_response(self, messages: List[Dict], system_prompt: str, file_data: Optional[Dict] = None) -> Generator:
        """Hybrid Brain: Gemini for Vision, PyTorch for Text."""
        from google.genai import types

        if file_data and file_data.get('mime', '').startswith(('image/', 'application/pdf')):
            print(f"[BartBot] Image/PDF detected. Routing to Gemini for analysis.")
            
            contents = [
                f"SYSTEM INSTRUCTION: {system_prompt}",
                messages[-1]["content"],
                types.Part.from_bytes(
                    data=file_data['bytes'], 
                    mime_type=file_data['mime']
                )
            ]
            
            try:
                response = self.veo_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=contents
                )
                yield response.text
                return
            except Exception as e:
                yield f"Bartholemew's eyes are blurry! Error: {str(e)}"
                return

        try:
            last_prompt = messages[-1]["content"]
            mega_prompt = f"{system_prompt}\n\nUSER: {last_prompt}\nBARTHOLEMEW:"
            
            response = requests.post(self.local_api_url, json={"prompt": mega_prompt, "max_tokens": 100})
            response.raise_for_status()
            yield response.json()["response"]
            
        except Exception as e:
            yield f"My local brain is stalled: {str(e)}"

    def generate_image(self, prompt: str) -> bytes:
        """100% Hugging Face FLUX - Stripped out the Gemini prompt enhancement"""
        from huggingface_hub import InferenceClient
        
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise Exception("HF_TOKEN missing in your environment or secrets for image generation.")
        
        print(f"[BartBot] Painting image via FLUX: '{prompt}'")
        client = InferenceClient(api_key=hf_token)
        image = client.text_to_image(prompt, model="black-forest-labs/FLUX.1-schnell")
        
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        return img_byte_arr.getvalue()
    
def generate_video(self, prompt: str, image_data: bytes = None) -> bytes:
        """Powered exclusively by Google Veo (Text-to-Video AND Image-to-Video)"""
        print(f"[BartBot] Sending video request to Google Veo: '{prompt}'")
        
        try:
            model_name = "veo-3.1-fast-generate-preview" 
            
            config = types.GenerateVideosConfig(
                aspect_ratio="16:9",
                person_generation="allow_adult" 
            )
            
            if image_data:
                print("[BartBot] Image detected! Packaging for Image-to-Video generation.")
                video_payload = [
                    prompt,
                    types.Part.from_bytes(data=image_data, mime_type="image/png")
                ]
            else:
                print("[BartBot] No image detected. Proceeding with pure Text-to-Video generation.")
                video_payload = prompt

            operation = self.veo_client.models.generate_videos(
                model=model_name,
                prompt=video_payload, 
                config=config
            )
            
            print("[BartBot] Veo is rendering... this will take a moment.")
            
            while not operation.done:
                time.sleep(5)
                operation = self.veo_client.models.get_operation(operation.name)
                
            if operation.error:
                raise Exception(f"Veo Error: {operation.error.message}")
                
            result = operation.result
            if hasattr(result, 'generated_videos') and len(result.generated_videos) > 0:
                print(f"[BartBot] Veo rendering complete!")
                return result.generated_videos[0].video.video_bytes
            else:
                raise Exception("Veo completed the job, but no video bytes were returned.")
                
        except Exception as e:
            error_msg = f"Veo Video generation failed: {e}"
            print(f"[ERROR] {error_msg}")
            raise Exception(error_msg)