import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import base64
import io
import torch
import uvicorn
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# Initialize Hardware Status
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== Starting FastAPI Vision Server [Device: {device}] ===")

# Load pre-trained ViT-GPT2 models
model_name = "nlpconnect/vit-gpt2-image-captioning"
print("Loading model weights and tokenizers...")
try:
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("[Success] Model loaded successfully.")
except Exception as e:
    print(f"[!] Failed to load model weights: {e}")
    exit(1)

# FastAPI initialization
app = FastAPI(title="Live Accessible Captioner API")

# Setup CORS for absolute routing safety
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request validation schema
class ImagePayload(BaseModel):
    image: str # Base64 encoded JPEG string

@app.get("/", response_class=HTMLResponse)
async def get_index():
    """Serve the main web dashboard interface."""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found. Make sure index.html exists in the same folder.")

@app.post("/api/caption")
async def generate_caption(payload: ImagePayload):
    """Decode incoming base64 frame data, extract features, and return alt-text caption."""
    try:
        # Decode base64 image data
        image_data = base64.b64decode(payload.image)
        image = Image.open(io.BytesIO(image_data))
        
        # Ensure RGB format for ViT processor compatibility
        if image.mode != "RGB":
            image = image.convert("RGB")
            
    except Exception as e:
        print(f"[!] Image decoding failure: {e}")
        raise HTTPException(status_code=400, detail="Invalid image encoding payload.")

    try:
        # Feature extraction using the Vision Transformer (ViT) Encoder
        pixel_values = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)
        
        # Generate text sequence conceptually using GPT-2 Language Decoder
        # Note: Greedy decoding with num_beams=4 for maximum descriptive output stability
        output_ids = model.generate(pixel_values, max_length=50, num_beams=4)
        text_caption = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        
        # Enhance caption with accessibility formatting prefix
        accessibility_formatted_caption = f"The image exhibits: {text_caption}."
        print(f"[API Inference] Generated caption: {accessibility_formatted_caption}")
        
        return {"caption": accessibility_formatted_caption}

    except Exception as e:
        print(f"[!] Inference generation error: {e}")
        raise HTTPException(status_code=500, detail="Model caption generation failed.")

if __name__ == "__main__":
    # Start ASGI server on localhost port 8050
    print("Launching Uvicorn ASGI Server...")
    uvicorn.run(app, host="127.0.0.1", port=8050)
