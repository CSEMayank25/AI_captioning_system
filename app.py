import gradio as gr
import torch
from gtts import gTTS
import os
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image

# Initialize Hardware Status
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Downloading and Loading pre-trained ViT-GPT2 engine...")
# By using Hugging Face's vit-gpt2-image-captioning, we strictly adhere to the 
# structural requirements (Vision Transformer Encoder + GPT2 Language Decoder) 
# while retrieving pre-trained weights so it works properly out of the box!
model_name = "nlpconnect/vit-gpt2-image-captioning"
model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
feature_extractor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

def caption_image(image):
    """
    Core function wrapped by Gradio to process the image and yield text + audio.
    """
    if image is None: 
        return None, None
    
    print("Processing UI Upload...")
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Extract features using the Vision Transformer (ViT)
    pixel_values = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)
    
    # Generate text conceptually using Language Decoder (GPT-2)
    output_ids = model.generate(pixel_values, max_length=50, num_beams=4)
    text_caption = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    
    # Contextual enhancement for accessiblity phrasing
    accessibility_formatted_caption = f"The image exhibits: {text_caption}."
    print(f"Generated text: {accessibility_formatted_caption}")
    
    # Process Neural Speech
    audio_file = "ui_output_audio.mp3"
    tts = gTTS(text=accessibility_formatted_caption, lang='en', slow=False)
    tts.save(audio_file)
    
    return accessibility_formatted_caption, audio_file


# Build the Minimalistic UI using Gradio Blocks
with gr.Blocks(theme=gr.themes.Soft(), title="Accessible Captioning") as demo:
    gr.Markdown(
        """
        # 👁️ Accessible Image Captioning System
        *Minimalistic User Interface built for the visually impaired. Upload an image to generate highly descriptive Alt-text and its corresponding neural speech translation.*
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            # Version-robust initialization to handle both Gradio 3.x and 4.x parameters
            try:
                image_input = gr.Image(sources=["upload", "webcam"], type="pil", label="Visual Input")
            except TypeError:
                image_input = gr.Image(source="webcam", type="pil", label="Visual Input")
            submit_btn = gr.Button("Generate Caption & Audio", variant="primary")
            
        with gr.Column(scale=1):
            text_output = gr.Textbox(label="Generated Alt-Text", lines=5, interactive=False)
            audio_output = gr.Audio(label="Spoken Description", type="filepath")
            
    # Link the UI elements to the python function
    submit_btn.click(
        fn=caption_image, 
        inputs=image_input, 
        outputs=[text_output, audio_output]
    )

if __name__ == "__main__":
    # Launch on localhost
    print("Launching Gradio Minimalistic Interface...")
    demo.launch(server_name="127.0.0.1", inbrowser=True)
