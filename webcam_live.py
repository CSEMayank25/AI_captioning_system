import cv2
import torch
import pyttsx3
import time
import threading
import queue
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# Queue for non-blocking offline Speech Synthesis (TTS)
speech_queue = queue.Queue()

def speech_worker():
    """Worker thread to process text-to-speech requests sequentially without freezing the video feed."""
    try:
        engine = pyttsx3.init()
        # Reduce speech rate slightly for better clarity/accessibility
        rate = engine.getProperty('rate')
        engine.setProperty('rate', max(rate - 20, 150))
    except Exception as e:
        print(f"[!] TTS Engine Initialization failed: {e}")
        return

    while True:
        text = speech_queue.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[!] Speech playback error: {e}")
        finally:
            speech_queue.task_done()

# Start background speech thread
speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

# Initialize Hardware Status
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== Starting System [Device: {device}] ===")

# Load model and feature extractors
model_name = "nlpconnect/vit-gpt2-image-captioning"
print("Loading pre-trained ViT-GPT2 model weights...")
try:
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
    feature_extractor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("[Success] Model loaded successfully.")
except Exception as e:
    print(f"[!] Failed to load model weights: {e}")
    exit(1)

# Initialize Camera
print("Initializing camera device...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[!] Error: Could not access camera (index 0). Please check connection.")
    # Fallback to demo mode if no webcam is connected
    print("[Info] Entering Demo mode with static image simulation.")
    cap = None

# Controls instructions
print("\nControls:")
print("  - [SPACE]: Generate caption for current frame and read it aloud")
print("  - [C]: Toggle continuous captioning mode (every 5 seconds)")
print("  - [U]: Upload/Select a local image to describe")
print("  - [Q]: Quit program")

last_caption_time = 0.0
continuous_mode = False
caption_interval = 5.0 # seconds
current_caption = "Press SPACE to capture a caption."

# If we are in demo mode, load a local image to simulate the camera
demo_image_path = "indian-tiger-relaxed-grass-ebdgp84hp0kc0owd.jpg"
if cv2.os.path.exists(demo_image_path):
    demo_image = cv2.imread(demo_image_path)
else:
    # Create a placeholder dummy frame
    import numpy as np
    demo_image = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(demo_image, "No Webcam Detected & No Demo Image", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

showing_uploaded = False
uploaded_frame = None

try:
    while True:
        if showing_uploaded and uploaded_frame is not None:
            frame = uploaded_frame.copy()
        elif cap is not None:
            ret, frame = cap.read()
            if not ret:
                print("[!] Failed to grab webcam frame. Falling back to Demo mode.")
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                frame = demo_image.copy()
        else:
            frame = demo_image.copy()

        # Create display copy to avoid drawing overlays on the raw frame fed into the model
        display_frame = frame.copy()
        
        # Add graphical dashboard background overlay for a premium look
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (display_frame.shape[1], 80), (30, 30, 30), -1)
        cv2.rectangle(overlay, (0, display_frame.shape[0] - 60), (display_frame.shape[1], display_frame.shape[0]), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)

        # Draw UI Texts
        if showing_uploaded:
            status_text = "Mode: Uploaded Image (SPACE/C to resume)"
            status_color = (255, 92, 139) # Purplish pink
        else:
            status_text = f"Mode: {'Continuous (5s)' if continuous_mode else 'Manual (SPACE)'}"
            status_color = (0, 255, 128) # Emerald green
            
        cv2.putText(display_frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
        cv2.putText(display_frame, "SPACE: Trigger | C: Mode | U: Upload | Q: Quit", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Text wrapping helper for the overlay caption
        caption_display = f"Description: {current_caption}"
        if len(caption_display) > 65:
            cv2.putText(display_frame, caption_display[:65] + "-", (15, display_frame.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)
            cv2.putText(display_frame, caption_display[65:], (15, display_frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)
        else:
            cv2.putText(display_frame, caption_display, (15, display_frame.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)

        cv2.imshow("Live Accessible Image Captioner", display_frame)

        # Keyboard interaction
        key = cv2.waitKey(1) & 0xFF
        
        trigger_caption = False
        upload_triggered = False
        
        if key == ord(' '):
            if showing_uploaded:
                showing_uploaded = False
                current_caption = "Resumed live webcam. Press SPACE to capture."
                print("[Info] Resumed live webcam.")
            else:
                trigger_caption = True
        elif key == ord('c') or key == ord('C'):
            if showing_uploaded:
                showing_uploaded = False
                print("[Info] Resumed live webcam.")
            continuous_mode = not continuous_mode
            print(f"[Info] Continuous Mode toggled to: {continuous_mode}")
        elif key == ord('u') or key == ord('U'):
            upload_triggered = True
        elif key == ord('q') or key == ord('Q'):
            break

        # Periodic check for continuous captioning
        if not showing_uploaded and continuous_mode and (time.time() - last_caption_time > caption_interval):
            trigger_caption = True

        if upload_triggered:
            continuous_mode = False
            print("[Info] Opening file selector dialog...")
            try:
                import tkinter as tk
                from tkinter import filedialog
                
                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                file_path = filedialog.askopenfilename(
                    title="Select Image to Describe",
                    filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")]
                )
                root.destroy()
                
                if file_path:
                    print(f"[Info] Loading image: {file_path}")
                    uploaded_img = cv2.imread(file_path)
                    if uploaded_img is not None:
                        # Convert BGR -> RGB for PIL
                        rgb_uploaded = cv2.cvtColor(uploaded_img, cv2.COLOR_BGR2RGB)
                        pil_uploaded = Image.fromarray(rgb_uploaded)
                        
                        print("Running description engine on uploaded image...")
                        pixel_values = feature_extractor(images=pil_uploaded, return_tensors="pt").pixel_values.to(device)
                        output_ids = model.generate(pixel_values, max_length=50, num_beams=4)
                        text_caption = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                        
                        current_caption = f"The image exhibits: {text_caption}."
                        print(f"[Upload Output]: {current_caption}")
                        
                        # Read aloud
                        speech_queue.put(current_caption)
                        
                        showing_uploaded = True
                        uploaded_frame = uploaded_img
                    else:
                        print("[!] Error: Could not read selected image file.")
                else:
                    print("[Info] Image selection cancelled.")
            except Exception as e:
                print(f"[!] File selection dialog failed: {e}")
                current_caption = "Error opening file selection dialog."

        if trigger_caption:
            last_caption_time = time.time()
            print("Capturing frame and running description engine...")
            
            # Convert frame color space BGR -> RGB for PIL representation
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            
            try:
                # Feature extraction + Auto-regressive GPT-2 sequence generation
                pixel_values = feature_extractor(images=pil_img, return_tensors="pt").pixel_values.to(device)
                output_ids = model.generate(pixel_values, max_length=50, num_beams=4)
                text_caption = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                
                # Format final descriptive Alt-Text
                current_caption = f"The image exhibits: {text_caption}."
                print(f"[Output]: {current_caption}")
                
                # Push caption to the non-blocking queue
                speech_queue.put(current_caption)
                
            except Exception as e:
                print(f"[!] Inference failed: {e}")
                current_caption = "Error generating caption."

finally:
    # Cleanup camera resource and windows
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    # Signal speech worker thread to finish
    speech_queue.put(None)
    print("Program closed successfully.")
