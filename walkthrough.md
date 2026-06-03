# Webcam Live Captioning Interface Walkthrough

I have implemented a premium, real-time web interface for live webcam captioning that brings zero-latency execution, smooth frame rates, and visual excellence.

---

## 🖼️ Application Interfaces Comparison

Here is a visual progression of the two interfaces now available in the project:

````carousel
![Gradio Snapshot UI](file:///C:/Users/csema/.gemini/antigravity-ide/brain/cf98973a-30fe-46e3-94b4-9186ef0da03b/gradio_interface_1780467614305.png)
Gradio Web UI: Supports file uploads and manual webcam snapshot descriptions.
<!-- slide -->
![FastAPI WebRTC Web Dashboard](file:///C:/Users/csema/.gemini/antigravity-ide/brain/cf98973a-30fe-46e3-94b4-9186ef0da03b/dashboard_loaded_1780474304671.png)
Glassmorphic Dashboard UI: Fully responsive 30 FPS webcam feed, browser Speech Synthesis, continuous loop captioning, and scrollable session logs.
````

---

## 👁️ The Web Webcam Dashboard Design

The web interface is hosted by a self-contained FastAPI server and rendered in modern dark-theme glassmorphism:

### Key Features
- **Lag-Free Camera Feed**: Video is captured client-side using `navigator.mediaDevices.getUserMedia` and rendered in browser at 30 FPS. Capturing a caption uploads a single frame snapshot to the FastAPI backend, which keeps the camera feed perfectly fluid.
- **Zero-Latency Neural Speech**: Integrates the browser's native Web Speech API (`window.speechSynthesis`). This plays back natural vocal captions locally in the client browser without downloading MP3 audio files.
- **Flexible Settings Dashboard**:
  - **Voice Synthesis Toggle**: Easily enable or disable voice feedback.
  - **Continuous Loop Mode**: Caption the camera feed automatically at regular intervals.
  - **Analysis Interval Slider**: Dynamically adjust the captioning check rate from 3 seconds to 15 seconds.
- **Session History Log**: Review all descriptions generated in the current session with automatic timestamps.

---

## 🚀 How to Run the Web Dashboard

The FastAPI backend server is currently running in the background. 

1. Simply open your web browser and navigate to:
   [**http://127.0.0.1:8050**](http://127.0.0.1:8050)
2. Grant the browser camera permissions.
3. Click **Start Camera** to begin the live feed.
4. Use **Capture Description** for a manual caption, or toggle **Continuous Loop** to auto-caption the feed periodically.

*If you ever need to restart the server manually, execute the following in your terminal:*
```powershell
python app_server.py
```
