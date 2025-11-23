```markdown
# Gesture-Controlled Driving Game (Python / VS Code Starter)

Overview
- This is a minimal, end-to-end Python starter for a gesture-controlled driving game.
- Hand gestures are detected with MediaPipe (no OCR). The gesture tracker runs in a thread and posts events to a queue. The game (Pygame) runs in the main thread and reads events to control a simple car.
- MVP gestures:
  - POINT (index finger extended) -> accelerate
  - FIST (no fingers) -> brake
  - PALM (all five fingers) -> coast / stop accelerating
- Steering: index fingertip X position (relative to frame) maps to steering left/center/right.

Files
- gesture_recognition.py — MediaPipe + OpenCV tracker (emits events to a queue)
- main.py — Runs the tracker thread and the Pygame demo (car physics + UI)
- requirements.txt — pip dependencies
- .vscode/launch.json — VS Code debug configs

Setup (Windows/macOS/Linux)
1. Create & activate a virtual environment:
   - python -m venv .venv
   - Windows: .venv\Scripts\activate
   - macOS/Linux: source .venv/bin/activate

2. Install dependencies:
   - pip install -r requirements.txt

3. Run:
   - python main.py

Controls & usage
- When the webcam window is active, use hand gestures in front of the camera.
- Visual feedback in the Pygame window shows current confirmed gesture and steering.
- Press ESC in the Pygame window to quit.
- In the webcam window, press 's' to toggle recording landmark vectors to gesture_data.csv (useful if you later want to train a classifier).

Notes & tips
- Start with good lighting and a plain background for best tracking.
- The tracker debounces gestures (default hold 200 ms) to reduce false positives.
- If you want more gestures or dynamic gestures, collect data (press 's') and train a temporal model.
- For a web or Unity version later, you can reuse the same gesture definitions and mapping logic.

Next steps I can provide (pick one)
- A training notebook to train a static/dynamic gesture classifier from recorded CSV.
- A Web starter that uses MediaPipe Hands JS + Phaser to run in browser.
- A Unity starter (C# socket listener) and instructions for running the Python tracker and sending events to Unity.

```