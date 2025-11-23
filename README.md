# Gesture-Controlled Driving Game

A Python-based driving game controlled entirely by hand gestures using MediaPipe hand tracking and Pygame.

## Features
- **Gesture Controls**: Use 2, 3, or 4 fingers to control lane changes (left, middle, right)
- **MediaPipe Hand Tracking**: Accurate real-time hand detection with landmark visualization
- **Game Statistics**: Timer and vehicle dodge counter
- **Auto-acceleration**: Cruise control with smooth lane transitions
- **Real-time Feedback**: Visual hand skeleton display with finger detection

## Requirements
- Python 3.12.x (64-bit) - **Required for MediaPipe compatibility**
- Webcam for hand detection
- Windows/macOS/Linux

## Installation

**Important**: MediaPipe requires Python 3.12 or lower. Python 3.13+ is not supported.

1. **Install Python 3.12** (if not already installed):
   - Download from https://www.python.org/downloads/
   - Make sure to select the 64-bit version

2. **Clone the repository**:
   ```bash
   git clone https://github.com/FIRON1C/GDG.git
   cd GDG
   ```

3. **Install dependencies**:
   ```bash
   pip install -r REQUIREMENTS.TXT
   ```
   
   Or install manually:
   ```bash
   pip install pygame mediapipe opencv-python numpy
   ```

## How to Run

**Windows** (with Python 3.12):
```bash
py -3.12-64 main.py
```

**macOS/Linux**:
```bash
python3.12 main.py
```

## How to Play

1. **Start the game**: Run main.py
2. **Position your hand**: Show your hand to the webcam
3. **Control the car**:
   - **2 fingers** → Move to LEFT lane
   - **3 fingers** → Move to MIDDLE lane
   - **4 fingers** → Move to RIGHT lane
4. **Objective**: Dodge oncoming vehicles for as long as possible
5. **Stats**: Timer and dodge counter display on screen
6. **Game Over**: Shows your final time and vehicles dodged

## Controls
- **Hand gestures**: Control lane changes
- **ESC**: Quit game
- **Space**: Restart after game over

## Files
- `main.py` — Main game loop and rendering
- `gesture_recognition.py` — Gesture tracking thread with debouncing
- `mediapipe_hand_detector.py` — MediaPipe hand tracking (primary detector)
- `opencv_hand_detector.py` — OpenCV fallback detector
- `lanes.py` — NPC vehicle management and collision detection
- `input_manager.py` — Lane change interpolation system
- `levels/level_01.json` — Game configuration

## Troubleshooting

**MediaPipe installation fails**:
- Ensure you're using Python 3.12 or lower (not 3.13+)
- Use 64-bit Python version
- Run: `py -3.12-64 -m pip install mediapipe`

**Camera not detected**:
- Check camera permissions in system settings
- Ensure no other application is using the webcam

**Slow performance**:
- Close other applications using the webcam
- Ensure good lighting conditions
- Reduce game window size if needed

## Credits
Built with:
- [MediaPipe](https://mediapipe.dev/) - Hand tracking
- [Pygame](https://www.pygame.org/) - Game framework
- [OpenCV](https://opencv.org/) - Computer vision

## License
MIT License - Feel free to modify and distribute
