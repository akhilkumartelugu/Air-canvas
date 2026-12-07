# Air Canvas
 
Air Canvas is a webcam-based Python application that lets users draw neon artwork in the air and control presentation slides using hand gestures, without a mouse or keyboard.
 
It uses MediaPipe's Hand Landmarker model to track the hand in real time, and OpenCV to process the video and render the drawing.
 
## Features
 
- **Draw mode:** draw with the index finger, select colours and brush size from an on-screen toolbar, and erase, undo, clear or save the drawing.
- **Slide mode:** change slides with a palm swipe, and start, blank or end a slideshow using gestures.
- **Visual effects:** neon glow, rainbow brush and a particle trail.
- **Stable tracking:** majority-vote gesture detection and adaptive smoothing reduce jitter and false triggers.
- **Automatic setup:** the hand-tracking model is downloaded on the first run.
 
## Gestures
 
| Gesture | Draw mode | Slide mode |
|---|---|---|
| Point (index finger) | Draw | - |
| Peace (index + middle) | Hover over a toolbar button to select it | Hold: black screen |
| Three fingers | Eraser | - |
| Open palm | Hold: clear canvas | Swipe left / right: next / previous slide |
| Thumbs up | Hold: save drawing | Hold: start slideshow |
| Rock (index + pinky) | Hold: undo last stroke | Hold: end slideshow |
 
## Keyboard Shortcuts
 
The camera window must be in focus for these to work.
 
| Key | Action |
|---|---|
| `M` | Switch between draw and slide mode |
| `C` | Clear canvas |
| `U` | Undo |
| `S` | Save drawing |
| `G` | Toggle glow |
| `B` | Toggle background dimming |
| `H` | Show or hide help |
| `F` | Toggle fullscreen |
| `+` / `-` | Increase / decrease brush size |
| `Q` or `Esc` | Quit |
 
## Requirements
 
- Python 3.9 or later
- A working webcam
- Libraries: `opencv-python`, `mediapipe`, `numpy`, `pyautogui`
 
## Installation
 
```bash
git clone https://github.com/<your-username>/air-canvas.git
cd air-canvas
pip install opencv-python mediapipe numpy pyautogui
```
 
## Usage
 
```bash
python air_canvas.py
```
 
Optional arguments:
 
| Argument | Description |
|---|---|
| `--slides` | Start in slide mode |
| `--camera N` | Use webcam number `N` (default: 0) |
| `--width W` | Camera width in pixels (default: 1280) |
| `--height H` | Camera height in pixels (default: 720) |
 
Saved drawings are stored in the `drawings/` folder.
 
**Note for slide mode:** gestures send keyboard commands (such as the arrow keys and `F5`) to the active window, so make sure your presentation software is in focus.
 
## How It Works
 
1. Each video frame is analysed by MediaPipe, which returns 21 landmarks for the hand.
2. A finger is considered "up" when its tip is farther from the wrist than its middle joint.
3. The finger combination is mapped to a gesture, which is then confirmed by a majority vote over the last few frames.
4. The fingertip position is smoothed and drawn onto a separate canvas layer, which is blended with the camera feed.
5. Gestures held for a set time trigger actions such as clear, save, undo and slideshow control.
 
## Tech Stack
 
- Python
- OpenCV
- MediaPipe (Hand Landmarker)
- NumPy
- PyAutoGUI
 
## Future Improvements
 
- Two-hand support
- Shape recognition
- Colour picker wheel
 
## License
 
This project is open source. Add a license of your choice (for example, MIT) before publishing.
 
