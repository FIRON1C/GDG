"""
MediaPipe-based hand and finger detection.
Requires Python 3.12 or earlier (MediaPipe incompatible with 3.13+)
"""
import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False
    print("[MediaPipeDetector] MediaPipe not available - install with: pip install mediapipe")

class MediaPipeHandDetector:
    def __init__(self):
        if not HAS_MEDIAPIPE:
            raise RuntimeError("MediaPipe not available")
        
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
    def count_fingers(self, landmarks, handedness='Right'):
        """
        Count extended fingers using landmark positions.
        Returns list of 5 bools [thumb, index, middle, ring, pinky]
        """
        lm = landmarks.landmark
        fingers = []
        
        # Thumb - check horizontal extension
        thumb_tip = lm[4]
        thumb_ip = lm[3]
        
        if handedness == 'Right':
            thumb_extended = thumb_tip.x < thumb_ip.x
        else:
            thumb_extended = thumb_tip.x > thumb_ip.x
        
        fingers.append(thumb_extended)
        
        # Other 4 fingers - check vertical extension
        finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
        finger_pips = [6, 10, 14, 18]  # PIP joints
        
        for tip_idx, pip_idx in zip(finger_tips, finger_pips):
            tip = lm[tip_idx]
            pip = lm[pip_idx]
            
            # Finger extended if tip is above PIP joint
            extended = tip.y < pip.y
            fingers.append(extended)
        
        return fingers
    
    def detect_and_count(self, frame):
        """
        Detect hand and count fingers.
        Returns: (finger_count, hand_center_x, annotated_frame)
        """
        h, w = frame.shape[:2]
        annotated = frame.copy()
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        finger_count = 0
        hand_center_x = None
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get handedness
            handedness = 'Right'
            if results.multi_handedness:
                handedness = results.multi_handedness[0].classification[0].label
            
            # Count fingers
            fingers_extended = self.count_fingers(hand_landmarks, handedness)
            finger_count = sum(fingers_extended)
            
            # Get hand center (wrist position)
            wrist = hand_landmarks.landmark[0]
            hand_center_x = wrist.x
            
            # Draw landmarks on black background
            black_bg = np.zeros_like(frame)
            self.mp_drawing.draw_landmarks(
                black_bg,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3),
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
            
            # Draw fingertips with color coding
            fingertip_ids = [4, 8, 12, 16, 20]
            for i, tip_id in enumerate(fingertip_ids):
                tip = hand_landmarks.landmark[tip_id]
                x = int(tip.x * w)
                y = int(tip.y * h)
                
                # Yellow if extended, gray if not
                color = (0, 255, 255) if fingers_extended[i] else (128, 128, 128)
                cv2.circle(black_bg, (x, y), 12, color, -1)
                cv2.circle(black_bg, (x, y), 15, (255, 255, 255), 2)
            
            # Draw finger count
            cv2.putText(black_bg, f"Fingers: {finger_count}", (10, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            
            # Lane indicator
            if finger_count == 2:
                lane_text = "LEFT LANE"
                lane_color = (0, 165, 255)
            elif finger_count == 3:
                lane_text = "MIDDLE LANE"
                lane_color = (0, 255, 0)
            elif finger_count == 4:
                lane_text = "RIGHT LANE"
                lane_color = (255, 0, 0)
            else:
                lane_text = "NO CONTROL"
                lane_color = (128, 128, 128)
            
            cv2.putText(black_bg, lane_text, (w - 350, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, lane_color, 3)
            
            # Header
            cv2.putText(black_bg, "MediaPipe Hand Tracking", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            annotated = black_bg
        else:
            # No hand detected - show message on black background
            black_bg = np.zeros_like(frame)
            cv2.putText(black_bg, "No hand detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            annotated = black_bg
        
        return finger_count, hand_center_x, annotated
    
    def __del__(self):
        if hasattr(self, 'hands'):
            self.hands.close()
