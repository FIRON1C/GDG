"""
ONNX-based hand landmark detector with ROBUST finger counting pipeline:
1. Detect hand region using OpenCV skin detection
2. Generate synthetic 21 hand landmarks from contour
3. Use industrial-grade finger counting with:
   - OneEuro filtering for smooth landmarks
   - Median spike rejection
   - Per-finger FSM debouncing
   - Angle-based geometric tests

Works with Python 3.13+
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List
from collections import deque
import os
import time

# Import ROBUST finger counting pipeline
try:
    from robust_finger_counting import (
        HandTracker, map_normalized_landmarks_to_bbox,
        compute_finger_observations
    )
    ROBUST_COUNTING_AVAILABLE = True
except ImportError:
    ROBUST_COUNTING_AVAILABLE = False
    print("[CRITICAL] robust_finger_counting.py not found!")

# Try to import ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


class ONNXHandDetector:
    def __init__(self):
        """Initialize hand detector with ROBUST counting pipeline"""
        print("[ONNXHandDetector] Initializing ROBUST hand landmark detector...")
        
        self.kernel = np.ones((5, 5), np.uint8)
        
        # Use ROBUST HandTracker for industrial-grade stability
        if ROBUST_COUNTING_AVAILABLE:
            self.hand_tracker = HandTracker(max_dist=80.0)
            print("[Detection] Using ROBUST pipeline: OneEuro + Median + FSM")
        else:
            self.hand_tracker = None
            print("[ERROR] Robust counting not available!")
        
        # ONNX model session (disabled - untrained)
        self.onnx_session = None
        self.use_onnx = False
        
        # Disable untrained ONNX model
        model_path = "hand_landmark_model.onnx"
        if os.path.exists(model_path):
            print(f"[ONNX] Found model: {model_path} (untrained - DISABLED)")
        print("[Detection] OpenCV contour → synthetic landmarks → ROBUST counting")
        
    def estimate_landmarks_from_contour(self, hand_contour, bbox, frame_shape):
        """
        Generate synthetic 21 landmarks from hand contour (OpenCV-based estimation).
        This provides landmarks for the robust counting algorithm even without ONNX model.
        Returns: numpy array shape (21, 2) with normalized coordinates
        """
        x1, y1, x2, y2 = bbox
        h, w = frame_shape[:2]
        
        # Initialize landmarks array
        landmarks = np.zeros((21, 2), dtype=np.float32)
        
        # Get hand properties
        M = cv2.moments(hand_contour)
        if M["m00"] == 0:
            return None
        
        cx_roi = int(M["m10"] / M["m00"])
        cy_roi = int(M["m01"] / M["m00"])
        
        # Normalize to frame coordinates
        cx = (cx_roi + x1) / w
        cy = (cy_roi + y1) / h
        
        # Get convex hull and defects for fingertip detection
        hull_indices = cv2.convexHull(hand_contour, returnPoints=False)
        if len(hull_indices) < 4:
            return None
        
        hull = cv2.convexHull(hand_contour, returnPoints=True)
        
        # Get bounding rect for hand
        rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(hand_contour)
        
        # Estimate wrist (bottom center of hand)
        wrist_x = (cx_roi + rect_x + rect_w // 2) / 2
        wrist_y = rect_y + rect_h
        landmarks[0] = [wrist_x / w, wrist_y / h]  # WRIST
        
        # Find fingertip candidates (peaks in convex hull)
        palm_center = (cx_roi, cy_roi)
        fingertip_candidates = []
        
        for i in range(len(hull)):
            curr = hull[i][0]
            
            # Distance from palm center
            dist = np.sqrt((curr[0] - palm_center[0])**2 + (curr[1] - palm_center[1])**2)
            
            # Check if it's in upper region (potential fingertip)
            if curr[1] < cy_roi and dist > rect_h * 0.35:
                # Check angle
                prev_idx = (i - 3) % len(hull)
                next_idx = (i + 3) % len(hull)
                prev = hull[prev_idx][0]
                next = hull[next_idx][0]
                
                v1 = np.array([prev[0] - curr[0], prev[1] - curr[1]], dtype=float)
                v2 = np.array([next[0] - curr[0], next[1] - curr[1]], dtype=float)
                
                len_v1 = np.linalg.norm(v1)
                len_v2 = np.linalg.norm(v2)
                
                if len_v1 > 0 and len_v2 > 0:
                    cos_angle = np.dot(v1, v2) / (len_v1 * len_v2)
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    angle = np.arccos(cos_angle)
                    
                    if angle < np.pi * 0.55:
                        fingertip_candidates.append({
                            'pos': curr,
                            'dist': dist,
                            'angle': angle
                        })
        
        # Sort by y position (top to bottom) then by x
        fingertip_candidates.sort(key=lambda f: (f['pos'][1], f['pos'][0]))
        
        # Remove duplicates
        filtered_tips = []
        min_dist = rect_w * 0.15
        for tip in fingertip_candidates:
            is_unique = True
            for existing in filtered_tips:
                d = np.sqrt((tip['pos'][0] - existing['pos'][0])**2 + 
                           (tip['pos'][1] - existing['pos'][1])**2)
                if d < min_dist:
                    is_unique = False
                    break
            if is_unique:
                filtered_tips.append(tip)
        
        # Limit to 5 fingertips
        filtered_tips = filtered_tips[:5]
        
        # Sort fingertips left to right to assign to fingers
        filtered_tips.sort(key=lambda f: f['pos'][0])
        
        # Estimate finger landmarks based on detected tips
        # For each finger: MCP, PIP, DIP, TIP
        finger_indices = [
            (1, 2, 3, 4),    # Thumb
            (5, 6, 7, 8),    # Index
            (9, 10, 11, 12), # Middle
            (13, 14, 15, 16),# Ring
            (17, 18, 19, 20) # Pinky
        ]
        
        # MCPs spread across palm
        palm_y = cy_roi + rect_h * 0.2
        mcp_positions = [
            (rect_x + rect_w * 0.15, palm_y),  # Thumb MCP
            (rect_x + rect_w * 0.3, palm_y - rect_h * 0.1),   # Index MCP
            (rect_x + rect_w * 0.5, palm_y - rect_h * 0.15),  # Middle MCP
            (rect_x + rect_w * 0.7, palm_y - rect_h * 0.1),   # Ring MCP
            (rect_x + rect_w * 0.85, palm_y),  # Pinky MCP
        ]
        
        # Assign MCPs
        for i, (cmc, mcp, pip, dip, tip_idx) in enumerate(finger_indices):
            mcp_x, mcp_y = mcp_positions[i]
            landmarks[mcp] = [(mcp_x + x1) / w, (mcp_y + y1) / h]
            
            # If we have a detected fingertip for this finger
            if i < len(filtered_tips):
                tip_pos = filtered_tips[i]['pos']
                tip_x, tip_y = tip_pos
                
                # Interpolate PIP and DIP between MCP and TIP
                landmarks[pip] = [
                    ((mcp_x * 0.6 + tip_x * 0.4) + x1) / w,
                    ((mcp_y * 0.6 + tip_y * 0.4) + y1) / h
                ]
                landmarks[dip] = [
                    ((mcp_x * 0.3 + tip_x * 0.7) + x1) / w,
                    ((mcp_y * 0.3 + tip_y * 0.7) + y1) / h
                ]
                landmarks[tip_idx] = [(tip_x + x1) / w, (tip_y + y1) / h]
            else:
                # Finger not extended - curl it down
                curl_offset = rect_h * 0.15
                landmarks[pip] = [(mcp_x + x1) / w, ((mcp_y + curl_offset) + y1) / h]
                landmarks[dip] = [(mcp_x + x1) / w, ((mcp_y + curl_offset * 1.5) + y1) / h]
                landmarks[tip_idx] = [(mcp_x + x1) / w, ((mcp_y + curl_offset * 2) + y1) / h]
            
            # CMC (base of finger) - between wrist and MCP
            landmarks[cmc] = [
                (wrist_x * 0.3 + mcp_x * 0.7 + x1) / w,
                (wrist_y * 0.3 + mcp_y * 0.7 + y1) / h
            ]
        
        return landmarks
    
    def preprocess_for_onnx(self, image, target_size=(224, 224)):
        """Preprocess image for ONNX model input"""
        # Resize to model input size
        resized = cv2.resize(image, target_size)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose to (C, H, W)
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension -> (1, C, H, W)
        batched = np.expand_dims(transposed, axis=0)
        
        return batched
    
    def count_fingers_from_landmarks(self, landmarks, image_shape):
        """
        Count extended fingers from hand landmarks.
        Landmarks: 21 points with (x, y, visibility)
        
        Hand landmark indices (MediaPipe/standard):
        0: Wrist
        1-4: Thumb (1=base, 4=tip)
        5-8: Index (5=base, 8=tip)
        9-12: Middle (9=base, 12=tip)
        13-16: Ring (13=base, 16=tip)
        17-20: Pinky (17=base, 20=tip)
        """
        h, w = image_shape[:2]
        
        # Convert normalized coordinates to pixel coordinates
        points = []
        for lm in landmarks:
            x = int(lm[0] * w)
            y = int(lm[1] * h)
            vis = lm[2]
            points.append((x, y, vis))
        
        # Define finger indices (base, middle, tip)
        fingers = {
            'thumb': [1, 2, 3, 4],
            'index': [5, 6, 7, 8],
            'middle': [9, 10, 11, 12],
            'ring': [13, 14, 15, 16],
            'pinky': [17, 18, 19, 20]
        }
        
        wrist = points[0]
        finger_count = 0
        extended_fingers = []
        
        # Check each finger
        for finger_name, indices in fingers.items():
            base_idx = indices[0]
            mid_idx = indices[1]
            tip_idx = indices[3]
            
            base = points[base_idx]
            mid = points[mid_idx]
            tip = points[tip_idx]
            
            # Calculate distances from wrist
            dist_base = np.sqrt((base[0] - wrist[0])**2 + (base[1] - wrist[1])**2)
            dist_tip = np.sqrt((tip[0] - wrist[0])**2 + (tip[1] - wrist[1])**2)
            
            # Check if tip is farther from wrist than base (finger extended)
            # Also check if tip is above mid point (for vertical extension)
            is_extended = False
            
            if finger_name == 'thumb':
                # Thumb extends sideways - use horizontal distance
                is_extended = abs(tip[0] - base[0]) > abs(base[0] - wrist[0]) * 0.6
            else:
                # Other fingers extend upward
                # Tip should be above base (lower y value)
                # and farther from wrist
                is_extended = (tip[1] < base[1] - 15) and (dist_tip > dist_base * 0.85)
            
            if is_extended:
                finger_count += 1
                extended_fingers.append((finger_name, tip))
        
        return finger_count, extended_fingers, points
    
    def detect_with_onnx(self, frame):
        """Use ONNX model to detect hand landmarks and count fingers"""
        # First detect hand region for better results
        bbox, mask = self.detect_hand_bbox(frame)
        
        if bbox is None:
            return 0, None, [], []
        
        x1, y1, x2, y2 = bbox
        hand_roi = frame[y1:y2, x1:x2]
        
        if hand_roi.size == 0:
            return 0, None, [], []
        
        # Preprocess for ONNX
        input_tensor = self.preprocess_for_onnx(hand_roi)
        
        # Run inference
        try:
            input_name = self.onnx_session.get_inputs()[0].name
            output_name = self.onnx_session.get_outputs()[0].name
            
            result = self.onnx_session.run(
                [output_name],
                {input_name: input_tensor}
            )
            
            landmarks = result[0][0]  # Shape: (21, 3)
            
            # Adjust landmark coordinates to original frame
            adjusted_landmarks = []
            for lm in landmarks:
                # Scale from ROI coordinates to frame coordinates
                x_norm = (lm[0] * (x2 - x1) + x1) / frame.shape[1]
                y_norm = (lm[1] * (y2 - y1) + y1) / frame.shape[0]
                adjusted_landmarks.append([x_norm, y_norm, lm[2]])
            
            # Count fingers from landmarks
            finger_count, extended_fingers, points = self.count_fingers_from_landmarks(
                adjusted_landmarks, frame.shape
            )
            
            # Calculate hand center
            if len(points) > 0:
                center_x = points[0][0]  # Wrist x coordinate
                hand_center_x = center_x / frame.shape[1]
            else:
                hand_center_x = 0.5
            
            return finger_count, hand_center_x, points, extended_fingers
            
        except Exception as e:
            print(f"[ONNX] Inference error: {e}")
            return 0, None, [], []
    
    def detect_hand_bbox(self, frame):
        """Stage 1: Detect hand bounding box using enhanced skin color detection"""
        h, w = frame.shape[:2]
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(frame, 5, 50, 50)
        
        # YCrCb color space - primary detector for skin
        ycrcb = cv2.cvtColor(filtered, cv2.COLOR_BGR2YCrCb)
        lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
        upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
        
        # Morphological operations
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, mask
        
        # Filter contours
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # Minimum area for hand
            if area < 4000:
                continue
            
            # Maximum area
            if area > w * h * 0.6:
                continue
            
            x, y, bw, bh = cv2.boundingRect(cnt)
            
            # Reject extreme aspect ratios
            aspect_ratio = max(bw, bh) / (min(bw, bh) + 1)
            if aspect_ratio > 4:
                continue
            
            # Check solidity
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = area / hull_area
                if solidity < 0.45:
                    continue
            
            # Prefer upper portion of frame
            center_y = y + bh / 2
            if center_y < h * 0.75:
                score = area * 1.3
            else:
                score = area
            
            valid_contours.append((cnt, score))
        
        if not valid_contours:
            return None, mask
        
        # Get highest scoring contour
        largest, _ = max(valid_contours, key=lambda x: x[1])
        
        # Get bounding box
        x, y, bw, bh = cv2.boundingRect(largest)
        margin_x = int(bw * 0.25)
        margin_y = int(bh * 0.25)
        
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(w, x + bw + margin_x)
        y2 = min(h, y + bh + margin_y)
        
        return (x1, y1, x2, y2), mask
    
    def count_fingers_in_bbox(self, bbox, frame, mask):
        """Stage 2: Enhanced finger counting with improved peak detection"""
        x1, y1, x2, y2 = bbox
        
        # Extract ROI
        roi_mask = mask[y1:y2, x1:x2]
        
        if roi_mask.size == 0:
            return 0, None
        
        # Find hand contour in ROI
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0, None
        
        hand = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand)
        
        if area < 3000:  # Increased minimum area
            return 0, None
        
        # Get hand center
        M = cv2.moments(hand)
        if M["m00"] == 0:
            return 0, None
        
        cx_roi = int(M["m10"] / M["m00"])
        cy_roi = int(M["m01"] / M["m00"])
        cx = cx_roi + x1
        cy = cy_roi + y1
        hand_center_x = cx / frame.shape[1]
        
        # Get bounding rect
        rect_x, rect_y, rect_w, rect_h = cv2.boundingRect(hand)
        
        # Get convex hull with more precision
        hull = cv2.convexHull(hand, returnPoints=True)
        
        if len(hull) < 8:  # Need more points for accurate detection
            return 0, hand_center_x, (cx, cy), []
        
        # Find fingertips using improved peak detection algorithm
        fingertips = []
        palm_center = (cx_roi, cy_roi)
        
        # Calculate maximum hand dimension for normalization
        max_dim = max(rect_w, rect_h)
        
        # Analyze hull points with sliding window for better peak detection
        window_size = 5  # Look at neighbors in larger window
        for i in range(len(hull)):
            curr = hull[i][0]
            
            # Get distance from palm center
            dist_curr = np.sqrt((curr[0] - palm_center[0])**2 + (curr[1] - palm_center[1])**2)
            
            # Check if this is a local maximum in the window
            is_peak = True
            for offset in range(-window_size, window_size + 1):
                if offset == 0:
                    continue
                neighbor_idx = (i + offset) % len(hull)
                neighbor = hull[neighbor_idx][0]
                dist_neighbor = np.sqrt((neighbor[0] - palm_center[0])**2 + (neighbor[1] - palm_center[1])**2)
                if dist_neighbor > dist_curr:
                    is_peak = False
                    break
            
            if not is_peak:
                continue
            
            # Validate fingertip candidate
            # 1. Must be in upper 60% of hand (above center)
            if curr[1] > cy_roi + rect_h * 0.1:
                continue
            
            # 2. Must be far enough from palm (at least 40% of max dimension)
            if dist_curr < max_dim * 0.4:
                continue
            
            # 3. Check angle at peak (should be sharp for fingertip)
            prev_idx = (i - 3) % len(hull)
            next_idx = (i + 3) % len(hull)
            prev = hull[prev_idx][0]
            next = hull[next_idx][0]
            
            v1 = np.array([prev[0] - curr[0], prev[1] - curr[1]], dtype=float)
            v2 = np.array([next[0] - curr[0], next[1] - curr[1]], dtype=float)
            
            len_v1 = np.linalg.norm(v1)
            len_v2 = np.linalg.norm(v2)
            
            if len_v1 > 0 and len_v2 > 0:
                cos_angle = np.dot(v1, v2) / (len_v1 * len_v2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                
                # Fingertip should have angle < 90 degrees (more strict)
                if angle < np.pi * 0.5:
                    fingertips.append((curr[0] + x1, curr[1] + y1))
        
        # Remove duplicate fingertips with better clustering
        filtered_fingertips = []
        min_distance = max(rect_w * 0.2, 25)  # Adaptive minimum distance
        
        # Sort by distance from center (helps with consistency)
        fingertips.sort(key=lambda p: np.sqrt((p[0] - cx)**2 + (p[1] - cy)**2), reverse=True)
        
        for tip in fingertips:
            is_unique = True
            for existing in filtered_fingertips:
                dist = np.sqrt((tip[0] - existing[0])**2 + (tip[1] - existing[1])**2)
                if dist < min_distance:
                    is_unique = False
                    break
            if is_unique:
                filtered_fingertips.append(tip)
        
        # Initial finger count
        finger_count = len(filtered_fingertips)
        
        # Clamp to valid range
        finger_count = max(0, min(5, finger_count))
        
        # Validate finger count based on hand properties
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1) if hull_area > 0 else 0
        
        # If no fingertips but hand is detected, likely a fist (0 fingers)
        if finger_count == 0 and solidity > 0.85:
            finger_count = 0
        
        # Filter out unlikely finger counts (1 and 5 are rare in this game)
        if finger_count == 1:
            # 1 finger is very rare - might be noise
            finger_count = 0 if solidity > 0.8 else 2
        elif finger_count == 5:
            # Full hand - might be 4 fingers slightly spread
            finger_count = 4
        
        # Enhanced temporal smoothing with hysteresis
        self.finger_history.append(finger_count)
        
        if len(self.finger_history) >= 4:
            from collections import Counter
            counts = Counter(self.finger_history)
            most_common = counts.most_common(1)[0]
            
            # Require strong consensus (at least 3 out of last 4 frames)
            if most_common[1] >= 3:
                finger_count = most_common[0]
            else:
                # Not enough consensus - stick with last stable count
                finger_count = self.last_stable_count
        
        self.last_stable_count = finger_count
        
        return finger_count, hand_center_x, (cx, cy), filtered_fingertips
    
    def detect_and_count(self, frame) -> Tuple[int, Optional[float], np.ndarray]:
        """
        Detect hand and count fingers using ROBUST pipeline
        Returns: (finger_count, hand_center_x, annotated_frame)
        """
        h, w = frame.shape[:2]
        annotated = frame.copy()
        
        if not ROBUST_COUNTING_AVAILABLE or self.hand_tracker is None:
            cv2.putText(annotated, "ROBUST COUNTING NOT AVAILABLE", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return 0, None, annotated
        
        # Stage 1: Detect hand bounding box with OpenCV
        bbox_result = self.detect_hand_bbox(frame)
        
        if bbox_result[0] is None:
            # No hand detected - update tracker with empty list
            instances = self.hand_tracker.update([], timestamp=time.time())
            cv2.putText(annotated, "No hand detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated, "Show your hand to the camera", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            return 0, None, annotated
        
        bbox, mask = bbox_result
        x1, y1, x2, y2 = bbox
        bbox_tuple = (x1, y1, x2 - x1, y2 - y1)  # convert to x,y,w,h
        
        # Stage 2: Generate synthetic landmarks from contour
        roi_mask = mask[y1:y2, x1:x2]
        landmarks = None
        
        if roi_mask.size > 0:
            contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                hand = max(contours, key=cv2.contourArea)
                landmarks = self.estimate_landmarks_from_contour(hand, bbox, frame.shape)
        
        if landmarks is None:
            instances = self.hand_tracker.update([], timestamp=time.time())
            cv2.putText(annotated, "Hand too small", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            return 0, None, annotated
        
        # Convert normalized landmarks to pixel coordinates for robust tracker
        landmarks_pixels = landmarks.copy()
        landmarks_pixels[:, 0] *= w
        landmarks_pixels[:, 1] *= h
        
        # Create detection dict for robust tracker
        detection = {
            "landmarks": landmarks_pixels,
            "bbox": bbox_tuple,
            "score": 1.0
        }
        
        # Stage 3: Update ROBUST tracker (OneEuro + Median + FSM)
        instances = self.hand_tracker.update([detection], timestamp=time.time())
        
        # Get finger count from first tracked hand
        finger_count = 0
        hand_center_x = 0.5
        extended_fingers = [False] * 5
        smoothed_landmarks = None
        
        if instances:
            inst = instances[0]
            finger_count = inst.finger_count
            extended_fingers = inst.finger_states
            smoothed_landmarks = inst.smoothed_landmarks
            
            # Get hand center from wrist
            if smoothed_landmarks is not None:
                wrist = smoothed_landmarks[0]
                hand_center_x = wrist[0] / w
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        corner_len = 20
        cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), (0, 255, 255), 3)
        cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), (0, 255, 255), 3)
        cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), (0, 255, 255), 3)
        cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), (0, 255, 255), 3)
        cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), (0, 255, 255), 3)
        cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), (0, 255, 255), 3)
        cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), (0, 255, 255), 3)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), (0, 255, 255), 3)
        
        # Draw smoothed landmarks
        if smoothed_landmarks is not None:
            for i, (lm_x, lm_y) in enumerate(smoothed_landmarks):
                px = int(lm_x)
                py = int(lm_y)
                
                if i == 0:  # Wrist
                    cv2.circle(annotated, (px, py), 10, (255, 0, 0), -1)
                    cv2.circle(annotated, (px, py), 13, (255, 255, 255), 2)
                elif i in [4, 8, 12, 16, 20]:  # Fingertips
                    finger_idx = [4, 8, 12, 16, 20].index(i)
                    color = (0, 255, 0) if extended_fingers[finger_idx] else (128, 128, 128)
                    cv2.circle(annotated, (px, py), 8, color, -1)
                    cv2.circle(annotated, (px, py), 11, (255, 255, 255), 2)
                else:  # Other joints
                    cv2.circle(annotated, (px, py), 4, (0, 200, 200), -1)
            
            # Draw skeleton connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),  # Index
                (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
                (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                (5, 9), (9, 13), (13, 17)  # Palm
            ]
            
            for start, end in connections:
                if start < len(smoothed_landmarks) and end < len(smoothed_landmarks):
                    pt1 = (int(smoothed_landmarks[start][0]), int(smoothed_landmarks[start][1]))
                    pt2 = (int(smoothed_landmarks[end][0]), int(smoothed_landmarks[end][1]))
                    cv2.line(annotated, pt1, pt2, (0, 255, 0), 2)
        
        # Enhanced finger count display
        count_bg_h = 80
        cv2.rectangle(annotated, (0, h - count_bg_h), (w, h), (0, 0, 0), -1)
        cv2.rectangle(annotated, (0, h - count_bg_h), (w, h), (0, 255, 0), 2)
        
        cv2.putText(annotated, f"Fingers: {finger_count}", (10, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
        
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
        
        cv2.putText(annotated, lane_text, (w - 350, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, lane_color, 3)
        
        # Header with pipeline info
        cv2.putText(annotated, "ROBUST: OneEuro+Median+FSM", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated, "2=Left | 3=Middle | 4=Right", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return finger_count, hand_center_x, annotated

