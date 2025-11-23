"""
OpenCV-based hand and finger detection using improved skin detection and peak analysis.
Works without MediaPipe - pure OpenCV solution for Python 3.13+
"""
import cv2
import numpy as np

class HandDetector:
    def __init__(self, show_mask=True):
        self.kernel = np.ones((5, 5), np.uint8)
        self.prev_count = 0
        self.stable_count = 0
        self.show_mask = show_mask
        
    def detect_skin(self, frame):
        """Detect skin using YCrCb color space with adaptive thresholding"""
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Wider range for better detection
        lower = np.array([0, 130, 70], dtype=np.uint8)
        upper = np.array([255, 180, 130], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        
        # Aggressive noise reduction
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=3)
        
        # Dilate to connect regions
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        
        return mask
    
    def count_fingers(self, frame):
        """
        Count fingers using contour analysis and convexity defects.
        Returns: (finger_count, hand_center_x, annotated_frame)
        """
        h, w = frame.shape[:2]
        
        # Focus on top portion of frame where hand should be
        roi = frame.copy()
        
        # Detect skin
        mask = self.detect_skin(roi)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0, None, frame
        
        # Get largest contour (assumed to be the hand)
        hand_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand_contour)
        
        # Filter out small contours
        if area < 5000:
            return 0, None, frame
        
        # Get convex hull
        hull = cv2.convexHull(hand_contour, returnPoints=False)
        
        # Get defects
        if len(hull) > 3 and len(hand_contour) > 3:
            defects = cv2.convexityDefects(hand_contour, hull)
            
            if defects is not None:
                finger_count = 0
                
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(hand_contour[s][0])
                    end = tuple(hand_contour[e][0])
                    far = tuple(hand_contour[f][0])
                    
                    # Calculate angle between fingers
                    a = np.linalg.norm(np.array(start) - np.array(far))
                    b = np.linalg.norm(np.array(end) - np.array(far))
                    c = np.linalg.norm(np.array(start) - np.array(end))
                    
                    angle = np.arccos((a**2 + b**2 - c**2) / (2 * a * b))
                    
                    # Count defects with angle < 90 degrees and depth > 20
                    if angle <= np.pi / 2 and d > 20000:
                        finger_count += 1
                        cv2.circle(roi, far, 8, (0, 255, 0), -1)
                
                # Number of fingers = defects + 1
                finger_count = min(finger_count + 1, 5)
                
                # Get hand center
                M = cv2.moments(hand_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    hand_center_x = cx / w  # Normalize to 0-1
                    
                    # Draw on frame
                    cv2.drawContours(roi, [hand_contour], -1, (0, 255, 0), 2)
                    cv2.circle(roi, (cx, cy), 10, (255, 0, 0), -1)
                    
                    return finger_count, hand_center_x, roi
        
        return 0, None, frame
    
    def simple_finger_count(self, frame):
        """
        Simple and reliable finger counting using fingertip detection.
        """
        h, w = frame.shape[:2]
        annotated = frame.copy()
        
        # Detect skin
        mask = self.detect_skin(frame)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            cv2.putText(annotated, "No hand detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return 0, None, annotated
        
        # Get largest contour (hand)
        hand_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand_contour)
        
        if area < 8000:  # Increase threshold to filter noise
            cv2.putText(annotated, "Hand too small", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            return 0, None, annotated
        
        # Get bounding rect and moments
        x, y, bw, bh = cv2.boundingRect(hand_contour)
        
        # Check aspect ratio - hand should be roughly vertical
        aspect_ratio = float(bh) / bw if bw > 0 else 0
        if aspect_ratio < 0.8 or aspect_ratio > 2.5:  # Filter non-hand shapes
            cv2.putText(annotated, "Invalid hand shape", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            return 0, None, annotated
        M = cv2.moments(hand_contour)
        if M["m00"] == 0:
            return 0, None, annotated
            
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        hand_center_x = cx / w
        
        # Draw contour and center
        cv2.drawContours(annotated, [hand_contour], -1, (0, 255, 0), 2)
        cv2.circle(annotated, (cx, cy), 10, (255, 0, 255), -1)
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
        
        # Get convex hull
        hull = cv2.convexHull(hand_contour, returnPoints=True)
        
        # Find fingertips - points above center that are peaks
        fingertips = []
        for i in range(len(hull)):
            point = hull[i][0]
            px, py = int(point[0]), int(point[1])
            
            # Must be in upper portion and far enough from center
            dist_from_center = np.sqrt((px - cx)**2 + (py - cy)**2)
            
            # Stricter conditions: must be above center and significant distance
            if py < cy and dist_from_center > bh * 0.35:
                # Check if it's a peak (local maximum in y - upward)
                prev_idx = (i - 5) % len(hull)
                next_idx = (i + 5) % len(hull)
                
                prev_point = hull[prev_idx][0]
                next_point = hull[next_idx][0]
                
                # Peak must be significantly higher than neighbors
                if py < prev_point[1] - 8 and py < next_point[1] - 8:
                    fingertips.append((px, py, dist_from_center))
        
        # Remove duplicates that are too close
        filtered_tips = []
        min_dist = bw * 0.15  # Increased from 0.10
        
        for tip in fingertips:
            tx, ty, td = tip
            is_unique = True
            
            for existing in filtered_tips:
                ex, ey, ed = existing
                dist = np.sqrt((tx - ex)**2 + (ty - ey)**2)
                
                if dist < min_dist:
                    # Keep the one higher up (lower y) and farther from center
                    if ty < ey or (ty == ey and td > ed):
                        filtered_tips.remove(existing)
                    else:
                        is_unique = False
                    break
            
            if is_unique:
                filtered_tips.append(tip)
        
        # Sort by x position (left to right) and limit to 5
        filtered_tips.sort(key=lambda t: t[0])
        filtered_tips = filtered_tips[:5]
        
        finger_count = len(filtered_tips)
        
        # Reject unrealistic counts
        if finger_count == 1 or finger_count > 5:
            finger_count = 0
            filtered_tips = []
        
        # Draw detected fingertips
        for tx, ty, _ in filtered_tips:
            cv2.circle(annotated, (tx, ty), 12, (0, 255, 255), -1)
            cv2.circle(annotated, (tx, ty), 15, (255, 255, 255), 2)
        
        # Simple smoothing - only change if count is different for 2 frames
        if finger_count != self.prev_count:
            self.stable_count = 0
            self.prev_count = finger_count
        else:
            self.stable_count += 1
        
        # Draw count
        cv2.putText(annotated, f"Fingers: {finger_count}", (10, h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        
        # Show black background with white hand if enabled
        if self.show_mask:
            # Create 3-channel mask visualization
            mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            
            # Draw fingertips on mask
            for tx, ty, _ in filtered_tips:
                cv2.circle(mask_vis, (tx, ty), 12, (0, 255, 255), -1)
                cv2.circle(mask_vis, (tx, ty), 15, (255, 255, 0), 2)
            
            # Draw center
            cv2.circle(mask_vis, (cx, cy), 10, (255, 0, 255), -1)
            
            # Draw count on mask
            cv2.putText(mask_vis, f"Fingers: {finger_count}", (10, h - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            
            return finger_count, hand_center_x, mask_vis
        
        return finger_count, hand_center_x, annotated
    
    def detect_and_count(self, frame):
        """
        Unified interface matching ONNXHandDetector.
        Returns: (finger_count, hand_center_x, annotated_frame)
        """
        return self.simple_finger_count(frame)
