"""
gesture_recognition.py

OpenCV-based finger-count tracker using improved HandDetector.

Emits events to out_queue:
  {"fingers": int,
   "gesture": "FINGERS_N" or None,
   "index_x": float or None,   # normalized 0..1 (centroid)
   "timestamp": float,
   "model_confidence": None}

Uses opencv_hand_detector.py for better accuracy.
"""
import threading
import time
import os
from queue import Queue

try:
    import cv2
except Exception as e:
    raise RuntimeError("OpenCV required. Install with: pip install opencv-python") from e

try:
    import numpy as np
except Exception:
    raise RuntimeError("numpy required. Install with: pip install numpy")

# Import hand detectors - try MediaPipe first, then ONNX, then OpenCV
try:
    from mediapipe_hand_detector import MediaPipeHandDetector
    HAS_MEDIAPIPE = True
except Exception as e:
    HAS_MEDIAPIPE = False
    print(f"[GestureTracker] MediaPipe detector not available: {e}")

try:
    from onnx_hand_detector import ONNXHandDetector
    HAS_ONNX = True
except Exception as e:
    HAS_ONNX = False
    print(f"[GestureTracker] ONNX detector not available: {e}")

try:
    from opencv_hand_detector import HandDetector
    HAS_HAND_DETECTOR = True
except Exception:
    HAS_HAND_DETECTOR = False
    print("[GestureTracker] Warning: opencv_hand_detector.py not found")

# Config (tweak for your camera & lighting)
CAM_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
FRAME_W = int(os.environ.get("CAMERA_FRAME_W", "640"))
FRAME_H = int(os.environ.get("CAMERA_FRAME_H", "480"))

class GestureTracker(threading.Thread):
    def __init__(self, out_queue: Queue, device=CAM_INDEX, debounce_ms=200, save_data=False, out_csv="gesture_data.csv"):
        super().__init__(daemon=True)
        self.out_queue = out_queue
        self.device = int(device)
        self.debounce_ms = int(debounce_ms)
        self.save_data = save_data
        self.out_csv = out_csv

        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._last_frame = None

        # debouncing state
        self._observed_candidate = None
        self._candidate_start_ms = 0
        self._confirmed = None
        
        # Initialize hand detector - try ONNX two-stage first, then OpenCV
        self.hand_detector = None
        self.detector_type = None
        
        # Try MediaPipe first (best quality)
        if HAS_MEDIAPIPE:
            try:
                self.hand_detector = MediaPipeHandDetector()
                self.detector_type = "MediaPipe"
                print("[GestureTracker] Using MediaPipe hand detector")
            except Exception as e:
                print(f"[GestureTracker] Failed to init MediaPipe: {e}")
                self.hand_detector = None
        
        # Fallback to OpenCV
        if self.hand_detector is None and HAS_HAND_DETECTOR:
            try:
                self.hand_detector = HandDetector()
                self.detector_type = "OpenCV"
                print("[GestureTracker] Using OpenCV HandDetector")
            except Exception as e:
                print(f"[GestureTracker] Failed to init HandDetector: {e}")
        
        if self.hand_detector is None:
            print("[GestureTracker] No hand detector available - using fallback")

    def stop(self):
        self._stop_event.set()

    def get_last_frame(self):
        with self._frame_lock:
            if self._last_frame is None:
                return None
            try:
                return self._last_frame.copy()
            except Exception:
                return None

    def _store_frame(self, frame):
        with self._frame_lock:
            try:
                self._last_frame = frame.copy()
            except Exception:
                self._last_frame = None

    def run(self):
        cap = None
        # try several indices
        for idx in [self.device] + list(range(0,4)):
            try:
                cap = cv2.VideoCapture(int(idx))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                if cap is None or not cap.isOpened():
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    continue
                # test read
                ret, _ = cap.read()
                if not ret:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    continue
                break
            except Exception:
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                continue

        if cap is None:
            print("[GestureTracker-OpenCV] ERROR: could not open camera. Falling back to keyboard mode.")
            # Keep thread alive but do nothing: app will still accept keyboard numbers
            while not self._stop_event.is_set():
                time.sleep(0.5)
            return

        print("[GestureTracker-OpenCV] Camera opened. Starting detection.")

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                frame = cv2.flip(frame, 1)
                self._store_frame(frame)

                detected = 0
                index_x = None
                annotated = frame.copy()

                # Use available hand detector
                if self.hand_detector is not None:
                    try:
                        detected, index_x, annotated = self.hand_detector.detect_and_count(frame)
                    except Exception as e:
                        import traceback
                        print(f"[GestureTracker] Detector error: {e}")
                        traceback.print_exc()
                        detected = 0
                        index_x = None
                        annotated = frame.copy()

                # debounce candidate
                now_ms = int(time.time() * 1000)
                if detected != self._observed_candidate:
                    self._observed_candidate = detected
                    self._candidate_start_ms = now_ms
                else:
                    if (now_ms - self._candidate_start_ms) > self.debounce_ms:
                        if self._confirmed != self._observed_candidate:
                            self._confirmed = self._observed_candidate
                            ev = {"fingers": int(self._confirmed),
                                  "gesture": (f"FINGERS_{self._confirmed}" if self._confirmed>0 else None),
                                  "index_x": (float(index_x) if index_x is not None else None),
                                  "timestamp": time.time(),
                                  "model_confidence": None}
                            try:
                                self.out_queue.put(ev, block=False)
                                print(f"[GestureTracker] Confirmed: {self._confirmed} fingers")
                            except Exception:
                                pass

                # emit visual debug and throttle GUI updates
                try:
                    disp = annotated.copy()
                    txt = f"cand:{self._observed_candidate} conf:{self._confirmed}"
                    cv2.putText(disp, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255), 2)
                    cv2.imshow("GestureTracker (press ESC)", disp)
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27:
                        break
                except Exception:
                    # headless or imshow fail -> ignore
                    pass

                # small sleep to avoid burning CPU (reduced for lower latency)
                time.sleep(0.005)
        finally:
            try:
                cap.release()
            except Exception:
                pass
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass