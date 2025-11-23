"""
input_manager.py

InputManager updated to use finger counts (event['fingers']) as lane selection,
and to provide a backward-compatible get_controls() API used by main.py.

Rules:
 - event['fingers'] == 2 -> request lane 0 (left)
 - event['fingers'] == 3 -> request lane 1 (middle)
 - event['fingers'] == 4 -> request lane 2 (right)
 - other finger counts ignored
 - Backward compatibility:
     - if event['gesture'] == 'FIST' -> sets brake True while held
     - if event contains 'brake' boolean key it is respected
 - get_controls() returns {"brake": bool, "steering": float}
"""
import time

class InputManager:
    def __init__(self, lane_positions, lane_change_duration=0.35, lane_change_cooldown=0.6,
                 steering_deadzone=0.08, steering_smooth=0.15):
        self.lane_positions = list(lane_positions)
        self.lanes = len(self.lane_positions)
        # default start in middle lane
        self.current_lane = self.lanes // 2
        self.start_lane = self.current_lane
        self.target_lane = self.current_lane

        self.lane_change_duration = float(lane_change_duration)
        self.lane_change_cooldown = float(lane_change_cooldown)

        self._changing = False
        self._lane_change_start = 0.0
        self._last_lane_change = 0.0

        # brake override (legacy FIST support)
        self.brake = False

        # steering (optional fine control)
        self.steering = 0.0
        self.steering_deadzone = float(steering_deadzone)
        self.steering_smooth = float(steering_smooth)

        # internal interpolated lane x
        self._current_lane_x = float(self.lane_positions[self.current_lane])

    def handle_event(self, event):
        """
        Accepts event dicts:
         - { "fingers": int, "gesture": str, "index_x": float, "timestamp": float, "brake": bool }
        Priority: explicit 'fingers' int > parseable 'gesture' label "FINGERS_N"
        Backward-compatible: if gesture == 'FIST' or event.get('brake') True -> brake=True
        """
        if event is None:
            return
        
        print(f"[InputManager] Received event: fingers={event.get('fingers')}, gesture={event.get('gesture')}")
        
        now = time.time()

        # --- parse brake (backward compatibility) ---
        # support explicit boolean 'brake' flag
        if 'brake' in event and event['brake'] is not None:
            try:
                self.brake = bool(event['brake'])
            except Exception:
                self.brake = False
        else:
            # legacy gesture label
            g = event.get('gesture', None)
            if g == 'FIST':
                self.brake = True
            elif g is not None and g.startswith("FINGERS_"):
                # fingers gesture label should not set brake; do nothing
                pass
            else:
                # if no brake signal present, don't change current brake state here.
                # We'll release brake on explicit non-FIST events (safe default).
                if g is not None and g != 'FIST':
                    self.brake = False

        # --- parse steering from index_x if provided ---
        index_x = event.get('index_x', None)
        if index_x is not None:
            try:
                s = (float(index_x) - 0.5) * 2.0
            except Exception:
                s = 0.0
            if abs(s) < self.steering_deadzone:
                s = 0.0
            # smoothing
            self.steering += (s - self.steering) * self.steering_smooth

        # --- parse finger count for lane selection (canonical) ---
        fingers = None
        if 'fingers' in event and event['fingers'] is not None:
            try:
                fingers = int(event['fingers'])
            except Exception:
                fingers = None
        # backwards parse "FINGERS_N" label
        if fingers is None:
            g = event.get('gesture', None)
            if isinstance(g, str) and g.startswith("FINGERS_"):
                try:
                    fingers = int(g.split("_")[1])
                except Exception:
                    fingers = None

        if fingers is None:
            return

        # only accept 2..4 (map to lanes 0..2)
        if fingers < 2 or fingers > 4:
            print(f"[InputManager] Ignoring finger count: {fingers} (not 2-4)")
            return

        requested_lane = int(fingers - 2)  # 2->0, 3->1, 4->2
        print(f"[InputManager] {fingers} fingers -> requesting lane {requested_lane}")

        # if already changing or cooldown, ignore
        if self._changing:
            return
        if (now - self._last_lane_change) < self.lane_change_cooldown:
            return

        # if same lane -> nothing
        if requested_lane == self.current_lane:
            return

        # start lane change
        self._start_lane_change(requested_lane)

    def _start_lane_change(self, new_lane):
        self.start_lane = self.current_lane
        self.target_lane = int(new_lane)
        self._lane_change_start = time.time()
        self._changing = True

    def update(self):
        """Advance interpolation; call every frame."""
        if self._changing:
            now = time.time()
            t = (now - self._lane_change_start) / self.lane_change_duration
            if t >= 1.0:
                # finish
                self.current_lane = self.target_lane
                self._changing = False
                self._last_lane_change = now
                self._current_lane_x = float(self.lane_positions[self.current_lane])
            else:
                start_x = float(self.lane_positions[self.start_lane])
                target_x = float(self.lane_positions[self.target_lane])
                self._current_lane_x = start_x + (target_x - start_x) * t
        else:
            self._current_lane_x = float(self.lane_positions[self.current_lane])

    def get_current_lane_x(self):
        return self._current_lane_x

    def is_changing(self):
        return bool(self._changing)

    def get_current_lane_index(self):
        return int(self.current_lane)

    def force_lane(self, lane_index):
        if lane_index < 0: lane_index = 0
        if lane_index >= self.lanes: lane_index = self.lanes - 1
        self.current_lane = int(lane_index)
        self._changing = False
        self._current_lane_x = float(self.lane_positions[self.current_lane])
        self._last_lane_change = time.time()

    def get_controls(self):
        """
        Backward-compatible control snapshot used by main.py:
         - 'brake': bool
         - 'steering': float (-1..1)
        """
        return {"brake": bool(self.brake), "steering": float(self.steering)}