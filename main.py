"""
main.py (world-scrolling / camera embedded)

- Keeps the player's car vertically fixed on screen.
- Scrolls the road (lane markers) and NPCs by scroll_offset using the car's speed to create forward motion illusion.
- Lane-change gestures/keyboard still work; braking reduces scroll speed.
- Camera feed and HUD preserved.
"""
import pygame
import math
import time
import csv
import statistics
from queue import Queue, Empty
from gesture_recognition import GestureTracker
from input_manager import InputManager
from lanes import LaneManager
import sys

# optional: cv2 used to resize frames; if not available we will only show placeholder text
try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

# Window layout
TOTAL_WIDTH, TOTAL_HEIGHT = 1200, 700
GAME_AREA_WIDTH = 820   # left region for game
CAM_W, CAM_H = 320, 240
CAM_MARGIN = 30
CAM_X = GAME_AREA_WIDTH + CAM_MARGIN
CAM_Y = (TOTAL_HEIGHT - CAM_H) // 2

# Road rectangle inside game area
ROAD_LEFT = 100
ROAD_TOP = 50
ROAD_WIDTH = GAME_AREA_WIDTH - 200
ROAD_HEIGHT = TOTAL_HEIGHT - 100
ROAD_RIGHT = ROAD_LEFT + ROAD_WIDTH
ROAD_BOTTOM = ROAD_TOP + ROAD_HEIGHT

# Enforce 3 lanes
LANES = 3
_lane_width = ROAD_WIDTH / float(LANES)
lane_positions = [int(ROAD_LEFT + _lane_width * (i + 0.5)) for i in range(LANES)]

# Colors and physics
BG_COLOR = (30, 30, 40)
ROAD_COLOR = (50, 50, 50)
LANE_MARKER_COLOR = (240, 240, 240)
EDGE_COLOR = (200, 180, 10)
CAR_COLOR = (200, 50, 50)
FPS = 60

# Cruise / braking params
CRUISE_SPEED = 3.2     # pixels per frame-ish baseline forward speed
BRAKE_DECEL = 0.18     # how fast we decelerate when braking
MIN_SPEED = 0.0
MAX_SPEED = 8.0

def clamp(v, a, b):
    return max(a, min(b, v))

def check_collision(car, npcs):
    """Check if player car collides with any NPC"""
    car_rect = car.get_rect()
    for npc in npcs:
        npc_rect = npc.get_rect()
        if car_rect.colliderect(npc_rect):
            return True
    return False

def show_game_over(screen, elapsed_time, vehicles_dodged):
    """Display game over overlay with stats"""
    overlay = pygame.Surface((TOTAL_WIDTH, TOTAL_HEIGHT))
    overlay.set_alpha(200)
    overlay.fill((0, 0, 0))
    screen.blit(overlay, (0, 0))
    
    font_large = pygame.font.SysFont("Arial", 72, bold=True)
    font_small = pygame.font.SysFont("Arial", 32)
    font_stats = pygame.font.SysFont("Arial", 36, bold=True)
    font_hint = pygame.font.SysFont("Arial", 24)
    
    game_over_text = font_large.render("GAME OVER", True, (255, 50, 50))
    collision_text = font_small.render("Collision Detected!", True, (255, 200, 200))
    
    # Calculate time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    # Stats
    time_text = font_stats.render(f"Time: {minutes:02d}:{seconds:02d}", True, (100, 255, 100))
    dodged_text = font_stats.render(f"Vehicles Dodged: {vehicles_dodged}", True, (255, 200, 100))
    
    hint_text = font_hint.render("Press ESC to exit or SPACE to restart", True, (200, 200, 200))
    
    # Position texts
    y_start = TOTAL_HEIGHT // 2 - 120
    screen.blit(game_over_text, game_over_text.get_rect(center=(TOTAL_WIDTH // 2, y_start)))
    screen.blit(collision_text, collision_text.get_rect(center=(TOTAL_WIDTH // 2, y_start + 90)))
    screen.blit(time_text, time_text.get_rect(center=(TOTAL_WIDTH // 2, y_start + 150)))
    screen.blit(dodged_text, dodged_text.get_rect(center=(TOTAL_WIDTH // 2, y_start + 200)))
    screen.blit(hint_text, hint_text.get_rect(center=(TOTAL_WIDTH // 2, y_start + 270)))
    
    pygame.display.flip()

def show_start_screen(screen):
    """Display start screen"""
    screen.fill(BG_COLOR)
    
    font_title = pygame.font.SysFont("Arial", 64, bold=True)
    font_subtitle = pygame.font.SysFont("Arial", 28)
    font_instructions = pygame.font.SysFont("Arial", 22)
    
    title_text = font_title.render("Gesture Driving Game", True, (100, 200, 255))
    subtitle_text = font_subtitle.render("Control with Hand Gestures", True, (200, 200, 200))
    
    inst1 = font_instructions.render("2 Fingers = Left Lane", True, (150, 255, 150))
    inst2 = font_instructions.render("3 Fingers = Middle Lane", True, (150, 255, 150))
    inst3 = font_instructions.render("4 Fingers = Right Lane", True, (150, 255, 150))
    
    start_text = font_subtitle.render("Press SPACE to Start", True, (255, 255, 100))
    
    title_rect = title_text.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 - 120))
    subtitle_rect = subtitle_text.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 - 60))
    
    inst1_rect = inst1.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 + 20))
    inst2_rect = inst2.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 + 55))
    inst3_rect = inst3.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 + 90))
    
    start_rect = start_text.get_rect(center=(TOTAL_WIDTH // 2, TOTAL_HEIGHT // 2 + 150))
    
    screen.blit(title_text, title_rect)
    screen.blit(subtitle_text, subtitle_rect)
    screen.blit(inst1, inst1_rect)
    screen.blit(inst2, inst2_rect)
    screen.blit(inst3, inst3_rect)
    screen.blit(start_text, start_rect)
    
    pygame.display.flip()

class Car:
    def __init__(self, x, fixed_y):
        # x is lateral position (pixels). fixed_y is the on-screen vertical position (pixels).
        self.x = x
        self.fixed_y = fixed_y
        self.width = 50
        self.length = 80
        self.speed = CRUISE_SPEED
        # lateral is controlled by InputManager
        self.brake = False

    def update_speed(self):
        """Update only speed (not y). Brake reduces speed toward zero, otherwise move toward cruise."""
        if self.brake:
            # decelerate smoothly to 0
            self.speed -= BRAKE_DECEL
        else:
            # try to approach cruise speed smoothly
            if self.speed < CRUISE_SPEED:
                self.speed += 0.06
            elif self.speed > CRUISE_SPEED:
                self.speed -= 0.02

        self.speed = clamp(self.speed, MIN_SPEED, MAX_SPEED)

    def draw(self, surface):
        rect = pygame.Surface((self.width, self.length), pygame.SRCALPHA)
        rect.fill(CAR_COLOR)
        r = rect.get_rect(center=(int(self.x), int(self.fixed_y)))
        surface.blit(rect, r.topleft)
    
    def get_rect(self):
        """Return collision rectangle for the car"""
        return pygame.Rect(int(self.x - self.width/2), int(self.fixed_y - self.length/2),
                          self.width, self.length)

def cv2frame_to_surface(frame_bgr, size=(CAM_W, CAM_H)):
    if frame_bgr is None:
        return None
    try:
        if HAS_CV2:
            frame_bgr = cv2.resize(frame_bgr, size)
        frame_rgb = frame_bgr[:, :, ::-1]
        surf = pygame.image.frombuffer(frame_rgb.tobytes(), (frame_rgb.shape[1], frame_rgb.shape[0]), "RGB")
        return surf.convert()
    except Exception:
        return None

def write_latency_header(path):
    with open(path, "w", newline='') as f:
        w = csv.writer(f)
        w.writerow(["event_timestamp", "receive_time", "latency_ms", "gesture", "model_confidence"])

def append_latency_row(path, row):
    with open(path, "a", newline='') as f:
        w = csv.writer(f)
        w.writerow(row)

def draw_road(surface, scroll_offset):
    """
    Draw the road background and lane markers shifted by scroll_offset (pixels).
    Positive scroll_offset means road moves downward (player moves forward).
    """
    # background road
    pygame.draw.rect(surface, ROAD_COLOR, (ROAD_LEFT, ROAD_TOP, ROAD_WIDTH, ROAD_HEIGHT))
    # edges
    pygame.draw.line(surface, EDGE_COLOR, (ROAD_LEFT, ROAD_TOP), (ROAD_LEFT, ROAD_BOTTOM), 6)
    pygame.draw.line(surface, EDGE_COLOR, (ROAD_RIGHT, ROAD_TOP), (ROAD_RIGHT, ROAD_BOTTOM), 6)

    # dashed lane markers: draw them with vertical offset so they appear to move
    dash_length = 18
    gap = 18
    pattern_len = dash_length + gap
    # start y such that the pattern scrolls: we offset top by scroll_offset modulo pattern_len
    base_offset = int(scroll_offset % pattern_len)
    for i in range(1, LANES):
        x = ROAD_LEFT + int(_lane_width * i)
        yy = ROAD_TOP - base_offset
        while yy < ROAD_BOTTOM:
            seg_h = min(dash_length, ROAD_BOTTOM - yy)
            if seg_h > 0:
                pygame.draw.rect(surface, LANE_MARKER_COLOR, (x - 2, yy, 4, seg_h))
            yy += pattern_len

def print_latency_summary(latencies_ms):
    if not latencies_ms:
        print("[Latency] no samples yet")
        return
    mean = statistics.mean(latencies_ms)
    med = statistics.median(latencies_ms)
    p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1] if len(latencies_ms) >= 20 else max(latencies_ms)
    mn = min(latencies_ms)
    mx = max(latencies_ms)
    stdev = statistics.stdev(latencies_ms) if len(latencies_ms) >= 2 else 0.0
    print(f"[Latency] samples={len(latencies_ms)} mean={mean:.2f} ms med={med:.2f} ms 95p={p95:.2f} ms min={mn:.2f} ms max={mx:.2f} ms stdev={stdev:.2f} ms")

def main():
    pygame.init()
    screen = pygame.display.set_mode((TOTAL_WIDTH, TOTAL_HEIGHT))
    pygame.display.set_caption("Gesture-Controlled Driving (World Scrolling)")
    clock = pygame.time.Clock()

    q = Queue(maxsize=50)
    tracker = GestureTracker(out_queue=q, device=0, debounce_ms=80, save_data=False)
    tracker.start()

    manager = InputManager(lane_positions, lane_change_duration=0.25, lane_change_cooldown=0.4)
    manager.force_lane(LANES // 2)

    # Initialize NPC manager
    npc_manager = LaneManager(lane_positions, road_top=ROAD_TOP, road_bottom=ROAD_BOTTOM,
                             spawn_interval_ms=1200, min_spawn_gap_px=180,
                             npc_speed_range=(0.5, 2.0), max_npcs=8)

    # fixed car vertical position on screen (so it does not leave view)
    fixed_car_y = ROAD_BOTTOM - 140
    car = Car(manager.get_current_lane_x(), fixed_car_y)

    # scroll offset (how far the world has scrolled in pixels). We use this to animate lane dashes and NPCs.
    scroll_offset = 0.0

    last_event_time = time.time()
    latencies_ms = []
    total_events = 0
    write_latency_header("latency_log.csv")
    last_received_event = None

    # keyboard fallback state
    kb_point = False
    kb_fist = False
    kb_index_x = None

    # Game state: 'start', 'playing', 'game_over'
    game_state = 'start'
    
    # Game statistics
    game_start_time = 0
    vehicles_dodged = 0
    npcs_passed = set()  # Track which NPCs have been passed
    final_time = 0  # Store final time when game ends
    final_dodged = 0  # Store final dodge count when game ends

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                
                # Handle SPACE key for start/restart
                if ev.key == pygame.K_SPACE:
                    if game_state == 'start' or game_state == 'game_over':
                        # Reset game
                        game_state = 'playing'
                        car.speed = CRUISE_SPEED
                        car.x = manager.get_current_lane_x()
                        scroll_offset = 0.0
                        npc_manager.clear()
                        manager.force_lane(LANES // 2)
                        game_start_time = time.time()
                        vehicles_dodged = 0
                        npcs_passed.clear()
                        final_time = 0
                        final_dodged = 0
                        game_start_time = time.time()
                        vehicles_dodged = 0
                        npcs_passed.clear()
                
                # keyboard fallbacks (only when playing)
                if game_state == 'playing':
                    if ev.key in (pygame.K_w, pygame.K_UP, ord('1')):  # POINT
                        kb_point = True
                    if ev.key in (pygame.K_s, pygame.K_DOWN, ord('2')):  # FIST (brake)
                        kb_fist = True
                    if ev.key in (pygame.K_a, pygame.K_LEFT):
                        kb_index_x = 0.1
                    if ev.key in (pygame.K_d, pygame.K_RIGHT):
                        kb_index_x = 0.9
                try:
                    if hasattr(tracker, "handle_key"):
                        tracker.handle_key(ev.key)
                except Exception:
                    pass
            if ev.type == pygame.KEYUP:
                if ev.key in (pygame.K_w, pygame.K_UP, ord('1')):
                    kb_point = False
                if ev.key in (pygame.K_s, pygame.K_DOWN, ord('2')):
                    kb_fist = False
                if ev.key in (pygame.K_a, pygame.K_LEFT, pygame.K_d, pygame.K_RIGHT):
                    kb_index_x = None

        # Show start screen
        if game_state == 'start':
            show_start_screen(screen)
            continue

        # read latest real tracker events if present (drain queue)
        event = None
        queue_size = q.qsize()
        if queue_size > 0:
            print(f"[Main] Queue has {queue_size} events")
        try:
            while True:
                event = q.get_nowait()
                print(f"[Main] Processing event: fingers={event.get('fingers')}")
                # Process EACH event as we drain them
                if event and game_state == 'playing':
                    manager.handle_event(event)
                    evt_ts = event.get("timestamp", None)
                    recv_ts = time.time()
                    gesture = event.get("gesture")
                    model_conf = event.get("model_confidence", None)
                    if evt_ts is not None:
                        latency_ms = (recv_ts - float(evt_ts)) * 1000.0
                        latencies_ms.append(latency_ms)
                        append_latency_row("latency_log.csv", [evt_ts, recv_ts, f"{latency_ms:.3f}", gesture, model_conf])
                        total_events += 1
                    last_received_event = {"gesture": gesture, "model_confidence": model_conf, "latency_ms": latency_ms if evt_ts else None}
        except Empty:
            pass
        
        # Keep last event time updated
        if event:
            last_event_time = time.time()
        else:
            # synthesize from keyboard fallback if any keys are active
            synthesized = None
            if kb_point or kb_fist or kb_index_x is not None:
                g = None
                if kb_point:
                    g = "POINT"
                elif kb_fist:
                    g = "FIST"
                synthesized = {"gesture": g, "index_x": kb_index_x, "timestamp": time.time(), "model_confidence": 0.9}
                manager.handle_event(synthesized)
                last_received_event = {"gesture": synthesized["gesture"], "model_confidence": synthesized["model_confidence"], "latency_ms": 0.0}

        # advance manager interpolation
        manager.update()

        # Only update game if playing
        if game_state == 'playing':
            # update car speed only (not vertical)
            controls = manager.get_controls()
            car.brake = controls.get("brake", False)
            car.update_speed()

            # update world scroll by car.speed (the positive speed moves road downward)
            scroll_offset += car.speed
            # keep scroll_offset in a reasonable numeric range
            if scroll_offset > 10_000_000:
                scroll_offset = scroll_offset % 1000

            # update NPCs
            npc_manager.update(car.speed)
            
            # Count vehicles dodged (NPCs that passed below car)
            for npc in npc_manager.get_npcs():
                npc_id = id(npc)
                # NPC is considered dodged if it's below the car and hasn't been counted yet
                if npc.y > car.fixed_y + car.length/2 + npc.height/2:
                    if npc_id not in npcs_passed:
                        npcs_passed.add(npc_id)
                        vehicles_dodged += 1

            # update car lateral x to lane interpolation
            car.x = manager.get_current_lane_x()

            # Check for collisions
            if check_collision(car, npc_manager.get_npcs()):
                # Save final stats before game ends
                final_time = time.time() - game_start_time
                final_dodged = vehicles_dodged
                game_state = 'game_over'

        # rendering
        screen.fill(BG_COLOR)

        # draw road with scroll offset so lane dashes move
        draw_road(screen, scroll_offset)

        # draw lane labels / debug dots (they should also appear to move visually as they are drawn at fixed screen y)
        small = pygame.font.SysFont("Arial", 14)
        for i, lx in enumerate(lane_positions):
            pygame.draw.circle(screen, (180,180,180), (lx, ROAD_TOP + 30), 4)
            lab = small.render(f"L{i+1}", True, (160,160,160))
            screen.blit(lab, (lx - 10, ROAD_TOP + 36))

        # draw NPCs
        npc_manager.draw(screen)

        # draw player car fixed vertically
        car.draw(screen)

        # camera feed
        cam_surf = None
        try:
            if hasattr(tracker, "get_last_frame"):
                frame = tracker.get_last_frame()
                if frame is not None:
                    cam_surf = cv2frame_to_surface(frame, size=(CAM_W, CAM_H))
        except Exception:
            cam_surf = None

        pygame.draw.rect(screen, (25,25,25), (CAM_X-10, CAM_Y-10, CAM_W+20, CAM_H+20))
        if cam_surf:
            screen.blit(cam_surf, (CAM_X, CAM_Y))
        else:
            smallf = pygame.font.SysFont("Arial", 18)
            txt = smallf.render("Waiting for camera...", True, (150,150,150))
            screen.blit(txt, (CAM_X + 10, CAM_Y + CAM_H//2 - 10))

        # HUD
        font = pygame.font.SysFont("Arial", 22)
        
        # Calculate elapsed time
        elapsed_time = 0
        if game_state == 'playing':
            elapsed_time = time.time() - game_start_time
        
        speed_text = font.render(f"Speed: {car.speed:.2f}", True, (230,230,230))
        screen.blit(speed_text, (10, 10))
        auto_text = font.render("Auto Move: ON", True, (230,230,230))
        screen.blit(auto_text, (10, 40))
        
        # Display timer
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        timer_text = font.render(f"Time: {minutes:02d}:{seconds:02d}", True, (100, 255, 100))
        screen.blit(timer_text, (10, 70))
        
        # Display vehicles dodged
        dodge_text = font.render(f"Dodged: {vehicles_dodged}", True, (255, 200, 100))
        screen.blit(dodge_text, (10, 100))
        
        # Map lane index to finger count display
        lane_idx = manager.get_current_lane_index()
        lane_names = {2: "2 Fingers (Left)", 3: "3 Fingers (Middle)", 4: "4 Fingers (Right)"}
        lane_status = lane_names.get(lane_idx, f"Lane {lane_idx+1}")
        if manager.is_changing():
            lane_status += " (changing)"
        
        lane_text = font.render(lane_status, True, (180,200,90))
        screen.blit(lane_text, (10, 130))

        # gesture HUD
        gesture_label = last_received_event.get("gesture") if last_received_event else "NO_HAND"
        conf_label = last_received_event.get("model_confidence") if last_received_event else ""
        lat_label = last_received_event.get("latency_ms") if last_received_event else ""
        gesture_text = font.render(f"Gesture: {gesture_label}  Conf: {conf_label}  Lat(ms): {lat_label}", True, (180,200,90))
        screen.blit(gesture_text, (10, 100))

        # keyboard fallback indicator
        if kb_point or kb_fist or kb_index_x is not None:
            kb_text = font.render("Keyboard fallback active", True, (200,160,60))
            screen.blit(kb_text, (10, 130))

        # Show game over overlay if collision occurred
        if game_state == 'game_over':
            show_game_over(screen, final_time, final_dodged)

        pygame.display.flip()

    tracker.stop()
    tracker.join(timeout=2.0)
    pygame.quit()

    print("\n=== FINAL LATENCY SUMMARY ===")
    print_latency_summary(latencies_ms)
    try:
        if latencies_ms:
            with open("latency_summary.txt", "w") as f:
                mean = statistics.mean(latencies_ms)
                med = statistics.median(latencies_ms)
                p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1] if len(latencies_ms) >= 20 else max(latencies_ms)
                mn = min(latencies_ms)
                mx = max(latencies_ms)
                stdev = statistics.stdev(latencies_ms) if len(latencies_ms) >= 2 else 0.0
                f.write(f"samples,{len(latencies_ms)}\n")
                f.write(f"mean_ms,{mean:.3f}\n")
                f.write(f"median_ms,{med:.3f}\n")
                f.write(f"95p_ms,{p95:.3f}\n")
                f.write(f"min_ms,{mn:.3f}\n")
                f.write(f"max_ms,{mx:.3f}\n")
                f.write(f"stdev_ms,{stdev:.3f}\n")
            print("Wrote latency_summary.txt and latency_log.csv")
    except Exception as e:
        print("Failed to write latency summary:", e)

if __name__ == "__main__":
    main()