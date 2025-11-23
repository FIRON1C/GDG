"""
lanes.py

LaneManager and NPC classes for lane-based spawning & movement.

Usage (quick):
    from lanes import LaneManager
    manager = LaneManager(lane_positions, road_top=50, road_bottom=650,
                          spawn_interval_ms=900, min_spawn_gap_px=140)
    # in your main loop:
    manager.update(dt_seconds, scroll_speed)
    manager.draw(screen)

API:
- LaneManager(lane_positions, road_top, road_bottom, spawn_interval_ms=900, interval_jitter_ms=200,
              min_spawn_gap_px=140, npc_speed_range=(1.6, 3.0), max_npcs=8)
    - update(dt, scroll_speed): advances timers, spawns NPCs and updates existing NPCs. dt is seconds.
    - draw(surface): draws NPCs (simple rectangles by default) onto given surface.
    - get_npcs(): returns list of NPC objects for collision checks, etc.
    - clear(): remove all NPCs (useful when restarting level).

NPC fields:
- lane_index (0..lanes-1), x (px), y (px), speed (px/frame-ish), w/h, type
- methods: update(dt, scroll_speed), draw(surface)

Notes:
- This is intentionally dependency-light and uses simple rect sprites so you can replace drawing with real sprites easily.
- Spawn logic avoids spawning an NPC within min_spawn_gap_px (vertical) of another NPC in the same lane.
"""
import pygame
import random
import time

class NPC:
    def __init__(self, lane_index, x, y, speed, npc_type="sedan", color=(120,120,120), width=48, height=76):
        self.lane_index = int(lane_index)
        self.x = float(x)
        self.y = float(y)
        self.speed = float(speed)
        self.npc_type = npc_type
        self.color = color
        self.width = width
        self.height = height
    
    def update(self, scroll_speed):
        """Move NPC down the screen based on scroll speed (simulating player moving forward)"""
        # NPCs move down relative to player
        self.y += scroll_speed + self.speed
    
    def draw(self, surface):
        """Draw simple rectangle for NPC"""
        rect = pygame.Rect(int(self.x - self.width/2), int(self.y - self.height/2), 
                          self.width, self.height)
        pygame.draw.rect(surface, self.color, rect)
        # Add windshield
        windshield = pygame.Rect(int(self.x - self.width/2 + 5), int(self.y - self.height/2 + 5),
                                self.width - 10, 15)
        pygame.draw.rect(surface, (80, 120, 150), windshield)
    
    def get_rect(self):
        """Return collision rectangle"""
        return pygame.Rect(int(self.x - self.width/2), int(self.y - self.height/2),
                          self.width, self.height)


class LaneManager:
    def __init__(self, lane_positions, road_top=50, road_bottom=650,
                 spawn_interval_ms=1200, interval_jitter_ms=400,
                 min_spawn_gap_px=180, npc_speed_range=(0.5, 2.0), max_npcs=10):
        self.lane_positions = lane_positions
        self.lanes = len(lane_positions)
        self.road_top = road_top
        self.road_bottom = road_bottom
        self.spawn_interval_ms = spawn_interval_ms
        self.interval_jitter_ms = interval_jitter_ms
        self.min_spawn_gap_px = min_spawn_gap_px
        self.npc_speed_range = npc_speed_range
        self.max_npcs = max_npcs
        
        self.npcs = []
        self.last_spawn_time = time.time()
        self.next_spawn_delay = self._random_spawn_delay()
        
        # NPC colors
        self.npc_colors = [
            (100, 100, 150),  # Blue
            (150, 100, 100),  # Red
            (100, 150, 100),  # Green
            (150, 150, 100),  # Yellow
            (120, 100, 140),  # Purple
        ]
    
    def _random_spawn_delay(self):
        """Random spawn delay with jitter"""
        base = self.spawn_interval_ms / 1000.0
        jitter = (random.random() - 0.5) * 2 * (self.interval_jitter_ms / 1000.0)
        return max(0.3, base + jitter)
    
    def _can_spawn_in_lane(self, lane_index):
        """Check if we can spawn in this lane (no NPCs too close)"""
        for npc in self.npcs:
            if npc.lane_index == lane_index:
                # Check if NPC is near spawn area (top of road)
                if npc.y < self.road_top + self.min_spawn_gap_px:
                    return False
        return True
    
    def _try_spawn(self):
        """Try to spawn a new NPC"""
        if len(self.npcs) >= self.max_npcs:
            return
        
        # Pick random lane
        available_lanes = [i for i in range(self.lanes) if self._can_spawn_in_lane(i)]
        
        if not available_lanes:
            return
        
        lane_idx = random.choice(available_lanes)
        x = self.lane_positions[lane_idx]
        y = self.road_top - 50  # Spawn above visible area
        speed = random.uniform(*self.npc_speed_range)
        color = random.choice(self.npc_colors)
        
        npc = NPC(lane_idx, x, y, speed, color=color)
        self.npcs.append(npc)
    
    def update(self, scroll_speed):
        """Update NPCs and spawn new ones"""
        now = time.time()
        
        # Spawn timer
        if now - self.last_spawn_time >= self.next_spawn_delay:
            self._try_spawn()
            self.last_spawn_time = now
            self.next_spawn_delay = self._random_spawn_delay()
        
        # Update existing NPCs
        for npc in self.npcs:
            npc.update(scroll_speed)
        
        # Remove NPCs that are off-screen (below road)
        self.npcs = [npc for npc in self.npcs if npc.y < self.road_bottom + 100]
    
    def draw(self, surface):
        """Draw all NPCs"""
        for npc in self.npcs:
            npc.draw(surface)
    
    def get_npcs(self):
        """Return list of NPCs"""
        return self.npcs
    
    def clear(self):
        """Remove all NPCs"""
        self.npcs = []