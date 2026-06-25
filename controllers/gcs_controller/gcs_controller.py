"""
Starling GCS — Ground Control Station (Grid Patrol + Fire Simulation Edition)
==============================================================================
Military interface for the Starling drone swarm.
Runs as a Supervisor controller on the Forest_Supervisor robot.

Features:
  - Grid-based patrol logic (contiguous area assignment via K-Means)
  - Automatic boustrophedon/greedy waypoint navigation
  - Crash detection with automatic backup deployment
  - Manual shoot-down (D key)
  - Live camera feed from selected drone
  - YOLO fire/smoke detection reading (cam_feed/detections.txt)
  - Dynamic fire/smoke incident spawning simulation
  - Fire spreading: undetected fires grow over time
  - Smart alerts: Smoke-only = barbecue, Fire+Smoke = FIRE ALERT

Controls:
  1-6    Select drone
  SPACE  Launch selected drone (from IDLE/BACKUP)
  D      Shoot down / Kill selected drone (triggers backup)
  TAB    Cycle camera between airborne drones
"""

import math
import os
import sys
import json
import random
import traceback

try:
    from controller import Supervisor
except ImportError as e:
    print(f"[GCS] FATAL: Cannot import Supervisor: {e}")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════════
#  COLOR PALETTE  (hex 0xRRGGBB)
# ═══════════════════════════════════════════════════════════════════

C_BG            = 0x080c12
C_GRID          = 0x122a1a
C_GRID_POINT    = 0x163a22
C_RING          = 0x163a22
C_TERRAIN       = 0x2a6a3a
C_LAKE          = 0x0c2840
C_LAKE_EDGE     = 0x1a4a6a
C_AIRBASE       = 0x3a4a5a
C_AIRBASE_EDGE  = 0x5a7a8a
C_DRONE_IDLE    = 0x444444
C_DRONE_AIR     = 0x00ccff
C_DRONE_SEL     = 0x00ff55
C_DRONE_BACKUP  = 0x888800
C_DRONE_CRASH   = 0xdd0000
C_TEXT          = 0x00ff55
C_TEXT_DIM      = 0x2a5a2a
C_TEXT_WHITE    = 0xcccccc
C_TEXT_WARN     = 0xff8800
C_TEXT_FIRE     = 0xff4400
C_TEXT_SMOKE    = 0xaaaaaa
C_PANEL_BG      = 0x0a0f15
C_PANEL_BORDER  = 0x1a3a2a
C_LED_GREEN     = 0x00dd00
C_LED_RED       = 0xdd0000
C_LED_YELLOW    = 0xdddd00
C_SEL_BG        = 0x0f1f15
C_HEADER_BG     = 0x0c1a12
C_CROSSHAIR     = 0x1a3a2a
C_FIRE_ICON     = 0xff3300
C_SMOKE_ICON    = 0x888888
C_ALERT_BG      = 0x1a0a00

# ═══════════════════════════════════════════════════════════════════
#  MAP CONSTANTS
# ═══════════════════════════════════════════════════════════════════

TERRAIN_SIZE = 400.0
LAKE_WX, LAKE_WY = 0.0, 0.0
LAKE_R           = 42.0
BASE_WX, BASE_WY = -156.5, -149.5
BASE_W, BASE_H   = 37.0, 45.0

GRID_SPACING = 20.0

# ═══════════════════════════════════════════════════════════════════
#  DISPLAY LAYOUT  (1024 × 768)
# ═══════════════════════════════════════════════════════════════════

DISP_W      = 1024
DISP_H      = 768
RADAR_SZ    = 768
RADAR_CX    = RADAR_SZ // 2
RADAR_CY    = RADAR_SZ // 2
RADAR_R     = 345
MAP_RANGE   = 210.0
SCALE       = RADAR_R / MAP_RANGE

PANEL_X     = RADAR_SZ + 4
PANEL_W     = DISP_W - PANEL_X

# ═══════════════════════════════════════════════════════════════════
#  DRONE DEFINITIONS
# ═══════════════════════════════════════════════════════════════════

DRONE_NAMES  = [f"Starling_{i}" for i in range(1, 13)]
DRONE_COLORS = [
    0x00ccff, 0xff6633, 0x33ff99, 0xffee00, 
    0xff33cc, 0x33ddff, 0x55ff55, 0xff5555,
    0xbbbbff, 0xffaa00, 0x00aaff, 0xff00aa
]
PRIMARY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]    # Starling 1-8: primary fleet
BACKUP_INDICES  = [8, 9, 10, 11]              # Starling 9-12: backups

# ═══════════════════════════════════════════════════════════════════
#  CRASH DETECTION
# ═══════════════════════════════════════════════════════════════════

CRASH_ALT_THRESHOLD = 5.0    # if altitude drops below this, drone crashed
CRASH_CHECK_DELAY   = 200    # don't check for crash in first N ticks after launch

# ═══════════════════════════════════════════════════════════════════
#  TIMING
# ═══════════════════════════════════════════════════════════════════

REDRAW_EVERY      = 10   # Optimize UI draw (6 FPS) to prevent lag
CAM_LOAD_EVERY    = 4    # Optimize camera load (15 FPS) to prevent lag

# ═══════════════════════════════════════════════════════════════════
#  CAMERA FEED PATH
# ═══════════════════════════════════════════════════════════════════

CAM_FEED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cam_feed")
)
CAM_FEED_FILE    = os.path.join(CAM_FEED_DIR, "active.jpg")
DETECTIONS_FILE  = os.path.join(CAM_FEED_DIR, "detections.txt")

# ═══════════════════════════════════════════════════════════════════
#  SIMULATION SCENARIO CONSTANTS
# ═══════════════════════════════════════════════════════════════════

# How many drones must be at their waypoints before incidents start spawning
MIN_PATROLLING_DRONES = 2

# Seconds of sim time between potential incident spawns (min, max)
INCIDENT_SPAWN_INTERVAL_MIN = 10.0
INCIDENT_SPAWN_INTERVAL_MAX = 20.0

# Seconds between fire spreading events (when fire is active but undetected)
SPREAD_INTERVAL_MIN = 8.0
SPREAD_INTERVAL_MAX = 20.0

# Spread radius around the original fire position (meters)
SPREAD_RADIUS_MIN = 3.0
SPREAD_RADIUS_MAX = 12.0

# Drone cruise altitude — used to estimate ground Z from drone position
DRONE_TARGET_ALTITUDE = 35.0

# Scale for dynamically spawned objects
SPAWN_SCALE = "3 3 3"

# Probability that a spawned incident is fire (vs smoke-only)
FIRE_PROBABILITY = 0.5

# Waypoint arrival distance to count as "at waypoint"
WAYPOINT_ARRIVAL_DIST = 12.0


# ═══════════════════════════════════════════════════════════════════
#  COORDINATE CONVERSION
# ═══════════════════════════════════════════════════════════════════

def w2r(wx, wy):
    """World coords → radar screen coords (Y flipped)."""
    return (int(RADAR_CX + wx * SCALE),
            int(RADAR_CY - wy * SCALE))

STATE_LABELS = {
    "IDLE":     ("GND", C_LED_RED),
    "BACKUP":   ("SBY", C_LED_YELLOW),
    "LAUNCHED": ("AIR", C_LED_GREEN),
    "CRASHED":  ("XXX", C_DRONE_CRASH),
}

# ═══════════════════════════════════════════════════════════════════
#  INCIDENT TRACKER
# ═══════════════════════════════════════════════════════════════════

class Incident:
    """Tracks a spawned fire/smoke event in the simulation."""
    _id_counter = 0

    def __init__(self, inc_type, x, y, z):
        Incident._id_counter += 1
        self.id          = Incident._id_counter
        self.type        = inc_type    # "fire" or "smoke"
        self.x           = x
        self.y           = y
        self.z           = z
        self.detected    = False       # True once YOLO confirms
        self.alert_level = None        # "FIRE" | "SMOKE" | None
        self.spawn_count = 1           # number of objects spawned so far
        self.next_spread = 0.0         # sim time for next spread event
        self.responding_drones = []    # drone indices dispatched to this fire
        self.response_sent     = False # True once dispatch command sent

    def __repr__(self):
        return f"Incident({self.type} @{self.x:.0f},{self.y:.0f} det={self.detected})"


# ═══════════════════════════════════════════════════════════════════
#  GCS CLASS
# ═══════════════════════════════════════════════════════════════════

class GCS:

    def __init__(self):
        self.sv       = Supervisor()
        self.ts       = int(self.sv.getBasicTimeStep())
        self.display  = self.sv.getDevice("gcs_display")

        # Determine lake parameters based on world name
        world_path = self.sv.getWorldPath()
        self.world_name = os.path.basename(world_path)
        
        global LAKE_WX, LAKE_WY, LAKE_R
        if "BlackSea" in self.world_name:
            LAKE_WX, LAKE_WY = 80.0, -30.0
            LAKE_R = 30.0
        elif "Mediterranean" in self.world_name:
            LAKE_WX, LAKE_WY = 0.0, 0.0
            LAKE_R = 0.0
        elif "Alpine" in self.world_name:
            LAKE_WX, LAKE_WY = 30.0, 50.0
            LAKE_R = 25.0
        else:
            LAKE_WX, LAKE_WY = 0.0, 0.0
            LAKE_R = 42.0

        self.kb       = self.sv.getKeyboard()
        self.kb.enable(self.ts)

        # Drone registry
        self.drones = []
        for i, name in enumerate(DRONE_NAMES):
            node = self.sv.getFromDef(name)
            if i in PRIMARY_INDICES:
                state = "LAUNCHED"
            else:
                state = "BACKUP"
            self.drones.append({
                "name":       name,
                "node":       node,
                "state":      state,
                "pos":        [0.0, 0.0, 0.0],
                "color":      DRONE_COLORS[i],
                "target_wp":  None,
                "launch_tick": 0,
                "fire_response": False,   # True if drone is responding to a fire
                "fire_wp":      None,     # (x, y) of fire location if responding
                "has_reached_first_wp": False,
            })

        self.sel       = 0
        self.tick      = 0
        self.cam_ir    = None
        self.fleet_changed = True

        self._init_grid()

        # ── Simulation state ───────────────────────────────────────
        self.incidents         = []          # list of active Incident objects
        
        # Will start the timer ONLY when all active drones reach their first point
        self.next_spawn_time   = float('inf')

        # YOLO detection state
        self.last_det_mtime    = 0.0
        self.last_detection    = None        # parsed JSON from detections.txt
        self.yolo_fire         = False       # YOLO sees fire class
        self.yolo_smoke        = False       # YOLO sees smoke class

        # Alert history for display
        self.alert_log         = []          # list of (sim_time, text, color)
        self.alert_flash       = 0           # flash counter for active fire alert

        os.makedirs(CAM_FEED_DIR, exist_ok=True)

        # Clean up stale files
        for f in [CAM_FEED_FILE, DETECTIONS_FILE, os.path.join(CAM_FEED_DIR, "annotated.jpg")]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                    print(f"[GCS] Removed stale cam_feed/{os.path.basename(f)}")
                except Exception:
                    pass

    # ── Schedule helpers ──────────────────────────────────────────

    def _schedule_next_spawn(self):
        interval = random.uniform(INCIDENT_SPAWN_INTERVAL_MIN,
                                  INCIDENT_SPAWN_INTERVAL_MAX)
        self.next_spawn_time = self.sv.getTime() + interval

    def _schedule_spread(self, incident):
        interval = random.uniform(SPREAD_INTERVAL_MIN, SPREAD_INTERVAL_MAX)
        incident.next_spread = self.sv.getTime() + interval

    # ── Grid Logic ────────────────────────────────────────────────

    def _init_grid(self):
        self.grid = []
        step = 20
        base_x, base_y = -155.0, -155.0
        base_radius = 45.0

        for x in range(int(-TERRAIN_SIZE/2) + 10, int(TERRAIN_SIZE/2), step):
            for y in range(int(-TERRAIN_SIZE/2) + 10, int(TERRAIN_SIZE/2), step):
                px = x + step/2
                py = y + step/2

                dx = px - LAKE_WX
                dy = py - LAKE_WY
                if dx*dx + dy*dy <= LAKE_R**2:
                    continue

                db_x = px - base_x
                db_y = py - base_y
                if db_x*db_x + db_y*db_y <= base_radius**2:
                    continue

                self.grid.append([px, py, None, False])

    def partition_grid(self, airborne_indices):
        """K-Means clustering to assign contiguous regions to drones."""
        k = len(airborne_indices)
        if k == 0:
            for p in self.grid:
                p[2] = None
            return

        centroids = []
        for idx in airborne_indices:
            centroids.append([self.drones[idx]["pos"][0], self.drones[idx]["pos"][1]])

        for _ in range(10):
            for p in self.grid:
                best_d = float('inf')
                best_idx = None
                for i, c in zip(airborne_indices, centroids):
                    d = (p[0] - c[0])**2 + (p[1] - c[1])**2
                    if d < best_d:
                        best_d = d
                        best_idx = i
                p[2] = best_idx

            for i, idx in enumerate(airborne_indices):
                assigned = [p for p in self.grid if p[2] == idx]
                if assigned:
                    cx = sum(p[0] for p in assigned) / len(assigned)
                    cy = sum(p[1] for p in assigned) / len(assigned)
                    centroids[i] = [cx, cy]

        for p in self.grid:
            p[3] = False
        for idx in airborne_indices:
            self.drones[idx]["target_wp"] = None

    def update_waypoints(self):
        """Assign next waypoint to each active drone."""
        for i, dr in enumerate(self.drones):
            if dr["state"] != "LAUNCHED":
                dr["target_wp"] = None
                continue

            # Fire response override: drone goes to fire location instead of patrol
            if dr["fire_response"] and dr["fire_wp"] is not None:
                dr["target_wp"] = dr["fire_wp"]
                continue

            unvisited = [p for p in self.grid if p[2] == i and not p[3]]
            if not unvisited:
                dr["target_wp"] = None
                continue

            if dr["target_wp"] is not None:
                tx, ty = dr["target_wp"]
                dist = math.sqrt((dr["pos"][0] - tx)**2 + (dr["pos"][1] - ty)**2)
                if dist < 6.0:
                    dr["has_reached_first_wp"] = True
                    for p in self.grid:
                        if p[0] == tx and p[1] == ty:
                            p[3] = True
                    dr["target_wp"] = None

            if dr["target_wp"] is None:
                unvisited = [p for p in self.grid if p[2] == i and not p[3]]
                if unvisited:
                    best = min(unvisited, key=lambda p: (p[0] - dr["pos"][0])**2 + (p[1] - dr["pos"][1])**2)
                    dr["target_wp"] = (best[0], best[1])

    # ── Input ─────────────────────────────────────────────────────

    def handle_input(self):
        key = self.kb.getKey()
        while key != -1:
            if ord('1') <= key <= ord('9'):
                self.sel = key - ord('1')
                print(f"[GCS] Selected: {self.drones[self.sel]['name']}")

            elif key == ord(' '):
                dr = self.drones[self.sel]
                if dr["state"] in ("IDLE", "BACKUP"):
                    dr["state"] = "LAUNCHED"
                    dr["launch_tick"] = self.tick
                    print(f"[GCS] ★ LAUNCH {dr['name']}")
                    self.fleet_changed = True

            elif key in (ord('D'), ord('d')):
                dr = self.drones[self.sel]
                if dr["state"] == "LAUNCHED":
                    dr["state"] = "CRASHED"
                    print(f"[GCS] ⚠ SHOOT DOWN / KILL {dr['name']} (Manually triggered)")
                    self._deploy_backup(self.sel)
                    self.fleet_changed = True

            elif key == 9:      # TAB
                airborne = [i for i, d in enumerate(self.drones)
                            if d["state"] == "LAUNCHED"]
                if airborne:
                    try:
                        ci = airborne.index(self.sel)
                        self.sel = airborne[(ci + 1) % len(airborne)]
                    except ValueError:
                        self.sel = airborne[0]
                    print(f"[GCS] Camera → {self.drones[self.sel]['name']}")

            key = self.kb.getKey()

    # ── Drone data ────────────────────────────────────────────────

    def read_drones(self):
        for dr in self.drones:
            if dr["node"]:
                try:
                    p = dr["node"].getField("translation").getSFVec3f()
                    dr["pos"] = [p[0], p[1], p[2]]
                except Exception:
                    pass

    # ── Crash detection & backup deployment ───────────────────────

    def check_crashes(self):
        for i, dr in enumerate(self.drones):
            if dr["state"] != "LAUNCHED":
                continue
            if (self.tick - dr["launch_tick"]) < CRASH_CHECK_DELAY:
                continue
            if dr["pos"][2] < CRASH_ALT_THRESHOLD:
                dr["state"] = "CRASHED"
                print(f"[GCS] ⚠ CRASH DETECTED: {dr['name']}  alt={dr['pos'][2]:.1f}m")
                self._deploy_backup(i)
                self.fleet_changed = True

    def _deploy_backup(self, crashed_idx):
        for bi in BACKUP_INDICES:
            dr = self.drones[bi]
            if dr["state"] == "BACKUP":
                dr["state"] = "LAUNCHED"
                dr["launch_tick"] = self.tick
                print(f"[GCS] ★ AUTO-DEPLOYING BACKUP {dr['name']} to replace {self.drones[crashed_idx]['name']}")
                return
        print("[GCS] ⚠ NO BACKUPS AVAILABLE!")

    # ── Command sync ──────────────────────────────────────────────

    def sync_commands(self):
        for i, dr in enumerate(self.drones):
            if dr["node"] is None:
                continue

            if dr["state"] == "CRASHED":
                parts = ["KILL"]
            elif dr["state"] == "LAUNCHED":
                parts = ["LAUNCH"]
                if dr["target_wp"]:
                    parts.append(f"WP:{dr['target_wp'][0]:.1f},{dr['target_wp'][1]:.1f}")
            else:
                parts = ["IDLE"]

            if i == self.sel:
                parts.append("CAM_ON")

            try:
                dr["node"].getField("customData").setSFString("|".join(parts))
            except Exception:
                pass

    # ═══════════════════════════════════════════════════════════════
    #  SIMULATION SCENARIO
    # ═══════════════════════════════════════════════════════════════

    def _patrolling_drones(self):
        """Return indices of drones that are airborne and have reached their first waypoint."""
        result = []
        for i, dr in enumerate(self.drones):
            if dr["state"] != "LAUNCHED":
                continue
            if dr["pos"][2] < 20.0:   # not yet at altitude
                continue
            if dr.get("has_reached_first_wp", False):
                result.append(i)
        return result

    def _get_smoke_proto(self, z):
        """Determine the correct Smoke PROTO based on world and elevation (tree type)."""
        if "BlackSea" in self.world_name:
            if z < 15.0:
                return "SmokeYellow"  # Oak/BigSassafras
            return "Smoke"            # Pine
        elif "Mediterranean" in self.world_name:
            if z < 10.0:
                return "SmokeOrange"  # Oak/BigSassafras
            elif z < 18.0:
                return "SmokeYellow"  # Cypress/Oak
            return "Smoke"            # Pine
        elif "Alpine" in self.world_name:
            if z < 14.0:
                return "SmokeOrange"  # Oak/BigSassafras
            elif z < 20.0:
                return "SmokeYellow"  # Mixed
            return "Smoke"            # Pine
        return "Smoke"                # Default

    def _spawn_node(self, node_str):
        """Spawn a new node into the scene via the Supervisor root children field."""
        try:
            root_children = self.sv.getRoot().getField("children")
            root_children.importMFNodeFromString(-1, node_str)
            return True
        except Exception as e:
            print(f"[GCS] Spawn error: {e}")
            return False

    def _get_terrain_z(self, x, y):
        """Read true terrain height from Webots ElevationGrid to avoid underground fires."""
        if getattr(self, 'terrain_grid', None) is None:
            self.terrain_grid = None
            terrain_node = self.sv.getFromDef("TERRAIN")
            if terrain_node:
                try:
                    children = terrain_node.getField("children")
                    shape = children.getMFNode(0)
                    geometry = shape.getField("geometry").getSFNode()
                    height_field = geometry.getField("height")
                    
                    x_dim = geometry.getField("xDimension").getSFInt32()
                    y_dim = geometry.getField("yDimension").getSFInt32()
                    x_space = geometry.getField("xSpacing").getSFFloat()
                    y_space = geometry.getField("ySpacing").getSFFloat()
                    
                    heights = []
                    for i in range(x_dim * y_dim):
                        heights.append(height_field.getMFFloat(i))
                        
                    self.terrain_grid = {
                        'heights': heights, 'x_dim': x_dim, 'y_dim': y_dim,
                        'x_space': x_space, 'y_space': y_space,
                        'origin_x': -200.0, 'origin_y': -200.0
                    }
                except Exception as e:
                    print(f"[GCS] Error reading terrain: {e}")
        
        if not self.terrain_grid:
            return 0.0
            
        tg = self.terrain_grid
        gx = (x - tg['origin_x']) / tg['x_space']
        gy = (y - tg['origin_y']) / tg['y_space']
        
        gx0 = max(0, min(tg['x_dim'] - 1, int(gx)))
        gy0 = max(0, min(tg['y_dim'] - 1, int(gy)))
        gx1 = min(gx0 + 1, tg['x_dim'] - 1)
        gy1 = min(gy0 + 1, tg['y_dim'] - 1)
        
        fx = gx - int(gx)
        fy = gy - int(gy)
        
        z00 = tg['heights'][gy0 * tg['x_dim'] + gx0]
        z10 = tg['heights'][gy0 * tg['x_dim'] + gx1]
        z01 = tg['heights'][gy1 * tg['x_dim'] + gx0]
        z11 = tg['heights'][gy1 * tg['x_dim'] + gx1]
        
        z = z00 * (1 - fx) * (1 - fy) + z10 * fx * (1 - fy) + z01 * (1 - fx) * fy + z11 * fx * fy
        return max(0.0, z)

    def _spawn_incident(self, drone_idx):
        """Spawn a fire or smoke incident near the given drone's position."""
        dr     = self.drones[drone_idx]
        base_x = dr["pos"][0]
        base_y = dr["pos"][1]

        # Random offset from drone position (so it's in the drone's patrol zone)
        angle  = random.uniform(0, 2 * math.pi)
        dist   = random.uniform(5.0, 30.0)
        inc_x  = base_x + math.cos(angle) * dist
        inc_y  = base_y + math.sin(angle) * dist
        # Determine exact terrain height at (inc_x, inc_y) to spawn perfectly on ground
        inc_z  = self._get_terrain_z(inc_x, inc_y)

        is_fire = random.random() < FIRE_PROBABILITY
        inc_type = "fire" if is_fire else "smoke"

        inc = Incident(inc_type, inc_x, inc_y, inc_z)
        self.incidents.append(inc)

        print(f"[GCS] [NEW] INCIDENT #{inc.id} spawned: {inc_type.upper()} at "
              f"({inc_x:.1f}, {inc_y:.1f})")

        smoke_proto = self._get_smoke_proto(inc_z)

        if is_fire:
            # Spawn fire + smoke together
            self._spawn_node(
                f'DEF SIM_FIRE_{inc.id} Fire {{'
                f'  translation {inc_x:.2f} {inc_y:.2f} {inc_z:.2f}'
                f'  scale {SPAWN_SCALE}'
                f'  name "sim_fire_{inc.id}"'
                f'  fireRadius 0.35'
                f'}}'
            )
            # Accompanying smoke (slightly above fire)
            self._spawn_node(
                f'DEF SIM_SMOKE_{inc.id} {smoke_proto} {{'
                f'  translation {inc_x:.2f} {inc_y:.2f} {inc_z + 0.5:.2f}'
                f'  scale {SPAWN_SCALE}'
                f'  name "sim_smoke_{inc.id}"'
                f'  smokeRadius 0.25'
                f'}}'
            )
        else:
            # Smoke only — barbecue scenario
            self._spawn_node(
                f'DEF SIM_SMOKE_{inc.id} {smoke_proto} {{'
                f'  translation {inc_x:.2f} {inc_y:.2f} {inc_z:.2f}'
                f'  scale {SPAWN_SCALE}'
                f'  name "sim_smoke_{inc.id}"'
                f'  smokeRadius 0.25'
                f'}}'
            )

        self._schedule_spread(inc)
        return inc

    def _spread_fire(self, incident):
        """Spawn additional fire/smoke objects around an undetected fire."""
        offset_angle  = random.uniform(0, 2 * math.pi)
        offset_dist   = random.uniform(SPREAD_RADIUS_MIN, SPREAD_RADIUS_MAX)
        spread_x      = incident.x + math.cos(offset_angle) * offset_dist
        spread_y      = incident.y + math.sin(offset_angle) * offset_dist
        spread_z      = incident.z
        spread_id     = f"{incident.id}s{incident.spawn_count}"

        incident.spawn_count += 1

        print(f"[GCS] [FIRE] Fire #{incident.id} SPREADING -> spawn {incident.spawn_count} "
              f"at ({spread_x:.1f}, {spread_y:.1f})")

        self._spawn_node(
            f'DEF SIM_FIRE_{spread_id} Fire {{'
            f'  translation {spread_x:.2f} {spread_y:.2f} {spread_z:.2f}'
            f'  scale {SPAWN_SCALE}'
            f'  name "sim_fire_{spread_id}"'
            f'  fireRadius 0.35'
            f'}}'
        )
        smoke_proto = self._get_smoke_proto(spread_z)
        self._spawn_node(
            f'DEF SIM_SMOKE_{spread_id} {smoke_proto} {{'
            f'  translation {spread_x:.2f} {spread_y:.2f} {spread_z + 0.5:.2f}'
            f'  scale {SPAWN_SCALE}'
            f'  name "sim_smoke_{spread_id}"'
            f'  smokeRadius 0.25'
            f'}}'
        )

        self._schedule_spread(incident)

    def _read_yolo_detections(self):
        """Read YOLO detection results from cam_feed/detections.txt."""
        if not os.path.exists(DETECTIONS_FILE):
            return
        try:
            mtime = os.path.getmtime(DETECTIONS_FILE)
            if mtime <= self.last_det_mtime:
                return
            self.last_det_mtime = mtime
            with open(DETECTIONS_FILE, "r") as f:
                data = json.load(f)
            self.last_detection = data
            classes_seen = {d["class"].lower() for d in data.get("detections", [])}
            self.yolo_fire  = "fire"  in classes_seen
            self.yolo_smoke = "smoke" in classes_seen
        except Exception:
            pass

    def _push_alert(self, text, color):
        """Add an alert to the log (max 4 entries)."""
        sim_t = self.sv.getTime()
        self.alert_log.append((sim_t, text, color))
        if len(self.alert_log) > 4:
            self.alert_log.pop(0)

    def update_simulation(self):
        """Main simulation tick: spawning, detection, spreading, alerting."""
        sim_time       = self.sv.getTime()
        patrolling     = self._patrolling_drones()

        # ── Read YOLO detections ────────────────────────────────────
        self._read_yolo_detections()

        # ── Check incidents against YOLO output ────────────────────
        for inc in self.incidents:
            if inc.detected:
                # Fire already detected — dispatch response if not yet sent
                if inc.type == "fire" and not inc.response_sent:
                    self._dispatch_fire_response(inc)
                continue  # already handled

            if inc.type == "fire":
                if self.yolo_fire:
                    # Fire confirmed by YOLO
                    inc.detected    = True
                    inc.alert_level = "FIRE"
                    msg = f"[FIRE] FIRE ALERT! Inc#{inc.id} detected at ({inc.x:.0f},{inc.y:.0f})"
                    print(f"[GCS] {msg}")
                    self._push_alert(msg, C_TEXT_FIRE)
                    self.alert_flash = 30   # flash for 30 redraws
                    # Dispatch fire response immediately
                    self._dispatch_fire_response(inc)
                elif self.yolo_smoke:
                    # YOLO sees smoke but not fire yet — could still be fire, keep spreading
                    pass
                else:
                    # Not detected — spread it
                    if sim_time >= inc.next_spread:
                        self._spread_fire(inc)

            elif inc.type == "smoke":
                if self.yolo_smoke and not self.yolo_fire:
                    # Smoke detected, no fire → barbecue
                    inc.detected    = True
                    inc.alert_level = "SMOKE"
                    msg = f"[WARN] SMOKE ONLY at ({inc.x:.0f},{inc.y:.0f}) -- possible barbecue"
                    print(f"[GCS] {msg}")
                    self._push_alert(msg, C_TEXT_SMOKE)
                elif not self.yolo_smoke:
                    # Smoke not detected yet — spread more smoke
                    if sim_time >= inc.next_spread:
                        spread_id = f"{inc.id}s{inc.spawn_count}"
                        inc.spawn_count += 1
                        ox = inc.x + random.uniform(-8, 8)
                        oy = inc.y + random.uniform(-8, 8)
                        self._spawn_node(
                            f'DEF SIM_SMOKE_{spread_id} Smoke {{'
                            f'  translation {ox:.2f} {oy:.2f} {inc.z:.2f}'
                            f'  scale {SPAWN_SCALE}'
                            f'  name "sim_smoke_{spread_id}"'
                            f'  smokeRadius 0.25'
                            f'}}'
                        )
                        self._schedule_spread(inc)

        # ── Decrement alert flash ───────────────────────────────────
        if self.alert_flash > 0:
            self.alert_flash -= 1

        # ── Attempt to spawn a new incident ────────────────────────
        active_drones = [d for d in self.drones if d["state"] == "LAUNCHED"]
        all_arrived = (len(patrolling) == len(active_drones) and len(active_drones) > 0)

        # 1. Start the countdown ONLY when all active drones have reached their first waypoint
        if all_arrived and self.next_spawn_time == float('inf'):
            interval = random.uniform(INCIDENT_SPAWN_INTERVAL_MIN, INCIDENT_SPAWN_INTERVAL_MAX)
            self.next_spawn_time = sim_time + interval
            print(f"[GCS] ALL drones reached patrol points! First fire scheduled in {interval:.1f} seconds.")

        # 2. Spawn the fire when the time is reached
        if all_arrived and sim_time >= self.next_spawn_time:
            # Pick a random patrolling drone to spawn near
            target_drone_idx = random.choice(patrolling)
            self._spawn_incident(target_drone_idx)
            self._schedule_next_spawn()

    # ── Fire Response Dispatch ────────────────────────────────────

    def _dispatch_fire_response(self, incident):
        """Redirect detecting drone + nearest drone to fire location."""
        if incident.response_sent:
            return
        incident.response_sent = True

        fire_x, fire_y = incident.x, incident.y

        # 1) Redirect the currently selected (detecting) drone
        sel_dr = self.drones[self.sel]
        if sel_dr["state"] == "LAUNCHED":
            sel_dr["fire_response"] = True
            sel_dr["fire_wp"] = (fire_x, fire_y)
            sel_dr["target_wp"] = (fire_x, fire_y)
            incident.responding_drones.append(self.sel)
            print(f"[GCS] >> FIRE RESPONSE: {sel_dr['name']} diverting to fire at "
                  f"({fire_x:.0f}, {fire_y:.0f})")
            self._push_alert(
                f"{sel_dr['name']} -> fire ({fire_x:.0f},{fire_y:.0f})",
                C_TEXT_FIRE
            )

        # 2) Find nearest OTHER launched drone and redirect it too
        best_idx = None
        best_dist = float('inf')
        for i, dr in enumerate(self.drones):
            if i == self.sel:
                continue
            if dr["state"] != "LAUNCHED":
                continue
            if dr["fire_response"]:
                continue  # already responding to another fire
            dx = dr["pos"][0] - fire_x
            dy = dr["pos"][1] - fire_y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_idx is not None:
            support_dr = self.drones[best_idx]
            support_dr["fire_response"] = True
            support_dr["fire_wp"] = (fire_x, fire_y)
            support_dr["target_wp"] = (fire_x, fire_y)
            incident.responding_drones.append(best_idx)
            print(f"[GCS] >> FIRE SUPPORT: {support_dr['name']} (nearest, {best_dist:.0f}m) "
                  f"diverting to fire at ({fire_x:.0f}, {fire_y:.0f})")
            self._push_alert(
                f"{support_dr['name']} support -> ({fire_x:.0f},{fire_y:.0f})",
                C_TEXT_WARN
            )

    # ═══════════════════════════════════════════════════════════════
    #  DRAWING
    # ═══════════════════════════════════════════════════════════════

    def _in_radar(self, sx, sy):
        dx = sx - RADAR_CX
        dy = sy - RADAR_CY
        return (dx * dx + dy * dy) <= RADAR_R * RADAR_R

    def draw_bg(self):
        d = self.display

        d.setColor(C_BG)
        d.fillRectangle(0, 0, DISP_W, DISP_H)

        d.setColor(C_TERRAIN)
        x1, y1 = w2r(-TERRAIN_SIZE / 2, TERRAIN_SIZE / 2)
        x2, y2 = w2r(TERRAIN_SIZE / 2, -TERRAIN_SIZE / 2)
        d.fillRectangle(x1, y1, x2 - x1, y2 - y1)

        d.setColor(C_GRID)
        for i in range(1, 4):
            offset = i * 15
            d.drawRectangle(x1 + offset, y1 + offset,
                            (x2 - x1) - 2*offset, (y2 - y1) - 2*offset)

        ch = 8
        d.setColor(C_CROSSHAIR)
        d.drawLine(RADAR_CX - ch, RADAR_CY, RADAR_CX + ch, RADAR_CY)
        d.drawLine(RADAR_CX, RADAR_CY - ch, RADAR_CX, RADAR_CY + ch)

    def draw_features(self):
        d = self.display

        lx, ly = w2r(LAKE_WX, LAKE_WY)
        lr = int(LAKE_R * SCALE)
        if lr > 0:
            d.setColor(C_LAKE)
            d.fillOval(lx, ly, lr, lr)
            d.setColor(C_LAKE_EDGE)
            d.drawOval(lx, ly, lr, lr)

        bx, by = w2r(BASE_WX - BASE_W / 2, BASE_WY + BASE_H / 2)
        bw = int(BASE_W * SCALE)
        bh = int(BASE_H * SCALE)
        d.setColor(C_AIRBASE)
        d.fillRectangle(bx, by, bw, bh)
        d.setColor(C_AIRBASE_EDGE)
        d.drawRectangle(bx, by, bw, bh)
        d.setColor(C_TEXT_DIM)
        d.drawText("GCS", bx + 3, by + 3)

    def draw_patrol_grid(self):
        d = self.display
        for p in self.grid:
            sx, sy = w2r(p[0], p[1])
            idx     = p[2]
            scanned = p[3]

            if idx is not None:
                color = self.drones[idx]["color"]
            else:
                color = C_GRID_POINT

            if scanned:
                r = (color >> 16) & 0xff
                g = (color >>  8) & 0xff
                b = color & 0xff
                color = (int(r*0.25) << 16) | (int(g*0.25) << 8) | int(b*0.25)

            d.setColor(color)
            d.fillRectangle(sx - 2, sy - 2, 4, 4)

    def draw_incidents(self):
        """Draw spawned incidents on the radar."""
        d = self.display
        for inc in self.incidents:
            sx, sy = w2r(inc.x, inc.y)
            if inc.alert_level == "FIRE":
                # Detected fire — bright red pulsing icon
                flash = (self.alert_flash % 6) < 3
                color = C_FIRE_ICON if flash else 0xff8800
                d.setColor(color)
                d.fillOval(sx, sy, 8, 8)
                d.setColor(0xffff00)
                d.drawOval(sx, sy, 12, 12)
                d.drawText("F", sx - 4, sy - 12)
            elif inc.alert_level == "SMOKE":
                # Detected smoke-only
                d.setColor(C_SMOKE_ICON)
                d.fillOval(sx, sy, 6, 6)
                d.drawText("S", sx - 4, sy - 10)
            elif inc.type == "fire":
                # Undetected fire — orange
                d.setColor(0xff6600)
                d.fillOval(sx, sy, 5, 5)
            else:
                # Undetected smoke — gray
                d.setColor(0x666666)
                d.fillOval(sx, sy, 4, 4)

    def draw_drones(self):
        d = self.display

        for i, dr in enumerate(self.drones):
            if dr["node"] is None:
                continue
            sx, sy = w2r(dr["pos"][0], dr["pos"][1])

            is_sel = (i == self.sel)
            state  = dr["state"]

            if state == "CRASHED":
                color = C_DRONE_CRASH
                sz = 6
            elif is_sel:
                color = C_DRONE_SEL
                sz = 7
            elif state == "LAUNCHED":
                color = dr["color"]
                sz = 6
            elif state == "BACKUP":
                color = C_DRONE_BACKUP
                sz = 4
            else:
                color = C_DRONE_IDLE
                sz = 4

            if state == "LAUNCHED" and dr["target_wp"]:
                tx, ty = w2r(dr["target_wp"][0], dr["target_wp"][1])
                d.setColor(color)
                d.drawLine(sx, sy, tx, ty)
                d.drawLine(sx + 1, sy, tx + 1, ty)
                d.drawLine(sx, sy + 1, tx, ty + 1)

            d.setColor(color)
            d.fillOval(sx, sy, sz, sz)

            if is_sel:
                d.drawOval(sx, sy, sz + 3, sz + 3)

            if state == "CRASHED":
                d.drawLine(sx - 5, sy - 5, sx + 5, sy + 5)
                d.drawLine(sx - 5, sy + 5, sx + 5, sy - 5)

            d.drawText(f"S{i + 1}", sx + sz + 3, sy - 6)

            if state == "LAUNCHED":
                d.setColor(C_TEXT_DIM)
                d.drawText(f"{dr['pos'][2]:.0f}m", sx + sz + 3, sy + 4)

    # ── Drawing: status panel ─────────────────────────────────────

    def draw_panel(self):
        d = self.display

        d.setColor(C_PANEL_BG)
        d.fillRectangle(PANEL_X, 0, PANEL_W, DISP_H)
        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X, 0, PANEL_X, DISP_H)

        d.setColor(C_HEADER_BG)
        d.fillRectangle(PANEL_X + 1, 0, PANEL_W - 1, 48)
        d.setColor(C_TEXT)
        d.drawText("STARLING  GCS", PANEL_X + 12, 8)
        d.setColor(C_TEXT_DIM)
        d.drawText("FIRE PATROL v3.0", PANEL_X + 12, 26)
        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, 48, DISP_W - 4, 48)

        d.setColor(C_TEXT)
        d.drawText("FLEET STATUS", PANEL_X + 12, 56)

        y = 74
        for i, dr in enumerate(self.drones):
            is_sel = (i == self.sel)

            if is_sel:
                d.setColor(C_SEL_BG)
                d.fillRectangle(PANEL_X + 4, y - 1, PANEL_W - 8, 14)
                d.setColor(C_DRONE_SEL)
                d.drawText("\u25b6", PANEL_X + 7, y - 1)

            label, led_color = STATE_LABELS.get(dr["state"], ("???", C_LED_RED))
            d.setColor(led_color)
            d.fillOval(PANEL_X + 22, y + 4, 4, 4)

            d.setColor(C_TEXT_WHITE if is_sel else C_TEXT_DIM)
            d.drawText(f"S{i + 1}", PANEL_X + 34, y - 2)

            d.setColor(led_color)
            d.drawText(label, PANEL_X + 62, y - 2)

            d.setColor(C_TEXT_DIM)
            d.drawText(f"{dr['pos'][2]:.0f}m", PANEL_X + 100, y - 2)

            y += 16

        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, y + 2, DISP_W - 4, y + 2)
        y += 8

        # ── Selected drone info ─────────────────────────────────────
        sel_dr = self.drones[self.sel]
        d.setColor(C_TEXT)
        d.drawText("SELECTED", PANEL_X + 12, y); y += 18
        d.setColor(C_TEXT_WHITE)
        d.drawText(sel_dr["name"], PANEL_X + 12, y); y += 16
        d.setColor(C_TEXT_DIM)
        d.drawText(f"State : {sel_dr['state']}", PANEL_X + 12, y); y += 14
        d.drawText(f"Alt   : {sel_dr['pos'][2]:.1f} m", PANEL_X + 12, y); y += 14

        if sel_dr["state"] == "LAUNCHED":
            assigned = [p for p in self.grid if p[2] == self.sel]
            scanned  = [p for p in assigned if p[3]]
            pct = (len(scanned) / len(assigned) * 100) if assigned else 0
            d.drawText(f"Patrol: {len(scanned)}/{len(assigned)} ({pct:.0f}%)",
                       PANEL_X + 12, y); y += 14
            if sel_dr["target_wp"]:
                d.drawText(f"WP    : {sel_dr['target_wp'][0]:.0f}, "
                           f"{sel_dr['target_wp'][1]:.0f}", PANEL_X + 12, y); y += 14
        else:
            y += 28

        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, y, DISP_W - 4, y); y += 8

        # ── YOLO detection status ────────────────────────────────────
        d.setColor(C_TEXT)
        d.drawText("YOLO STATUS", PANEL_X + 12, y); y += 16

        if self.yolo_fire:
            d.setColor(C_TEXT_FIRE)
            d.drawText("FIRE   DETECTED", PANEL_X + 12, y)
        else:
            d.setColor(C_TEXT_DIM)
            d.drawText("Fire: ---", PANEL_X + 12, y)
        y += 13

        if self.yolo_smoke:
            d.setColor(C_TEXT_WARN)
            d.drawText("SMOKE  DETECTED", PANEL_X + 12, y)
        else:
            d.setColor(C_TEXT_DIM)
            d.drawText("Smoke: ---", PANEL_X + 12, y)
        y += 13

        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, y, DISP_W - 4, y); y += 8

        # ── Alert log ────────────────────────────────────────────────
        d.setColor(C_TEXT)
        d.drawText("ALERTS", PANEL_X + 12, y); y += 16

        if self.alert_log:
            for (t, msg, color) in reversed(self.alert_log[-3:]):
                d.setColor(color)
                # Clip the message to panel width
                max_chars = (PANEL_W - 20) // 6
                d.drawText(msg[:max_chars], PANEL_X + 12, y); y += 13
        else:
            d.setColor(C_TEXT_DIM)
            d.drawText("No alerts", PANEL_X + 12, y); y += 13

        # Active fire flash banner
        if self.alert_flash > 0 and (self.alert_flash % 6) < 3:
            d.setColor(C_ALERT_BG)
            d.fillRectangle(PANEL_X + 4, y, PANEL_W - 8, 20)
            d.setColor(C_FIRE_ICON)
            d.drawText("!! FIRE ALERT !!", PANEL_X + 12, y + 4)
            y += 22

        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, y, DISP_W - 4, y); y += 8

        # ── Controls ────────────────────────────────────────────────
        d.setColor(C_TEXT)
        d.drawText("CONTROLS", PANEL_X + 12, y); y += 16
        d.setColor(C_TEXT_DIM)
        d.drawText("1-9,TAB Select", PANEL_X + 12, y); y += 13
        d.drawText("SPACE   Launch selected", PANEL_X + 12, y); y += 13
        d.drawText("D       Shoot Down (Kill)", PANEL_X + 12, y); y += 16

        d.setColor(C_PANEL_BORDER)
        d.drawLine(PANEL_X + 4, y, DISP_W - 4, y); y += 8

        # ── Camera feed ─────────────────────────────────────────────
        d.setColor(C_TEXT)
        d.drawText("CAMERA FEED", PANEL_X + 12, y); y += 16
        d.setColor(C_TEXT_DIM)
        d.drawText(f"Source: {self.drones[self.sel]['name']}", PANEL_X + 12, y)
        y += 16

        self._draw_camera(y)

    def _draw_camera(self, y):
        d = self.display
        cam_w = PANEL_W - 20
        cam_h = int(cam_w * 0.75)

        d.setColor(C_PANEL_BORDER)
        d.drawRectangle(PANEL_X + 9, y - 1, cam_w + 2, cam_h + 2)

        loaded = False
        if self.tick % CAM_LOAD_EVERY == 0:
            try:
                # Prefer annotated frame from YOLO if it exists and is fresh
                feed_file = CAM_FEED_FILE
                annotated_file = os.path.join(CAM_FEED_DIR, "annotated.jpg")
                if os.path.exists(annotated_file):
                    try:
                        mtime_a = os.path.getmtime(annotated_file)
                        mtime_f = os.path.getmtime(CAM_FEED_FILE) if os.path.exists(CAM_FEED_FILE) else 0
                        # If annotated is not significantly older than raw feed, use it
                        if mtime_a >= mtime_f - 0.5:
                            feed_file = annotated_file
                    except Exception:
                        pass

                if (os.path.exists(feed_file) and
                        os.path.getsize(feed_file) > 1000):
                    if self.cam_ir is not None:
                        try:
                            d.imageDelete(self.cam_ir)
                        except Exception:
                            pass
                        self.cam_ir = None
                    self.cam_ir = d.imageLoad(feed_file)
            except Exception:
                pass

        if self.cam_ir is not None:
            try:
                d.imagePaste(self.cam_ir, PANEL_X + 10, y, False)
                loaded = True
            except Exception:
                self.cam_ir = None

        if not loaded:
            d.setColor(0x0a0a0a)
            d.fillRectangle(PANEL_X + 10, y, cam_w, cam_h)
            d.setColor(C_TEXT_DIM)
            d.drawText("NO SIGNAL", PANEL_X + cam_w // 2 - 20, y + cam_h // 2 - 4)

    # ── Full redraw ───────────────────────────────────────────────

    def redraw(self):
        self.draw_bg()
        self.draw_features()
        self.draw_patrol_grid()
        self.draw_incidents()
        self.draw_drones()
        self.draw_panel()

    # ── Main loop ─────────────────────────────────────────────────

    def run(self):
        print("[GCS] " + "=" * 54)
        print("[GCS]  STARLING FIRE PATROL GCS v3.0")
        print("[GCS]  1-9 Select | SPACE Launch | D Shoot Down")
        print("[GCS]  TAB Cycle camera | Simulation auto-runs")
        print("[GCS] " + "=" * 54)

        for _ in range(5):
            self.sv.step(self.ts)

        while self.sv.step(self.ts) != -1:
            self.tick += 1

            self.handle_input()
            self.read_drones()
            self.check_crashes()

            if self.fleet_changed:
                airborne = [i for i, d in enumerate(self.drones)
                            if d["state"] == "LAUNCHED"]
                self.partition_grid(airborne)
                self.fleet_changed = False

            self.update_waypoints()
            self.update_simulation()    # ← new simulation tick
            self.sync_commands()

            if self.tick % REDRAW_EVERY == 0:
                self.redraw()


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

def main():
    try:
        gcs = GCS()
        gcs.run()
    except Exception as e:
        print(f"[GCS] FATAL: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
