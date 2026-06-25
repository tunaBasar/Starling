"""
Lake & Terrain Generator — Webots Supervisor Controller
========================================================
Generates a brand-new terrain using Perlin noise, carves a natural lake
basin at the center, places a water surface, adjusts the forest to match
the new terrain, and repositions drones.

Usage:
  1. Open Starling.wbt in Webots
  2. Make sure Forest_Supervisor has controller = "forest_generator"
  3. Run the simulation
  4. Wait for "[LakeGen] DONE!" in the console
  5. Save the world file (Ctrl+Shift+S)
  6. Set Forest_Supervisor controller to "<none>"
"""

import sys
import traceback
import math
import random

try:
    from controller import Supervisor
except ImportError as e:
    print(f"[LakeGen] FATAL: Cannot import Supervisor: {e}")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

# --- Terrain geometry ---
TERRAIN_SIZE_X = 400.0       # East-West extent (meters)
TERRAIN_SIZE_Y = 400.0       # North-South extent (meters)
GRID_X_DIM     = 80          # ElevationGrid xDimension
GRID_Y_DIM     = 80          # ElevationGrid yDimension

# --- Perlin noise ---
NOISE_SEED        = 1
NOISE_OCTAVES     = 4
NOISE_PERSISTENCE = 0.48
NOISE_LACUNARITY  = 2.1
NOISE_BASE_FREQ   = 0.008    # Lower → broader hills

# --- Height mapping ---
HEIGHT_MIN   = 3.0            # Terrain floor (meters)
HEIGHT_MAX   = 28.0           # Terrain ceiling (meters)
HEIGHT_BASE  = (HEIGHT_MIN + HEIGHT_MAX) / 2.0   # 15.5
HEIGHT_AMP   = (HEIGHT_MAX - HEIGHT_MIN) / 2.0   # 12.5
EDGE_MARGIN  = 50.0           # Fade amplitude near terrain edges

# --- Lake ---
LAKE_CENTER_X        = 0.0
LAKE_CENTER_Y        = 0.0
LAKE_RADIUS          = 42.0   # Core radius of the carved basin
LAKE_SHORE_BLEND     = 20.0   # Width of the shore transition zone
LAKE_BASIN_DEPTH     = 8.0    # Depth of basin below the rim
LAKE_WATER_BELOW_RIM = 1.0    # Water surface sits this far below the rim
WATER_DISC_SEGMENTS  = 64     # Polygon resolution for the water disc

# --- Forest ---
TREE_LAKE_BUFFER  = 3.0       # Extra buffer beyond lake radius for tree removal


# ═══════════════════════════════════════════════════════════════════
#  PERLIN NOISE 2D
# ═══════════════════════════════════════════════════════════════════

class PerlinNoise2D:
    """Classic 2D Perlin noise with multi-octave (fBm) support."""

    def __init__(self, seed=1):
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = p + p        # doubled for index wrapping

    @staticmethod
    def _fade(t):
        """Ken Perlin's improved 5th-order smoothstep."""
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    @staticmethod
    def _lerp(a, b, t):
        return a + t * (b - a)

    def _grad(self, hash_val, x, y):
        """Dot product of pseudo-random gradient with distance vector."""
        h = hash_val & 3
        if h == 0:
            return  x + y
        elif h == 1:
            return -x + y
        elif h == 2:
            return  x - y
        else:
            return -x - y

    def noise(self, x, y):
        """Single-octave 2D Perlin noise.  Returns ≈ [-1, 1]."""
        xi = int(math.floor(x)) & 255
        yi = int(math.floor(y)) & 255
        xf = x - math.floor(x)
        yf = y - math.floor(y)

        u = self._fade(xf)
        v = self._fade(yf)

        aa = self.perm[self.perm[xi]     + yi]
        ab = self.perm[self.perm[xi]     + yi + 1]
        ba = self.perm[self.perm[xi + 1] + yi]
        bb = self.perm[self.perm[xi + 1] + yi + 1]

        x1 = self._lerp(self._grad(aa, xf,       yf),
                         self._grad(ba, xf - 1.0, yf),       u)
        x2 = self._lerp(self._grad(ab, xf,       yf - 1.0),
                         self._grad(bb, xf - 1.0, yf - 1.0), u)
        return self._lerp(x1, x2, v)

    def octave_noise(self, x, y, octaves=3, persistence=0.5, lacunarity=2.0):
        """Multi-octave fractal Brownian motion.  Returns ≈ [-1, 1]."""
        total     = 0.0
        amplitude = 1.0
        frequency = 1.0
        max_amp   = 0.0

        for _ in range(octaves):
            total   += self.noise(x * frequency, y * frequency) * amplitude
            max_amp += amplitude
            amplitude *= persistence
            frequency *= lacunarity

        return total / max_amp


# ═══════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def smoothstep(t):
    """Hermite smoothstep:  3t² − 2t³  (clamped to [0,1])."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def edge_falloff(wx, wy):
    """
    Returns 1.0 at terrain center, fading to 0.3 near the edges.
    Prevents abrupt terrain cliffs at the boundaries.
    """
    half_x = TERRAIN_SIZE_X / 2.0
    half_y = TERRAIN_SIZE_Y / 2.0
    fx = 1.0
    fy = 1.0
    if abs(wx) > half_x - EDGE_MARGIN:
        fx = max(0.0, (half_x - abs(wx)) / EDGE_MARGIN)
    if abs(wy) > half_y - EDGE_MARGIN:
        fy = max(0.0, (half_y - abs(wy)) / EDGE_MARGIN)
    blend = smoothstep(fx) * smoothstep(fy)
    return 0.3 + 0.7 * blend


def get_terrain_height(wx, wy, heights):
    """Bilinear interpolation of terrain height at any world (x, y)."""
    x_spacing = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_spacing = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)

    gx = (wx + TERRAIN_SIZE_X / 2.0) / x_spacing
    gy = (wy + TERRAIN_SIZE_Y / 2.0) / y_spacing

    gx = max(0.0, min(GRID_X_DIM - 1.001, gx))
    gy = max(0.0, min(GRID_Y_DIM - 1.001, gy))

    ix  = int(gx)
    iy  = int(gy)
    fx  = gx - ix
    fy  = gy - iy
    ix1 = min(ix + 1, GRID_X_DIM - 1)
    iy1 = min(iy + 1, GRID_Y_DIM - 1)

    h00 = heights[iy  * GRID_X_DIM + ix ]
    h10 = heights[iy  * GRID_X_DIM + ix1]
    h01 = heights[iy1 * GRID_X_DIM + ix ]
    h11 = heights[iy1 * GRID_X_DIM + ix1]

    h0 = h00 + fx * (h10 - h00)
    h1 = h01 + fx * (h11 - h01)
    return h0 + fy * (h1 - h0)


# ═══════════════════════════════════════════════════════════════════
#  STEP 1 — GENERATE TERRAIN
# ═══════════════════════════════════════════════════════════════════

def generate_terrain():
    """Generate the full height array using multi-octave Perlin noise."""
    perlin    = PerlinNoise2D(seed=NOISE_SEED)
    x_spacing = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_spacing = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)

    heights = []
    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx = ix * x_spacing - TERRAIN_SIZE_X / 2.0
            wy = iy * y_spacing - TERRAIN_SIZE_Y / 2.0

            noise_val = perlin.octave_noise(
                wx * NOISE_BASE_FREQ,
                wy * NOISE_BASE_FREQ,
                octaves=NOISE_OCTAVES,
                persistence=NOISE_PERSISTENCE,
                lacunarity=NOISE_LACUNARITY,
            )

            falloff = edge_falloff(wx, wy)
            h = HEIGHT_BASE + noise_val * HEIGHT_AMP * falloff
            h = max(HEIGHT_MIN, min(HEIGHT_MAX, h))
            heights.append(h)

    print(f"[LakeGen] Generated {len(heights)} terrain heights")
    print(f"[LakeGen] Height range: {min(heights):.2f}m – {max(heights):.2f}m")
    return heights


# ═══════════════════════════════════════════════════════════════════
#  STEP 2 — CARVE LAKE BASIN
# ═══════════════════════════════════════════════════════════════════

def carve_basin(heights):
    """
    Carve a smooth bowl-shaped depression for the lake.
    Returns the rim height (average terrain height at the lake perimeter).
    """
    x_spacing = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_spacing = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)

    # ── Pass 1: measure the rim (average height at the lake perimeter) ──
    rim_samples = []
    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx = ix * x_spacing - TERRAIN_SIZE_X / 2.0
            wy = iy * y_spacing - TERRAIN_SIZE_Y / 2.0
            dist = math.sqrt((wx - LAKE_CENTER_X) ** 2 +
                             (wy - LAKE_CENTER_Y) ** 2)
            if LAKE_RADIUS - 5.0 <= dist <= LAKE_RADIUS + 5.0:
                rim_samples.append(heights[iy * GRID_X_DIM + ix])

    rim_height  = (sum(rim_samples) / len(rim_samples)) if rim_samples else HEIGHT_BASE
    basin_floor = rim_height - LAKE_BASIN_DEPTH

    print(f"[LakeGen] Rim height (avg): {rim_height:.2f}m")
    print(f"[LakeGen] Basin floor:      {basin_floor:.2f}m")

    # ── Pass 2: sculpt the basin & shore ──
    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx = ix * x_spacing - TERRAIN_SIZE_X / 2.0
            wy = iy * y_spacing - TERRAIN_SIZE_Y / 2.0
            dist = math.sqrt((wx - LAKE_CENTER_X) ** 2 +
                             (wy - LAKE_CENTER_Y) ** 2)
            idx      = iy * GRID_X_DIM + ix
            original = heights[idx]

            if dist <= LAKE_RADIUS:
                # Inside the lake → smooth bowl
                t = dist / LAKE_RADIUS                       # 0 at center, 1 at edge
                bowl_factor = 1.0 - math.cos(t * math.pi / 2.0) ** 0.6
                bowl_height = basin_floor + (rim_height - basin_floor) * bowl_factor

                # Subtle angular irregularity for a natural look
                angle = math.atan2(wy - LAKE_CENTER_Y, wx - LAKE_CENTER_X)
                noise = (0.40 * math.sin(angle *  5.0 + 1.2) +
                         0.25 * math.sin(angle * 11.0 + 3.4) +
                         0.15 * math.sin(angle * 17.0 + 5.6))
                bowl_height += noise * (1.0 - t) * 0.5      # stronger near centre

                # Only carve down — never raise terrain
                heights[idx] = min(original, bowl_height)

            elif dist <= LAKE_RADIUS + LAKE_SHORE_BLEND:
                # Shore transition zone → smooth blend from rim to original
                t       = (dist - LAKE_RADIUS) / LAKE_SHORE_BLEND
                blended = rim_height + (original - rim_height) * smoothstep(t)
                heights[idx] = max(blended, rim_height - 0.5)

    print(f"[LakeGen] Basin carved. New height range: "
          f"{min(heights):.2f}m – {max(heights):.2f}m")
    return rim_height


# ═══════════════════════════════════════════════════════════════════
#  STEP 5 — WATER GEOMETRY
# ═══════════════════════════════════════════════════════════════════

def build_water_geometry():
    """
    Build an irregular circular water disc as IndexedFaceSet data.
    Returns (coord_str, coord_index_str) for use in VRML.
    """
    lake_r = LAKE_RADIUS - 2.0              # slightly inside the carved basin

    # Centre vertex
    points = [f"{LAKE_CENTER_X:.2f} {LAKE_CENTER_Y:.2f} 0"]

    # Perimeter vertices with organic edge perturbation
    for i in range(WATER_DISC_SEGMENTS):
        angle = 2.0 * math.pi * i / WATER_DISC_SEGMENTS
        wobble = (1.0
                  + 0.055 * math.sin(angle *  3.0 + 0.5)
                  + 0.035 * math.sin(angle *  7.0 + 1.3)
                  + 0.025 * math.sin(angle * 13.0 + 2.7)
                  + 0.015 * math.sin(angle * 19.0 + 4.1))
        r  = lake_r * wobble
        px = LAKE_CENTER_X + r * math.cos(angle)
        py = LAKE_CENTER_Y + r * math.sin(angle)
        points.append(f"{px:.2f} {py:.2f} 0")

    coord_str = ", ".join(points)

    # Triangle-fan indices (centre → each pair of adjacent perimeter verts)
    indices = []
    for i in range(WATER_DISC_SEGMENTS):
        v1 = i + 1
        v2 = (i + 1) % WATER_DISC_SEGMENTS + 1
        indices.append(f"0 {v1} {v2} -1")

    coord_index_str = ", ".join(indices)
    return coord_str, coord_index_str





# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print("[LakeGen] " + "=" * 56)
    print("[LakeGen]  Lake & Terrain Generator")
    print(f"[LakeGen]  Terrain : {TERRAIN_SIZE_X:.0f} × {TERRAIN_SIZE_Y:.0f} m   "
          f"Grid : {GRID_X_DIM} × {GRID_Y_DIM}")
    print(f"[LakeGen]  Lake    : R={LAKE_RADIUS:.0f} m  at ({LAKE_CENTER_X}, {LAKE_CENTER_Y})")
    print("[LakeGen] " + "=" * 56)

    supervisor = Supervisor()
    timestep   = int(supervisor.getBasicTimeStep())

    # Let the world fully initialise
    for _ in range(5):
        supervisor.step(timestep)

    # ─────────────────────────────────────────────────────────────
    #  STEP 1 — Generate Perlin-noise terrain
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 1/7: Generating terrain heights ──")
    heights = generate_terrain()

    # ─────────────────────────────────────────────────────────────
    #  STEP 2 — Carve lake basin
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 2/7: Carving lake basin ──")
    rim_height  = carve_basin(heights)
    water_level = rim_height - LAKE_WATER_BELOW_RIM
    print(f"[LakeGen] Water surface level: {water_level:.2f} m")

    # ─────────────────────────────────────────────────────────────
    #  STEP 3 — Remove old UnevenTerrain
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 3/7: Removing old terrain ──")
    terrain_node = supervisor.getFromDef("TERRAIN")
    if terrain_node is not None:
        terrain_node.remove()
        supervisor.step(timestep)
        print("[LakeGen] Old UnevenTerrain removed.")
    else:
        print("[LakeGen] WARNING: DEF TERRAIN not found — skipping removal.")

    root_children = supervisor.getRoot().getField("children")

    # ─────────────────────────────────────────────────────────────
    #  STEP 4 — Create new ElevationGrid terrain
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 4/7: Building new terrain ──")
    x_spacing   = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_spacing   = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)
    heights_str = ", ".join(f"{h:.4f}" for h in heights)

    # Primary attempt — Grass PROTO appearance
    terrain_vrml = (
        f'DEF TERRAIN Pose {{ '
        f'translation {-TERRAIN_SIZE_X / 2.0:.1f} {-TERRAIN_SIZE_Y / 2.0:.1f} 0 '
        f'children [ Shape {{ '
        f'appearance Grass {{ textureTransform TextureTransform {{ scale 50 50 }} }} '
        f'geometry ElevationGrid {{ '
        f'xDimension {GRID_X_DIM} '
        f'yDimension {GRID_Y_DIM} '
        f'xSpacing {x_spacing:.10f} '
        f'ySpacing {y_spacing:.10f} '
        f'height [{heights_str}] '
        f'}} }} ] }}'
    )

    terrain_ok = False
    try:
        root_children.importMFNodeFromString(-1, terrain_vrml)
        print(f"[LakeGen] New terrain placed  (Grass appearance, "
              f"{len(heights_str)} chars)")
        terrain_ok = True
    except Exception as e:
        print(f"[LakeGen] Grass import failed: {e}")
        print("[LakeGen] Trying plain-material fallback...")

    if not terrain_ok:
        terrain_vrml_fb = (
            f'DEF TERRAIN Pose {{ '
            f'translation {-TERRAIN_SIZE_X / 2.0:.1f} {-TERRAIN_SIZE_Y / 2.0:.1f} 0 '
            f'children [ Shape {{ '
            f'appearance Appearance {{ material Material {{ '
            f'diffuseColor 0.22 0.50 0.13 }} }} '
            f'geometry ElevationGrid {{ '
            f'xDimension {GRID_X_DIM} '
            f'yDimension {GRID_Y_DIM} '
            f'xSpacing {x_spacing:.10f} '
            f'ySpacing {y_spacing:.10f} '
            f'height [{heights_str}] '
            f'}} }} ] }}'
        )
        try:
            root_children.importMFNodeFromString(-1, terrain_vrml_fb)
            print("[LakeGen] Fallback terrain placed (plain green material).")
            terrain_ok = True
        except Exception as e2:
            print(f"[LakeGen] FATAL — cannot create terrain: {e2}")
            while supervisor.step(timestep) != -1:
                pass
            return

    supervisor.step(timestep)

    # ─────────────────────────────────────────────────────────────
    #  STEP 5 — Place water surface
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 5/7: Placing water surface ──")
    coord_str, ci_str = build_water_geometry()

    # Layer A — dark lakebed just beneath the water
    bed_z = water_level - 0.08
    bed_vrml = (
        f'DEF LAKEBED Pose {{ translation 0 0 {bed_z:.3f} '
        f'children [ Shape {{ '
        f'appearance Appearance {{ material Material {{ '
        f'diffuseColor 0.015 0.04 0.06 }} }} '
        f'geometry IndexedFaceSet {{ '
        f'coord Coordinate {{ point [{coord_str}] }} '
        f'coordIndex [{ci_str}] '
        f'}} }} ] }}'
    )
    try:
        root_children.importMFNodeFromString(-1, bed_vrml)
        print(f"[LakeGen] Lakebed placed at Z = {bed_z:.2f} m")
    except Exception as e:
        print(f"[LakeGen] ERROR placing lakebed: {e}")

    # Layer B — semi-transparent water
    water_vrml = (
        f'DEF LAKE_WATER Pose {{ translation 0 0 {water_level:.3f} '
        f'children [ Shape {{ '
        f'appearance Appearance {{ material Material {{ '
        f'diffuseColor 0.04 0.22 0.55 '
        f'transparency 0.35 '
        f'specularColor 0.6 0.6 0.6 '
        f'shininess 0.9 '
        f'}} }} '
        f'geometry IndexedFaceSet {{ '
        f'coord Coordinate {{ point [{coord_str}] }} '
        f'coordIndex [{ci_str}] '
        f'}} }} ] }}'
    )
    try:
        root_children.importMFNodeFromString(-1, water_vrml)
        print(f"[LakeGen] Water surface placed at Z = {water_level:.2f} m")
    except Exception as e:
        print(f"[LakeGen] ERROR placing water: {e}")

    supervisor.step(timestep)

    # ─────────────────────────────────────────────────────────────
    #  STEP 6 — Update / prune existing trees
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 6/7: Updating forest ──")

    num_children = root_children.getCount()
    pine_remove  = []       # nodes to delete (inside lake)
    pine_update  = []       # nodes to reposition (outside lake)

    for i in range(num_children):
        try:
            node = root_children.getMFNode(i)
            if node is None:
                continue
            if node.getTypeName() != "Pine":
                continue
            tf = node.getField("translation")
            if tf is None:
                continue
            pos = tf.getSFVec3f()
            dist = math.sqrt((pos[0] - LAKE_CENTER_X) ** 2 +
                             (pos[1] - LAKE_CENTER_Y) ** 2)
            if dist < LAKE_RADIUS + TREE_LAKE_BUFFER:
                pine_remove.append(node)
            else:
                pine_update.append((node, pos[0], pos[1]))
        except Exception:
            continue

    print(f"[LakeGen] Trees in lake area (removing): {len(pine_remove)}")
    print(f"[LakeGen] Trees to reposition:           {len(pine_update)}")

    # Remove lake trees
    removed_count = 0
    for node in pine_remove:
        try:
            node.remove()
            removed_count += 1
        except Exception:
            pass
    print(f"[LakeGen] Removed {removed_count} trees.")
    supervisor.step(timestep)

    # Update remaining tree heights
    updated_count = 0
    for node, wx, wy in pine_update:
        try:
            new_z = get_terrain_height(wx, wy, heights)
            node.getField("translation").setSFVec3f([wx, wy, new_z])
            updated_count += 1
        except Exception:
            pass
    print(f"[LakeGen] Repositioned {updated_count} trees to new terrain.")
    supervisor.step(timestep)



    # ─────────────────────────────────────────────────────────────
    #  STEP 7 — Reposition drones
    # ─────────────────────────────────────────────────────────────
    print("\n[LakeGen] ── Step 7/7: Repositioning drones ──")
    drone_slots = [
        ("Starling_1", -25.0, -150.0),
        ("Starling_2", -15.0, -150.0),
        ("Starling_3",  -5.0, -150.0),
        ("Starling_4",   5.0, -150.0),
        ("Starling_5",  15.0, -150.0),
        ("Starling_6",  25.0, -150.0),
    ]
    for def_name, sx, sy in drone_slots:
        drone = supervisor.getFromDef(def_name)
        if drone is None:
            print(f"[LakeGen] WARNING: {def_name} not found")
            continue
        tz = get_terrain_height(sx, sy, heights) + 0.5
        try:
            drone.getField("translation").setSFVec3f([sx, sy, tz])
            drone.getField("rotation").setSFRotation([0, 0, 1, 0])
            print(f"[LakeGen] {def_name} → ({sx:.0f}, {sy:.0f}, {tz:.2f})")
        except Exception as e:
            print(f"[LakeGen] ERROR on {def_name}: {e}")

    supervisor.step(timestep)

    # ─────────────────────────────────────────────────────────────
    #  DONE
    # ─────────────────────────────────────────────────────────────
    print()
    print("[LakeGen] " + "=" * 56)
    print("[LakeGen]  ✓  TERRAIN GENERATION COMPLETE")
    print(f"[LakeGen]  ✓  Terrain : {TERRAIN_SIZE_X:.0f} × {TERRAIN_SIZE_Y:.0f} m")
    print(f"[LakeGen]  ✓  Lake    : R = {LAKE_RADIUS:.0f} m, "
          f"water at Z = {water_level:.2f} m")
    print(f"[LakeGen]  ✓  Trees   : {removed_count} removed  |  "
          f"{updated_count} repositioned")
    print("[LakeGen]")
    print("[LakeGen]  ► SAVE the world NOW  (Ctrl + Shift + S)")
    print("[LakeGen]  ► Then set Forest_Supervisor controller → \"<none>\"")
    print("[LakeGen] " + "=" * 56)

    # Keep the controller alive so the user can inspect & save
    while supervisor.step(timestep) != -1:
        pass


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[LakeGen] FATAL ERROR: {e}")
        traceback.print_exc()
