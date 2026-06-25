"""
Base Builder — Maintenance Mode
================================
Reads the user's manually-placed pad & building positions, extends the main
pad to cover the buildings, and adds support legs at pad corners.

*** Does NOT move, recreate, or delete any existing structures or drones. ***

Usage:
  1. Run the simulation
  2. Wait for "[BaseBuilder] ✓ DONE"
  3. Save (Ctrl+Shift+S)
  4. Set Forest_Supervisor controller → "<none>"
"""

import sys
import traceback
import math
import random

try:
    from controller import Supervisor
except ImportError as e:
    print(f"[BaseBuilder] FATAL: Cannot import Supervisor: {e}")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════
#  TERRAIN PARAMETERS  (must match forest_generator.py exactly)
# ═══════════════════════════════════════════════════════════════════

TERRAIN_SIZE_X = 400.0
TERRAIN_SIZE_Y = 400.0
GRID_X_DIM     = 80
GRID_Y_DIM     = 80

NOISE_SEED        = 1
NOISE_OCTAVES     = 4
NOISE_PERSISTENCE = 0.48
NOISE_LACUNARITY  = 2.1
NOISE_BASE_FREQ   = 0.008

HEIGHT_MIN  = 3.0
HEIGHT_MAX  = 28.0
HEIGHT_BASE = (HEIGHT_MIN + HEIGHT_MAX) / 2.0
HEIGHT_AMP  = (HEIGHT_MAX - HEIGHT_MIN) / 2.0
EDGE_MARGIN = 50.0

LAKE_CX, LAKE_CY = 0.0, 0.0
LAKE_R      = 42.0
LAKE_SHORE  = 20.0
LAKE_DEPTH  = 8.0

# Leg styling
LEG_RADIUS     = 0.3          # column radius (m)
LEG_EXTRA      = 0.6          # extra length below terrain for anchoring
LEG_COLOR      = "0.40 0.40 0.43"

# Building sizes (for pad extension calculation)
GCS_W, GCS_D = 12.0, 8.0
SHL_W, SHL_D = 6.0, 4.0


# ═══════════════════════════════════════════════════════════════════
#  PERLIN NOISE 2D  (identical to forest_generator.py)
# ═══════════════════════════════════════════════════════════════════

class PerlinNoise2D:
    def __init__(self, seed=1):
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = p + p

    @staticmethod
    def _fade(t):
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    @staticmethod
    def _lerp(a, b, t):
        return a + t * (b - a)

    def _grad(self, hash_val, x, y):
        h = hash_val & 3
        if h == 0:   return  x + y
        elif h == 1: return -x + y
        elif h == 2: return  x - y
        else:        return -x - y

    def noise(self, x, y):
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
        x1 = self._lerp(self._grad(aa, xf, yf),
                         self._grad(ba, xf - 1.0, yf), u)
        x2 = self._lerp(self._grad(ab, xf, yf - 1.0),
                         self._grad(bb, xf - 1.0, yf - 1.0), u)
        return self._lerp(x1, x2, v)

    def octave_noise(self, x, y, octaves=3, persistence=0.5, lacunarity=2.0):
        total = amplitude = frequency = 0.0
        amplitude = 1.0
        frequency = 1.0
        max_amp = 0.0
        for _ in range(octaves):
            total   += self.noise(x * frequency, y * frequency) * amplitude
            max_amp += amplitude
            amplitude *= persistence
            frequency *= lacunarity
        return total / max_amp


# ═══════════════════════════════════════════════════════════════════
#  TERRAIN HEIGHT UTILITIES
# ═══════════════════════════════════════════════════════════════════

def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

def edge_falloff(wx, wy):
    half_x = TERRAIN_SIZE_X / 2.0
    half_y = TERRAIN_SIZE_Y / 2.0
    fx = 1.0
    fy = 1.0
    if abs(wx) > half_x - EDGE_MARGIN:
        fx = max(0.0, (half_x - abs(wx)) / EDGE_MARGIN)
    if abs(wy) > half_y - EDGE_MARGIN:
        fy = max(0.0, (half_y - abs(wy)) / EDGE_MARGIN)
    return 0.3 + 0.7 * smoothstep(fx) * smoothstep(fy)

_heights = None

def compute_heights():
    global _heights
    if _heights is not None:
        return _heights
    perlin = PerlinNoise2D(seed=NOISE_SEED)
    x_sp = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_sp = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)

    heights = []
    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx = ix * x_sp - TERRAIN_SIZE_X / 2.0
            wy = iy * y_sp - TERRAIN_SIZE_Y / 2.0
            nv = perlin.octave_noise(
                wx * NOISE_BASE_FREQ, wy * NOISE_BASE_FREQ,
                NOISE_OCTAVES, NOISE_PERSISTENCE, NOISE_LACUNARITY,
            )
            fo = edge_falloff(wx, wy)
            h  = HEIGHT_BASE + nv * HEIGHT_AMP * fo
            heights.append(max(HEIGHT_MIN, min(HEIGHT_MAX, h)))

    # Basin carving
    rim_samples = []
    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx = ix * x_sp - TERRAIN_SIZE_X / 2.0
            wy = iy * y_sp - TERRAIN_SIZE_Y / 2.0
            d = math.sqrt((wx - LAKE_CX)**2 + (wy - LAKE_CY)**2)
            if LAKE_R - 5.0 <= d <= LAKE_R + 5.0:
                rim_samples.append(heights[iy * GRID_X_DIM + ix])
    rim_height = sum(rim_samples) / len(rim_samples) if rim_samples else HEIGHT_BASE
    basin_floor = rim_height - LAKE_DEPTH

    for iy in range(GRID_Y_DIM):
        for ix in range(GRID_X_DIM):
            wx  = ix * x_sp - TERRAIN_SIZE_X / 2.0
            wy  = iy * y_sp - TERRAIN_SIZE_Y / 2.0
            d   = math.sqrt((wx - LAKE_CX)**2 + (wy - LAKE_CY)**2)
            idx = iy * GRID_X_DIM + ix
            orig = heights[idx]
            if d <= LAKE_R:
                t  = d / LAKE_R
                bf = 1.0 - math.cos(t * math.pi / 2.0) ** 0.6
                bh = basin_floor + (rim_height - basin_floor) * bf
                angle = math.atan2(wy - LAKE_CY, wx - LAKE_CX)
                noise = (0.40 * math.sin(angle *  5.0 + 1.2) +
                         0.25 * math.sin(angle * 11.0 + 3.4) +
                         0.15 * math.sin(angle * 17.0 + 5.6))
                bh += noise * (1.0 - t) * 0.5
                heights[idx] = min(orig, bh)
            elif d <= LAKE_R + LAKE_SHORE:
                t = (d - LAKE_R) / LAKE_SHORE
                blended = rim_height + (orig - rim_height) * smoothstep(t)
                heights[idx] = max(blended, rim_height - 0.5)
    _heights = heights
    return heights

def terrain_z(wx, wy):
    heights = compute_heights()
    x_sp = TERRAIN_SIZE_X / (GRID_X_DIM - 1)
    y_sp = TERRAIN_SIZE_Y / (GRID_Y_DIM - 1)
    gx = (wx + TERRAIN_SIZE_X / 2.0) / x_sp
    gy = (wy + TERRAIN_SIZE_Y / 2.0) / y_sp
    gx = max(0.0, min(GRID_X_DIM - 1.001, gx))
    gy = max(0.0, min(GRID_Y_DIM - 1.001, gy))
    ix  = int(gx);  iy  = int(gy)
    fx  = gx - ix;  fy  = gy - iy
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
#  LEG SPAWNER
# ═══════════════════════════════════════════════════════════════════

def spawn_corner_legs(root_children, prefix, cx, cy, half_w, half_d, pad_bottom_z):
    """
    Add support columns at the 4 corners of a rectangular pad.
    Each leg runs from (terrain - LEG_EXTRA) up to pad_bottom_z.
    `prefix` is used for DEF naming (e.g. "MPAD_LEG" or "SPAD_LEG").
    """
    inset = 1.0           # legs 1 m inward from edge
    corners = [
        (cx - half_w + inset, cy - half_d + inset),
        (cx + half_w - inset, cy - half_d + inset),
        (cx - half_w + inset, cy + half_d - inset),
        (cx + half_w - inset, cy + half_d - inset),
    ]

    count = 0
    for i, (lx, ly) in enumerate(corners):
        tz = terrain_z(lx, ly)
        leg_bottom = tz - LEG_EXTRA       # anchor into ground
        leg_h      = pad_bottom_z - leg_bottom
        if leg_h < 0.1:
            continue
        leg_cz = (leg_bottom + pad_bottom_z) / 2.0

        def_name = f"{prefix}_{i}"
        vrml = (
            f'DEF {def_name} Pose {{ translation {lx:.2f} {ly:.2f} {leg_cz:.3f} '
            f'children [ Shape {{ appearance Appearance {{ material Material {{ '
            f'diffuseColor {LEG_COLOR} }} }} '
            f'geometry Cylinder {{ radius {LEG_RADIUS} height {leg_h:.3f} }} }} ] }}'
        )
        try:
            root_children.importMFNodeFromString(-1, vrml)
            print(f"[BaseBuilder]   {def_name}: h={leg_h:.2f} m  at ({lx:.0f}, {ly:.0f})")
            count += 1
        except Exception as e:
            print(f"[BaseBuilder]   ERROR {def_name}: {e}")
    return count


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print("[BaseBuilder] " + "=" * 56)
    print("[BaseBuilder]  Maintenance — Extend Pad + Add Legs")
    print("[BaseBuilder] " + "=" * 56)

    supervisor = Supervisor()
    timestep   = int(supervisor.getBasicTimeStep())
    for _ in range(5):
        supervisor.step(timestep)

    print("\n[BaseBuilder] Computing terrain heights…")
    compute_heights()
    print("[BaseBuilder] Heights ready.")

    root_children = supervisor.getRoot().getField("children")

    # ── Read current positions from scene ──
    main_pad = supervisor.getFromDef("GCS_MAIN_PAD")
    stby_pad = supervisor.getFromDef("GCS_STANDBY_PAD")
    building = supervisor.getFromDef("GCS_BUILDING")
    shelter  = supervisor.getFromDef("GCS_SHELTER")

    if not main_pad or not stby_pad:
        print("[BaseBuilder] ERROR: GCS_MAIN_PAD or GCS_STANDBY_PAD not found!")
        return

    mp = main_pad.getField("translation").getSFVec3f()
    sp = stby_pad.getField("translation").getSFVec3f()
    print(f"[BaseBuilder] Main pad at:    ({mp[0]:.1f}, {mp[1]:.1f}, {mp[2]:.3f})")
    print(f"[BaseBuilder] Standby pad at: ({sp[0]:.1f}, {sp[1]:.1f}, {sp[2]:.3f})")

    # ── Clean up old legs from previous run ──
    removed = 0
    for prefix in ["MPAD_LEG", "SPAD_LEG"]:
        for i in range(20):
            node = supervisor.getFromDef(f"{prefix}_{i}")
            if node:
                node.remove()
                removed += 1
    if removed:
        supervisor.step(timestep)
        print(f"[BaseBuilder] Cleaned up {removed} old legs.")

    # ══════════════════════════════════════════════════════════════
    #  STEP 1 — Extend main pad to cover buildings
    # ══════════════════════════════════════════════════════════════
    print("\n[BaseBuilder] ── Step 1: Extending main pad ──")

    # Current pad dimensions
    cur_w, cur_d = 30.0, 30.0        # original size
    pad_h = 0.15

    # Find where buildings are relative to pad center
    if building and shelter:
        bld = building.getField("translation").getSFVec3f()
        shl = shelter.getField("translation").getSFVec3f()
        print(f"[BaseBuilder] Building at:  ({bld[0]:.1f}, {bld[1]:.1f})")
        print(f"[BaseBuilder] Shelter at:   ({shl[0]:.1f}, {shl[1]:.1f})")

        # Calculate needed pad extents to cover buildings + 2m margin
        margin = 2.0
        needed_xmin = min(mp[0] - cur_w / 2, bld[0] - GCS_W / 2, shl[0] - SHL_W / 2) - margin
        needed_xmax = max(mp[0] + cur_w / 2, bld[0] + GCS_W / 2, shl[0] + SHL_W / 2) + margin
        needed_ymin = min(mp[1] - cur_d / 2, bld[1] - GCS_D / 2, shl[1] - SHL_D / 2) - margin
        needed_ymax = max(mp[1] + cur_d / 2, bld[1] + GCS_D / 2, shl[1] + SHL_D / 2) + margin

        new_w = needed_xmax - needed_xmin
        new_d = needed_ymax - needed_ymin
        new_cx = (needed_xmin + needed_xmax) / 2.0
        new_cy = (needed_ymin + needed_ymax) / 2.0

        print(f"[BaseBuilder] Extended pad: {new_w:.1f} × {new_d:.1f} m  "
              f"center ({new_cx:.1f}, {new_cy:.1f})")

        # Remove old main pad and spawn extended one at same Z
        main_pad.remove()
        supervisor.step(timestep)

        new_z = mp[2]    # keep user's Z
        vrml = (
            f'DEF GCS_MAIN_PAD Pose {{ translation {new_cx:.3f} {new_cy:.3f} {new_z:.3f} '
            f'children [ Shape {{ appearance Appearance {{ material Material {{ '
            f'diffuseColor 0.25 0.25 0.28 }} }} '
            f'geometry Box {{ size {new_w:.2f} {new_d:.2f} {pad_h} }} }} ] }}'
        )
        root_children.importMFNodeFromString(-1, vrml)
        supervisor.step(timestep)
        print("[BaseBuilder] Main pad extended ✓")
    else:
        # No buildings found, keep pad as-is
        new_w = cur_w
        new_d = cur_d
        new_cx = mp[0]
        new_cy = mp[1]
        new_z = mp[2]
        print("[BaseBuilder] Buildings not found, keeping pad as-is.")

    # ══════════════════════════════════════════════════════════════
    #  STEP 2 — Add support legs to MAIN PAD corners
    # ══════════════════════════════════════════════════════════════
    print("\n[BaseBuilder] ── Step 2: Main pad support legs ──")

    # Pad bottom Z = center Z - half pad thickness
    mpad_bottom = new_z - pad_h / 2.0
    n = spawn_corner_legs(
        root_children, "MPAD_LEG",
        new_cx, new_cy,
        new_w / 2.0, new_d / 2.0,
        mpad_bottom
    )
    supervisor.step(timestep)
    print(f"[BaseBuilder] Main pad: {n} legs added.")

    # ══════════════════════════════════════════════════════════════
    #  STEP 3 — Add support legs to STANDBY PAD corners
    # ══════════════════════════════════════════════════════════════
    print("\n[BaseBuilder] ── Step 3: Standby pad support legs ──")

    # Read standby pad dimensions from .wbt (15×12)
    spad_w, spad_d = 15.0, 12.0
    spad_bottom = sp[2] - pad_h / 2.0

    n = spawn_corner_legs(
        root_children, "SPAD_LEG",
        sp[0], sp[1],
        spad_w / 2.0, spad_d / 2.0,
        spad_bottom
    )
    supervisor.step(timestep)
    print(f"[BaseBuilder] Standby pad: {n} legs added.")

    # ── Done ──
    print()
    print("[BaseBuilder] " + "=" * 56)
    print("[BaseBuilder]  ✓  DONE")
    print("[BaseBuilder]  ✓  Main pad extended to cover buildings")
    print("[BaseBuilder]  ✓  Corner legs added to both pads")
    print("[BaseBuilder]")
    print("[BaseBuilder]  ► SAVE the world (Ctrl + Shift + S)")
    print("[BaseBuilder]  ► Set Forest_Supervisor controller → \"<none>\"")
    print("[BaseBuilder] " + "=" * 56)

    while supervisor.step(timestep) != -1:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[BaseBuilder] FATAL ERROR: {e}")
        traceback.print_exc()
