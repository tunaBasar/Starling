"""
Starling Project — Synthetic Dataset Generator
================================================
Supervisor controller that generates training images for YOLO Nano fine-tuning.

Spawns fire and smoke objects (gray/yellow/orange) at random tree positions,
photographs them from multiple angles, saves JPEGs, then deletes the objects.

Produces:
  - 3000 smoke images  (gray/yellow/orange, varying cluster sizes)
  - 600 fire images    (300 pure fire + 300 fire+smoke in 3 colors)
  - Total: 3600 images saved to <project_root>/images/

Run this by starting the Webots simulation with the DATASET_CAMERA robot active.
"""

import math
import os
import random
import sys
from controller import Supervisor

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)

# Image output
IMAGE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "images")
)

# Photos per spawn event
PHOTOS_PER_SPAWN = 4

# Smoke Dataset targets
TOTAL_SMOKE_IMAGES = 1800
SMOKE_GRAY_RATIO = 0.40
SMOKE_YELLOW_RATIO = 0.30

# Fire dataset targets (Total 1800 for perfect balance)
FIRE_PURE_IMAGES = 600
FIRE_GRAY_IMAGES = 400
FIRE_YELLOW_IMAGES = 400
FIRE_ORANGE_IMAGES = 400

# Smoke cluster sizes per color
CLUSTER_GRAY = (2, 8)       # variable
CLUSTER_YELLOW = (4, 7)     # moderate
CLUSTER_ORANGE = (6, 12)    # lots

# Smoke spawn height above tree base (pine trees are ~8-10m tall)
SMOKE_HEIGHT_MIN = 7.0
SMOKE_HEIGHT_MAX = 12.0

# Camera orbit parameters
CAM_DIST_MIN = 10.0
CAM_DIST_MAX = 25.0
CAM_ELEV_MIN = 40.0   # degrees — mostly overhead so smoke is against terrain
CAM_ELEV_MAX = 88.0

# Map boundaries — terrain is 400×400 centered at origin
MAP_HALF = 190.0   # keep 10m inset from edge

# Smoke object size range
SMOKE_RADIUS_MIN = 0.25
SMOKE_RADIUS_MAX = 0.55

# Fire object size range
FIRE_RADIUS_MIN = 0.30
FIRE_RADIUS_MAX = 0.55

# ---------------------------------------------------------------------------
#  PROTO node string templates
# ---------------------------------------------------------------------------
def smoke_node_str(proto, def_name, x, y, z, name_str, radius):
    return (
        f'DEF {def_name} {proto} {{ '
        f'translation {x:.4f} {y:.4f} {z:.4f} '
        f'scale 3 3 3 '
        f'name "{name_str}" '
        f'smokeRadius {radius:.3f} '
        f'}}'
    )


def fire_node_str(def_name, x, y, z, name_str, radius):
    return (
        f'DEF {def_name} Fire {{ '
        f'translation {x:.4f} {y:.4f} {z:.4f} '
        f'scale 3 3 3 '
        f'name "{name_str}" '
        f'fireRadius {radius:.3f} '
        f'}}'
    )


# ---------------------------------------------------------------------------
#  Map boundary helpers
# ---------------------------------------------------------------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def in_bounds(x, y, margin=MAP_HALF):
    return -margin <= x <= margin and -margin <= y <= margin


def clamp_pos(x, y, margin=MAP_HALF):
    return clamp(x, -margin, margin), clamp(y, -margin, margin)


# ---------------------------------------------------------------------------
#  Camera math
# ---------------------------------------------------------------------------
def look_at_rotation(cam_pos, target_pos):
    """
    Computes the Webots SFRotation for Forest_Supervisor so that dataset_cam
    looks at target_pos perfectly upright.
    Because dataset_cam has an internal rotation in an ENU world:
      Lens = -Y_rob
      Up   = -X_rob
      Right= -Z_rob
    We align -Y_rob with Forward(F), and -X_rob with Up(U_true).
    """
    dx = target_pos[0] - cam_pos[0]
    dy = target_pos[1] - cam_pos[1]
    dz = target_pos[2] - cam_pos[2]

    length_v = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length_v < 1e-6:
        return [0, 0, 1, 0]

    fx = dx / length_v
    fy = dy / length_v
    fz = dz / length_v

    ux, uy, uz = 0.0, 0.0, 1.0

    rx = fy * uz - fz * uy
    ry = fz * ux - fx * uz
    rz = fx * uy - fy * ux

    len_r = math.sqrt(rx*rx + ry*ry + rz*rz)
    if len_r < 1e-6:
        rx, ry, rz = 1.0, 0.0, 0.0
        ux, uy, uz = 0.0, 1.0, 0.0
    else:
        rx /= len_r
        ry /= len_r
        rz /= len_r
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

    r11, r12, r13 = -ux, -fx, -rx
    r21, r22, r23 = -uy, -fy, -ry
    r31, r32, r33 = -uz, -fz, -rz

    trace = r11 + r22 + r33
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (r32 - r23) * s
        qy = (r13 - r31) * s
        qz = (r21 - r12) * s
    else:
        if r11 > r22 and r11 > r33:
            s = 2.0 * math.sqrt(1.0 + r11 - r22 - r33)
            qw = (r32 - r23) / s
            qx = 0.25 * s
            qy = (r12 + r21) / s
            qz = (r13 + r31) / s
        elif r22 > r33:
            s = 2.0 * math.sqrt(1.0 + r22 - r11 - r33)
            qw = (r13 - r31) / s
            qx = (r12 + r21) / s
            qy = 0.25 * s
            qz = (r23 + r32) / s
        else:
            s = 2.0 * math.sqrt(1.0 + r33 - r11 - r22)
            qw = (r21 - r12) / s
            qx = (r13 + r31) / s
            qy = (r23 + r32) / s
            qz = 0.25 * s

    angle = 2.0 * math.acos(max(-1.0, min(1.0, qw)))
    norm = math.sqrt(qx*qx + qy*qy + qz*qz)
    if norm < 1e-6:
        return [0, 0, 1, 0]
    
    return [qx/norm, qy/norm, qz/norm, angle]


def check_target_in_fov(target_pos, cam_pos, cam_rot, fov_x=0.785, fov_y=0.785):
    dx = target_pos[0] - cam_pos[0]
    dy = target_pos[1] - cam_pos[1]
    dz = target_pos[2] - cam_pos[2]
    dist = math.sqrt(dx*dx + dy*dy + dz*dz)
    if dist < 1e-6:
        return True
    dx /= dist
    dy /= dist
    dz /= dist

    ax, ay, az, angle = cam_rot
    s = math.sin(angle / 2.0)
    qw = math.cos(angle / 2.0)
    qx = ax * s
    qy = ay * s
    qz = az * s
    # Camera natively points along -Y of the robot.
    fx = 2.0 * (qw*qz - qx*qy)
    fy = 2.0 * (qx*qx + qz*qz) - 1.0
    fz = -2.0 * (qy*qz + qw*qx)

    dot = fx*dx + fy*dy + fz*dz
    threshold = math.cos(max(fov_x, fov_y) / 2.0)
    return dot >= threshold


def capture_valid_photos(exact_target_pos, count, supervisor, camera, trans_field, rot_field, timestep, save_prefix, start_idx):
    """
    Generates 'count' photos mathematically locked to exact_target_pos.
    Validates FOV mathematically and visually to ensure the target is not occluded.
    """
    w = camera.getWidth()
    h = camera.getHeight()
    cx, cy = w // 2, h // 2
    
    saved = 0
    max_attempts = count * 20
    attempts = 0
    current_idx = start_idx
    
    while saved < count and attempts < max_attempts:
        attempts += 1
        
        # 1. Angle: Strictly 0.0 or 90.0 (Yatay veya Kuşbakışı)
        elev_deg = random.choice([0.0, 90.0])
        elev = math.radians(elev_deg)
        
        # 2. Distance: Enforce 8m - 25m distance to completely eliminate clipping/spawning inside the smoke
        dist = random.uniform(8.0, 25.0)
        azimuth = random.uniform(0, 2 * math.pi)
        
        cam_x = exact_target_pos[0] + dist * math.cos(elev) * math.cos(azimuth)
        cam_y = exact_target_pos[1] + dist * math.cos(elev) * math.sin(azimuth)
        
        # 3. Terrain Altitude Check: Prevent the camera from spawning underground when elev=0
        cam_ground_z = get_terrain_z(supervisor, cam_x, cam_y)
        cam_z_target = exact_target_pos[2] + dist * math.sin(elev)
        cam_z = max(cam_z_target, cam_ground_z + 1.5)
        
        cam_pos = [cam_x, cam_y, cam_z]
        
        # 4. Mathematical Look-At lock (Hard-Target Lock)
        rot = look_at_rotation(cam_pos, exact_target_pos)
        
        # 5. Kayıt Öncesi Doğrulama: Mathematical FOV check
        if not check_target_in_fov(exact_target_pos, cam_pos, rot):
            continue  # Target is not mathematically in FOV pyramid
            
        trans_field.setSFVec3f(cam_pos)
        rot_field.setSFRotation(rot)
        supervisor.step(timestep)
        supervisor.step(timestep)
        
        # 5. Visual validation via Advanced Positive Color Check
        # This guarantees the target is not occluded by trees (which caused "no smoke in images").
        img = camera.getImageArray()
        if not img:
            continue
            
        target_px = 0
        
        # Scan a 80x80 center region
        for x in range(cx - 40, cx + 40):
            for y in range(cy - 40, cy + 40):
                if x < 0 or x >= w or y < 0 or y >= h:
                    continue
                r, g, b = img[x][y][0], img[x][y][1], img[x][y][2]
                
                if "gray" in save_prefix:
                    # Gray smoke is neutral. Avoid green/brown trees and blue sky.
                    if abs(r-g) < 15 and abs(g-b) < 15 and 40 < r < 200:
                        target_px += 1
                elif "yellow" in save_prefix:
                    # Yellow smoke. Trees are green (g>r). Yellow is r~g.
                    if r > 100 and g > 100 and b < 100 and abs(r-g) < 40:
                        target_px += 1
                elif "orange" in save_prefix:
                    # Orange smoke. High red, mid green, low blue.
                    if r > 120 and 40 < g < 120 and b < 80 and r > g + 20:
                        target_px += 1
                elif "fire" in save_prefix:
                    # Bright fire core.
                    if r > 150 and g > 60 and b < 100 and r > g + 30:
                        target_px += 1
                        
        # If we can't see the target's distinctive color, it is occluded by a tree/hill. Reject!
        if target_px < 15:
            continue
            
        # 6. Valid frame!
        fname = os.path.join(IMAGE_DIR, f"{save_prefix}_{current_idx:05d}.jpg")
        camera.saveImage(fname, 90)
        current_idx += 1
        saved += 1
        
        # Optional: Add a slight delay to allow the user to visually confirm the spawn
        for _ in range(2):
            supervisor.step(timestep)
            
    return current_idx


# ---------------------------------------------------------------------------
#  Spawn helpers with error handling
# ---------------------------------------------------------------------------
def safe_import(children_field, node_string, label=""):
    """Import a node string; return True on success, False on failure."""
    try:
        children_field.importMFNodeFromString(-1, node_string)
        return True
    except Exception as e:
        print(f"[DataGen] ⚠ SPAWN FAILED ({label}): {e}")
        print(f"[DataGen]   Node string: {node_string[:120]}...")
        return False


def safe_remove(supervisor, def_name):
    """Remove a node by DEF name; silently skip if not found."""
    try:
        node = supervisor.getFromDef(def_name)
        if node:
            node.remove()
    except Exception:
        pass


def get_terrain_z(supervisor, wx, wy):
    """
    Dynamically read the exact Ground Z elevation from the Webots ElevationGrid 
    for any given world coordinates (wx, wy).
    """
    terrain_node = supervisor.getFromDef("TERRAIN")
    if not terrain_node:
        return 0.0
    
    try:
        children = terrain_node.getField("children")
        shape = children.getMFNode(0)
        geom = shape.getField("geometry").getSFNode()
        
        height_field = geom.getField("height")
        xDim = geom.getField("xDimension").getSFInt32()
        yDim = geom.getField("yDimension").getSFInt32()
        xSpace = geom.getField("xSpacing").getSFFloat()
        ySpace = geom.getField("ySpacing").getSFFloat()
        
        translation = terrain_node.getField("translation").getSFVec3f()
        origin_x, origin_y, origin_z = translation[0], translation[1], translation[2]
        
        gx = (wx - origin_x) / xSpace
        gy = (wy - origin_y) / ySpace
        
        gx0 = int(math.floor(gx))
        gy0 = int(math.floor(gy))
        
        gx0 = max(0, min(xDim - 1, gx0))
        gy0 = max(0, min(yDim - 1, gy0))
        
        gx1 = min(xDim - 1, gx0 + 1)
        gy1 = min(yDim - 1, gy0 + 1)
        
        fx = gx - gx0
        fy = gy - gy0
        
        z00 = height_field.getMFFloat(gy0 * xDim + gx0)
        z10 = height_field.getMFFloat(gy0 * xDim + gx1)
        z01 = height_field.getMFFloat(gy1 * xDim + gx0)
        z11 = height_field.getMFFloat(gy1 * xDim + gx1)
        
        # Bilinear interpolation
        z = z00 * (1 - fx) * (1 - fy) + z10 * fx * (1 - fy) + z01 * (1 - fx) * fy + z11 * fx * fy
        return z + origin_z
    except Exception as e:
        print(f"[DataGen] Warning: Could not read ElevationGrid Z. Defaulting to 0.0. Error: {e}")
        return 0.0


def get_smoke_proto(world_name, z):
    """Determine the correct Smoke PROTO based on world and elevation (tree type)."""
    if "BlackSea" in world_name:
        if z < 15.0:
            return "SmokeYellow"  # Oak/BigSassafras
        return "Smoke"            # Pine
    elif "Mediterranean" in world_name:
        if z < 10.0:
            return "SmokeOrange"  # Oak/BigSassafras
        elif z < 18.0:
            return "SmokeYellow"  # Cypress/Oak
        return "Smoke"            # Pine
    elif "Alpine" in world_name:
        if z < 14.0:
            return "SmokeOrange"  # Oak/BigSassafras
        elif z < 20.0:
            return "SmokeYellow"  # Mixed
        return "Smoke"            # Pine
    return "Smoke"                # Default

# ---------------------------------------------------------------------------
#  Main generator
# ---------------------------------------------------------------------------
def main():
    supervisor = Supervisor()
    timestep = int(supervisor.getBasicTimeStep())

    os.makedirs(IMAGE_DIR, exist_ok=True)
    print(f"[DataGen] Images → {IMAGE_DIR}")

    # ----- Camera -----
    camera = supervisor.getDevice("dataset_cam")
    camera.enable(timestep)

    cam_robot = supervisor.getSelf()
    trans_field = cam_robot.getField("translation")
    rot_field = cam_robot.getField("rotation")

    # ----- Scene tree -----
    root = supervisor.getRoot()
    children_field = root.getField("children")

    world_path = supervisor.getWorldPath()
    world_name = os.path.basename(world_path)

    # ----- Find Map Bounds for random spawning -----
    # GCS area no-spawn zone
    GCS_CENTER_X = -155
    GCS_CENTER_Y = -155
    
    # Warm up camera (extra frames so renderer is ready)
    for _ in range(10):
        supervisor.step(timestep)

    image_counter = 0
    spawn_failures = 0

    # ===================================================================
    #  PHASE 1: SMOKE DATASET  (3000 images)
    # ===================================================================
    print("[DataGen] ═══════════════════════════════════════════")
    print("[DataGen]  PHASE 1: SMOKE  (3000 images)")
    print("[DataGen] ═══════════════════════════════════════════")

    smoke_spawns = TOTAL_SMOKE_IMAGES // PHOTOS_PER_SPAWN  # 750

    for spawn_idx in range(smoke_spawns):
        # Generate random coordinates within map bounds, avoiding GCS zone
        while True:
            rx = random.uniform(-MAP_HALF, MAP_HALF)
            ry = random.uniform(-MAP_HALF, MAP_HALF)
            dist_to_gcs = math.sqrt((rx - GCS_CENTER_X)**2 + (ry - GCS_CENTER_Y)**2)
            if dist_to_gcs > 40.0:
                break
                
        # Read exact ground elevation from ElevationGrid
        ground_z = get_terrain_z(supervisor, rx, ry)
        
        # Place smoke directly on the ground
        center_z = ground_z
        center = [rx, ry, center_z]

        proto_name = get_smoke_proto(world_name, center_z)
        if proto_name == "Smoke":
            color_name = "gray"
            cluster_size = random.randint(*CLUSTER_GRAY)
        elif proto_name == "SmokeYellow":
            color_name = "yellow"
            cluster_size = random.randint(*CLUSTER_YELLOW)
        else:
            color_name = "orange"
            cluster_size = random.randint(*CLUSTER_ORANGE)

        # Spawn cluster of smoke objects
        spawned_defs = []
        ok_count = 0
        for j in range(cluster_size):
            ox = random.uniform(-2.5, 2.5)
            oy = random.uniform(-2.5, 2.5)
            oz = random.uniform(-1.5, 2.5)
            sx, sy = clamp_pos(rx + ox, ry + oy)
            radius = random.uniform(SMOKE_RADIUS_MIN, SMOKE_RADIUS_MAX)
            def_name = f"TS_{spawn_idx}_{j}"
            name_str = f"ts_{spawn_idx}_{j}"
            ns = smoke_node_str(
                proto_name, def_name, sx, sy, center_z + oz, name_str, radius
            )
            if safe_import(children_field, ns, f"smoke_{color_name}"):
                spawned_defs.append(def_name)
                ok_count += 1

        if ok_count == 0:
            spawn_failures += 1
            if spawn_failures <= 5:
                print(f"[DataGen] ⚠ Spawn {spawn_idx}: 0/{cluster_size} objects created")
            continue

        # Wait for renderer to draw the new objects
        supervisor.step(timestep)
        supervisor.step(timestep)
        supervisor.step(timestep)

        # Step 1: Detect exact center coordinates of the first spawned Smoke.proto node
        target_node = supervisor.getFromDef(spawned_defs[0])
        if not target_node:
            for d in spawned_defs:
                safe_remove(supervisor, d)
            continue
            
        exact_target_pos = target_node.getField("translation").getSFVec3f()

        # Step 2-4 & Validation: Generate mathematically locked, validated photos
        prefix = f"smoke_{color_name}"
        image_counter = capture_valid_photos(
            exact_target_pos, PHOTOS_PER_SPAWN, supervisor, camera, 
            trans_field, rot_field, timestep, prefix, image_counter
        )

        # Delete
        for d in spawned_defs:
            safe_remove(supervisor, d)
        supervisor.step(timestep)

        # Progress every 25 spawns
        if spawn_idx % 25 == 0:
            print(f"[DataGen] Smoke: {spawn_idx}/{smoke_spawns} spawns | "
                  f"{image_counter} images | failures: {spawn_failures}")

    print(f"[DataGen] ✓ Smoke complete: {image_counter} images "
          f"({spawn_failures} spawn failures)")

    # ===================================================================
    #  PHASE 2: FIRE DATASET  (600 images)
    # ===================================================================
    print("[DataGen] ═══════════════════════════════════════════")
    print("[DataGen]  PHASE 2: FIRE  (600 images)")
    print("[DataGen] ═══════════════════════════════════════════")

    fire_schedule = []
    pure_n = FIRE_PURE_IMAGES // PHOTOS_PER_SPAWN
    fg_n = FIRE_GRAY_IMAGES // PHOTOS_PER_SPAWN
    fy_n = FIRE_YELLOW_IMAGES // PHOTOS_PER_SPAWN
    fo_n = FIRE_ORANGE_IMAGES // PHOTOS_PER_SPAWN

    fire_schedule += [("fire_pure", False)]           * pure_n
    fire_schedule += [("fire_smoke", True)]           * (fg_n + fy_n + fo_n)
    random.shuffle(fire_schedule)

    for spawn_idx, (label, has_smoke) in enumerate(fire_schedule):
        while True:
            rx = random.uniform(-MAP_HALF, MAP_HALF)
            ry = random.uniform(-MAP_HALF, MAP_HALF)
            dist_to_gcs = math.sqrt((rx - GCS_CENTER_X)**2 + (ry - GCS_CENTER_Y)**2)
            if dist_to_gcs > 40.0:
                break
                
        ground_z = get_terrain_z(supervisor, rx, ry)
        fire_z = ground_z
        center = [rx, ry, fire_z + 1.0]

        spawned_defs = []

        # Spawn 1-3 fire objects
        fire_count = random.randint(1, 3)
        for j in range(fire_count):
            ox = random.uniform(-1.0, 1.0)
            oy = random.uniform(-1.0, 1.0)
            oz = random.uniform(0.0, 0.3)
            fx, fy = clamp_pos(rx + ox, ry + oy)
            radius = random.uniform(FIRE_RADIUS_MIN, FIRE_RADIUS_MAX)
            def_name = f"TF_{spawn_idx}_{j}"
            name_str = f"tf_{spawn_idx}_{j}"
            # Put fire perfectly on ground + oz
            ns = fire_node_str(def_name, fx, fy, fire_z + oz, name_str, radius)
            if safe_import(children_field, ns, f"fire"):
                spawned_defs.append(def_name)

        # Optionally add smoke on top
        if has_smoke:
            smoke_proto = get_smoke_proto(world_name, fire_z)
            if smoke_proto == "Smoke":
                label = "fire_gray"
                cluster_range = CLUSTER_GRAY
            elif smoke_proto == "SmokeYellow":
                label = "fire_yellow"
                cluster_range = CLUSTER_YELLOW
            else:
                label = "fire_orange"
                cluster_range = CLUSTER_ORANGE

            smoke_count = random.randint(*cluster_range)
            smoke_z = fire_z + 0.5
            for j in range(smoke_count):
                ox = random.uniform(-2.0, 2.0)
                oy = random.uniform(-2.0, 2.0)
                oz = random.uniform(0.0, 2.5)
                sx, sy = clamp_pos(rx + ox, ry + oy)
                radius = random.uniform(SMOKE_RADIUS_MIN, SMOKE_RADIUS_MAX)
                def_name = f"TFS_{spawn_idx}_{j}"
                name_str = f"tfs_{spawn_idx}_{j}"
                ns = smoke_node_str(
                    smoke_proto, def_name, sx, sy, smoke_z + oz, name_str, radius
                )
                if safe_import(children_field, ns, f"fire_smoke"):
                    spawned_defs.append(def_name)

        if not spawned_defs:
            spawn_failures += 1
            continue

        supervisor.step(timestep)
        supervisor.step(timestep)
        supervisor.step(timestep)

        # Target the exact translation of the first spawned object (Fire or Smoke)
        target_node = supervisor.getFromDef(spawned_defs[0])
        if not target_node:
            for d in spawned_defs:
                safe_remove(supervisor, d)
            continue
            
        exact_target_pos = target_node.getField("translation").getSFVec3f()

        image_counter = capture_valid_photos(
            exact_target_pos, PHOTOS_PER_SPAWN, supervisor, camera, 
            trans_field, rot_field, timestep, label, image_counter
        )

        for d in spawned_defs:
            safe_remove(supervisor, d)
        supervisor.step(timestep)

        if spawn_idx % 25 == 0:
            print(f"[DataGen] Fire: {spawn_idx}/{len(fire_schedule)} spawns | "
                  f"{image_counter} total images")

    # ===================================================================
    #  PHASE 3: NEGATIVE DATASET (DISABLED)
    # ===================================================================
    print("[DataGen] ═══════════════════════════════════════════")
    print("[DataGen]  PHASE 3: NEGATIVE SAMPLES (DISABLED)")
    print("[DataGen]  (User specifically requested target must be present in every frame)")
    print("[DataGen] ═══════════════════════════════════════════")
    
    # Phase 3 disabled completely.

    # ===================================================================
    #  DONE
    # ===================================================================
    print(f"[DataGen] ═══════════════════════════════════════════")
    print(f"[DataGen]  ALL DONE — {image_counter} images saved")
    print(f"[DataGen]  Spawn failures: {spawn_failures}")
    print(f"[DataGen]  Output: {IMAGE_DIR}")
    print(f"[DataGen] ═══════════════════════════════════════════")

    for _ in range(10):
        supervisor.step(timestep)


if __name__ == "__main__":
    main()

