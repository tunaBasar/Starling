#!/usr/bin/env python3
"""
Starling World Generator — Procedural .wbt Creator
====================================================
Generates diverse terrain worlds for fire-detection swarm simulation.
Each world preserves the exact GCS/drone layout from Starling.wbt,
only the terrain, trees, and environment change.

Author: Simulation Engineer (Starling Project)
"""

import math
import random
import os

# ── Constants matching the original Starling.wbt ──
TERRAIN_ORIGIN = (-200, -200, 0)  # DEF TERRAIN Pose translation
GRID_DIM = 80
GRID_SPACING = 5.0632911392  # 400m / 79 intervals ≈ 5.063m
TERRAIN_SIZE = GRID_DIM * GRID_SPACING  # ~400m

# GCS area: drones near (-155, -155), Y in [-200, -100]
# We keep GCS area flat (south-west corner)
GCS_CENTER_X = -155
GCS_CENTER_Y = -155
GCS_FLAT_RADIUS = 35  # keep this area flat for landing pads


def _terrain_z(gx, gy, height_map):
    """Get Z height at grid coordinates (gx, gy)."""
    gx = max(0, min(GRID_DIM - 1, int(gx)))
    gy = max(0, min(GRID_DIM - 1, int(gy)))
    return height_map[gy * GRID_DIM + gx]


def _world_to_grid(wx, wy):
    """Convert world XY to grid indices."""
    gx = (wx - TERRAIN_ORIGIN[0]) / GRID_SPACING
    gy = (wy - TERRAIN_ORIGIN[1]) / GRID_SPACING
    return gx, gy


def get_z_at(wx, wy, height_map):
    """Get terrain Z at world coordinates with bilinear interpolation."""
    gx, gy = _world_to_grid(wx, wy)
    gx0, gy0 = int(gx), int(gy)
    gx1, gy1 = min(gx0 + 1, GRID_DIM - 1), min(gy0 + 1, GRID_DIM - 1)
    fx, fy = gx - gx0, gy - gy0

    z00 = _terrain_z(gx0, gy0, height_map)
    z10 = _terrain_z(gx1, gy0, height_map)
    z01 = _terrain_z(gx0, gy1, height_map)
    z11 = _terrain_z(gx1, gy1, height_map)

    z = z00 * (1 - fx) * (1 - fy) + z10 * fx * (1 - fy) + z01 * (1 - fx) * fy + z11 * fx * fy
    return z


def is_in_gcs_zone(x, y):
    """Check if position is inside the GCS no-tree zone."""
    return (GCS_CENTER_X - 25 <= x <= GCS_CENTER_X + 25 and
            GCS_CENTER_Y - 35 <= y <= GCS_CENTER_Y + 10)


def is_in_lake(x, y, lake_cx, lake_cy, lake_r):
    """Check if position is inside a lake."""
    if lake_r <= 0:
        return False
    return (x - lake_cx) ** 2 + (y - lake_cy) ** 2 <= (lake_r + 8) ** 2


def generate_height_map(profile):
    """Generate an 80x80 elevation grid based on terrain profile."""
    random.seed(profile['seed'])
    heights = []

    for gy in range(GRID_DIM):
        for gx in range(GRID_DIM):
            # World coordinates
            wx = TERRAIN_ORIGIN[0] + gx * GRID_SPACING
            wy = TERRAIN_ORIGIN[1] + gy * GRID_SPACING

            # Base elevation
            z = profile['base_elev']

            # Apply terrain features
            for feat in profile['features']:
                dx = wx - feat['cx']
                dy = wy - feat['cy']
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < feat['radius']:
                    t = 1.0 - (dist / feat['radius'])
                    if feat['type'] == 'mountain':
                        z += feat['height'] * (t ** 1.5)
                    elif feat['type'] == 'ridge':
                        # Ridge along an axis
                        ridge_dist = abs(dx * feat.get('nx', 0) + dy * feat.get('ny', 1))
                        ridge_t = max(0, 1.0 - ridge_dist / feat.get('width', 60))
                        z += feat['height'] * ridge_t * t
                    elif feat['type'] == 'valley':
                        z -= feat['height'] * (t ** 2)
                    elif feat['type'] == 'plateau':
                        z += feat['height'] * min(1.0, t * 3)

            # Perlin-like noise (multi-octave sine sums)
            noise = 0
            for octave in range(4):
                freq = profile['noise_freq'] * (2 ** octave)
                amp = profile['noise_amp'] / (1.5 ** octave)
                noise += amp * math.sin(wx * freq + profile['seed'] * 0.1) * math.cos(wy * freq * 0.7 + profile['seed'] * 0.3)
                noise += amp * 0.5 * math.sin((wx + wy) * freq * 0.5 + octave)
            z += noise

            # Flatten GCS area
            dx_gcs = wx - GCS_CENTER_X
            dy_gcs = wy - GCS_CENTER_Y
            dist_gcs = math.sqrt(dx_gcs ** 2 + dy_gcs ** 2)
            if dist_gcs < GCS_FLAT_RADIUS:
                gcs_z = profile.get('gcs_elev', profile['base_elev'] + 5)
                blend = (dist_gcs / GCS_FLAT_RADIUS) ** 2
                z = gcs_z * (1 - blend) + z * blend
            elif dist_gcs < GCS_FLAT_RADIUS + 20:
                gcs_z = profile.get('gcs_elev', profile['base_elev'] + 5)
                blend = (dist_gcs - GCS_FLAT_RADIUS) / 20.0
                z = gcs_z * (1 - blend) + z * blend

            # Lake depression
            lake = profile.get('lake')
            if lake:
                lx, ly, lr = lake['cx'], lake['cy'], lake['r']
                dl = math.sqrt((wx - lx) ** 2 + (wy - ly) ** 2)
                if dl < lr:
                    z = min(z, lake.get('depth', profile['base_elev'] - 2))
                elif dl < lr + 15:
                    lake_z = lake.get('depth', profile['base_elev'] - 2)
                    bl = (dl - lr) / 15.0
                    z = lake_z * (1 - bl) + z * bl

            # Clamp
            z = max(profile.get('min_z', 5.0), min(profile.get('max_z', 35.0), z))
            heights.append(round(z, 4))

    return heights


def generate_trees(profile, height_map):
    """Generate tree positions for the world."""
    random.seed(profile['seed'] + 42)
    trees = []
    tree_types = profile['tree_types']
    num_trees = profile['num_trees']
    lake = profile.get('lake')

    attempts = 0
    while len(trees) < num_trees and attempts < num_trees * 5:
        attempts += 1

        # Weighted random position favoring forested areas
        x = random.uniform(-180, 180)
        y = random.uniform(-120, 180)  # Avoid deep GCS zone

        if is_in_gcs_zone(x, y):
            continue
        if lake and is_in_lake(x, y, lake['cx'], lake['cy'], lake['r']):
            continue

        # Density modifiers per profile
        density_ok = True
        for zone in profile.get('density_zones', []):
            dx = x - zone['cx']
            dy = y - zone['cy']
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < zone['radius']:
                if random.random() > zone['density']:
                    density_ok = False
                    break

        if not density_ok:
            continue

        z = get_z_at(x, y, height_map)

        # Pick tree type based on elevation zones
        tree_type = random.choice(tree_types)
        for tz in profile.get('tree_elevation_rules', []):
            if z >= tz['min_z'] and z <= tz['max_z']:
                tree_type = random.choice(tz['types'])
                break

        trees.append((x, y, z, tree_type))

    return trees


def emit_header():
    """Emit VRML header and EXTERNPROTO imports."""
    return '''#VRML_SIM R2025a utf8

EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/backgrounds/protos/TexturedBackgroundLight.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/appearances/protos/Grass.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/appearances/protos/DryMud.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/appearances/protos/SandyGround.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/trees/protos/Pine.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/trees/protos/Oak.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/trees/protos/Cypress.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/trees/protos/BigSassafras.proto"
IMPORTABLE EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/robots/dji/mavic/protos/Mavic2Pro.proto"
IMPORTABLE EXTERNPROTO "../protos/Fire.proto"
IMPORTABLE EXTERNPROTO "../protos/Smoke.proto"
IMPORTABLE EXTERNPROTO "../protos/SmokeYellow.proto"
IMPORTABLE EXTERNPROTO "../protos/SmokeOrange.proto"

'''


def emit_world_info():
    return '''WorldInfo {
  basicTimeStep 16
}
'''


def emit_viewpoint(vp):
    return f'''Viewpoint {{
  orientation {vp['orientation']}
  position {vp['position']}
}}
'''


def emit_background(sky_color):
    return f'''Background {{
  skyColor [
    {sky_color}
  ]
}}
TexturedBackgroundLight {{
}}
'''


def emit_drones(gcs_z):
    """Emit all 12 Mavic2Pro drones at exact Starling positions, adjusted for GCS Z."""
    pad_z = round(gcs_z + 0.15, 3)
    drones = [
        ("Starling_1", -162, -150, pad_z),
        ("Starling_2", -148, -150, pad_z + 0.1),
        ("Starling_3", -162, -162, pad_z),
        ("Starling_4", -148, -162, pad_z + 0.05),
        ("Starling_5", -159, -179, pad_z - 0.05),
        ("Starling_6", -151, -179, pad_z + 0.07),
        ("Starling_7", -169, -150, pad_z),
        ("Starling_8", -141, -150, pad_z),
        ("Starling_9", -169, -162, pad_z),
        ("Starling_10", -141, -162, pad_z),
        ("Starling_11", -166, -179, pad_z),
        ("Starling_12", -144, -179, pad_z),
    ]
    lines = []
    for name, x, y, z in drones:
        lines.append(f'''DEF {name} Mavic2Pro {{
  translation {x} {y} {z}
  name "{name}"
  controller "<generic>"
  window "<none>"
  cameraSlot [
    Camera {{
      width 320
      height 240
    }}
  ]
}}''')
    return '\n'.join(lines) + '\n'


def emit_supervisor():
    return '''DEF Forest_Supervisor Robot {
  children [
    Display {
      name "gcs_display"
      width 1024
      height 768
    }
    Camera {
      translation 0 0 0
      rotation 0.57735 -0.57735 -0.57735 2.094395
      name "dataset_cam"
      width 640
      height 480
    }
  ]
  name "Forest_Supervisor"
  controller "dataset_generator"
  supervisor TRUE
}
'''


def emit_terrain(height_map, appearance_name, tex_scale=50):
    """Emit the DEF TERRAIN ElevationGrid node."""
    height_str = ', '.join(str(h) for h in height_map)
    return f'''DEF TERRAIN Pose {{
  translation {TERRAIN_ORIGIN[0]} {TERRAIN_ORIGIN[1]} {TERRAIN_ORIGIN[2]}
  children [
    Shape {{
      appearance {appearance_name} {{
        textureTransform TextureTransform {{
          scale {tex_scale} {tex_scale}
        }}
      }}
      geometry ElevationGrid {{
        height [
          {height_str}
        ]
        xDimension {GRID_DIM}
        xSpacing {GRID_SPACING}
        yDimension {GRID_DIM}
        ySpacing {GRID_SPACING}
      }}
    }}
  ]
}}
'''


def emit_lake(cx, cy, z_bed, z_water, radius, color_bed, color_water, transparency=0.35):
    """Emit lake bed + water surface with an irregular polygon."""
    random.seed(int(cx * 100 + cy))
    n_pts = 48
    pts_bed = []
    pts_water = []
    for i in range(n_pts):
        angle = 2 * math.pi * i / n_pts
        # Use radius + blend margin so the water polygon covers the full terrain depression
        full_r = radius + 12
        r_var = full_r * (0.88 + 0.12 * math.sin(angle * 3.7 + cx * 0.1))
        px = round(r_var * math.cos(angle), 2)
        py = round(r_var * math.sin(angle), 2)
        pts_bed.append(f"{px} {py} 0")
        pts_water.append(f"{px} {py} 0")

    coord_str = "0 0 0, " + ", ".join(pts_bed)
    idx = []
    for i in range(1, n_pts + 1):
        nxt = i % n_pts + 1
        idx.append(f"0, {i}, {nxt}, -1")
    idx_str = ", ".join(idx)

    return f'''DEF LAKEBED Pose {{
  translation {cx} {cy} {z_bed}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor {color_bed}
        }}
      }}
      geometry IndexedFaceSet {{
        coord Coordinate {{
          point [
            {coord_str}
          ]
        }}
        coordIndex [
          {idx_str}
        ]
      }}
    }}
  ]
}}
DEF LAKE_WATER Pose {{
  translation {cx} {cy} {z_water}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor {color_water}
          shininess 0.9
          specularColor 0.6 0.6 0.6
          transparency {transparency}
        }}
      }}
      geometry IndexedFaceSet {{
        coord Coordinate {{
          point [
            {coord_str}
          ]
        }}
        coordIndex [
          {idx_str}
        ]
      }}
    }}
  ]
}}
'''


def emit_trees(trees):
    """Emit Pine/Oak/Cypress tree nodes."""
    lines = []
    for i, (x, y, z, tree_type) in enumerate(trees):
        name_str = f'  name "tree_{i}"' if i > 0 else ''
        name_part = f'\n{name_str}' if name_str else ''
        lines.append(f'''{tree_type} {{
  translation {round(x, 2)} {round(y, 2)} {round(z, 3)}{name_part}
}}''')
    return '\n'.join(lines) + '\n'


def emit_gcs_structures(gcs_z):
    """Emit GCS pads, buildings, antenna, and landing markers — identical layout to Starling.wbt."""
    pad_z = round(gcs_z, 3)
    marker_z = round(gcs_z - 0.15 + 0.02, 3)

    return f'''DEF GCS_MAIN_PAD Solid {{
  translation -156.5 -149.5 {pad_z}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.1 0.1 0.4
        }}
      }}
      geometry Box {{
        size 37 45 0.15
      }}
    }}
  ]
  name "GCS_MAIN_PAD"
  boundingObject Box {{
    size 37 45 0.15
  }}
}}
DEF GCS_STANDBY_PAD Solid {{
  translation -155 -175.99 {round(pad_z + 0.023, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.2 0.35 0.5
        }}
      }}
      geometry Box {{
        size 25 12 0.15
      }}
    }}
  ]
  name "GCS_STANDBY_PAD"
  boundingObject Box {{
    size 15 12 0.15
  }}
}}
DEF GCS_BUILDING Pose {{
  translation -155 -133 {round(pad_z + 1.886, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.25 0.45 0.55
        }}
      }}
      geometry Box {{
        size 12 8 4
      }}
    }}
  ]
}}
DEF GCS_ROOF Pose {{
  translation -155 -133 {round(pad_z + 3.966, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.15 0.25 0.35
        }}
      }}
      geometry Box {{
        size 12.4 8.4 0.3
      }}
    }}
  ]
}}
DEF GCS_SHELTER Pose {{
  translation -170 -133 {round(pad_z + 1.26, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.2 0.4 0.35
        }}
      }}
      geometry Box {{
        size 6 4 3
      }}
    }}
  ]
}}
DEF GCS_ANTENNA Pose {{
  translation -142 -134.47 {round(pad_z + 3.169, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.6 0.6 0.65
          shininess 0.8
          specularColor 0.4 0.4 0.4
        }}
      }}
      geometry Cylinder {{
        height 8
        radius 0.15
      }}
    }}
  ]
}}
DEF GCS_DISH Pose {{
  translation -142 -134.42 {round(pad_z + 7.609, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.85 0.9 0.95
          shininess 0.9
          specularColor 0.5 0.5 0.5
        }}
      }}
      geometry Sphere {{
        radius 0.5
      }}
    }}
  ]
}}
DEF MPAD_LEG_0 Pose {{
  translation -174 -171 {round(pad_z - 2.356, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 4.563
        radius 0.3
      }}
    }}
  ]
}}
DEF MPAD_LEG_1 Pose {{
  translation -139 -171 {round(pad_z - 0.941, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 1.732
        radius 0.3
      }}
    }}
  ]
}}
DEF MPAD_LEG_2 Pose {{
  translation -174 -128 {round(pad_z - 1.851, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 3.552
        radius 0.3
      }}
    }}
  ]
}}
DEF MPAD_LEG_3 Pose {{
  translation -139 -128 {round(pad_z - 0.561, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 0.971
        radius 0.3
      }}
    }}
  ]
}}
DEF SPAD_LEG_0 Pose {{
  translation -161.5 -180.99 {round(pad_z - 1.776, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 3.447
        radius 0.3
      }}
    }}
  ]
}}
DEF SPAD_LEG_1 Pose {{
  translation -148.5 -180.99 {round(pad_z - 1.187, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 2.269
        radius 0.3
      }}
    }}
  ]
}}
DEF SPAD_LEG_2 Pose {{
  translation -161.5 -170.99 {round(pad_z - 1.17, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 2.237
        radius 0.3
      }}
    }}
  ]
}}
DEF SPAD_LEG_3 Pose {{
  translation -148.5 -170.99 {round(pad_z - 0.73, 3)}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.451 0.246 0.123
        }}
      }}
      geometry Cylinder {{
        height 1.356
        radius 0.3
      }}
    }}
  ]
}}
'''


def emit_markers(gcs_z):
    """Emit drone landing marker pads."""
    marker_z = round(gcs_z + 0.02, 3)
    positions = [
        ("marker_a0", -162, -150, 2, 2),
        ("marker_a1", -148, -150, 2, 2),
        ("marker_a2", -162, -162, 2, 2),
        ("marker_a3", -148, -162, 2, 2),
        ("marker_s0", -159, -179, 1.5, 1.5),
        ("marker_s1", -151, -179, 1.5, 1.5),
        ("marker_a4", -169, -150, 2, 2),
        ("marker_a5", -141, -150, 2, 2),
        ("marker_a6", -169, -162, 2, 2),
        ("marker_a7", -141, -162, 2, 2),
        ("marker_s2", -166, -179, 1.5, 1.5),
        ("marker_s3", -144, -179, 1.5, 1.5),
    ]
    lines = []
    for name, x, y, sx, sy in positions:
        lines.append(f'''Solid {{
  translation {x} {y} {marker_z}
  children [
    Shape {{
      appearance Appearance {{
        material Material {{
          diffuseColor 0.05 0.25 0.05
        }}
      }}
      geometry Box {{
        size {sx} {sy} 0.02
      }}
    }}
  ]
  name "{name}"
  boundingObject Box {{
    size {sx} {sy} 0.02
  }}
}}''')
    return '\n'.join(lines) + '\n'


def build_world(filename, profile):
    """Build a complete .wbt world file."""
    print(f"  Generating height map for {filename}...")
    height_map = generate_height_map(profile)

    print(f"  Placing {profile['num_trees']} trees...")
    trees = generate_trees(profile, height_map)

    gcs_z = profile.get('gcs_elev', 20.0)

    print(f"  Assembling world file...")
    parts = []
    parts.append(emit_header())
    parts.append(emit_world_info())
    parts.append(emit_viewpoint(profile['viewpoint']))
    parts.append(emit_background(profile['sky_color']))
    parts.append(emit_supervisor())
    parts.append(emit_drones(gcs_z))
    parts.append(emit_trees(trees))
    parts.append(emit_terrain(height_map, profile['terrain_appearance'], profile.get('tex_scale', 50)))

    # Lake
    lake = profile.get('lake')
    if lake:
        parts.append(emit_lake(
            lake['cx'], lake['cy'],
            lake.get('depth', gcs_z - 5) - 0.08,
            lake.get('depth', gcs_z - 5),
            lake['r'],
            lake.get('color_bed', '0.015 0.04 0.06'),
            lake.get('color_water', '0.04 0.22 0.55'),
            lake.get('transparency', 0.35)
        ))

    parts.append(emit_gcs_structures(gcs_z))
    parts.append(emit_markers(gcs_z))

    content = '\n'.join(parts)

    outpath = os.path.join(os.path.dirname(__file__), filename)
    with open(outpath, 'w', encoding='utf-8') as f:
        f.write(content)
    size_kb = os.path.getsize(outpath) / 1024
    print(f"  [OK] Written {outpath} ({size_kb:.0f} KB, {len(trees)} trees)")


# ═══════════════════════════════════════════════════════════════════
# WORLD PROFILES
# ═══════════════════════════════════════════════════════════════════

PROFILES = {
    # ─── WORLD 1: Karadeniz (Black Sea) Dense Mountain Forest ───
    'Starling_BlackSea.wbt': {
        'seed': 7742,
        'base_elev': 12.0,
        'gcs_elev': 19.5,
        'min_z': 6.0,
        'max_z': 30.0,
        'noise_freq': 0.012,
        'noise_amp': 3.5,
        'features': [
            # Central mountain massif
            {'type': 'mountain', 'cx': 30, 'cy': 60, 'radius': 160, 'height': 16},
            # Secondary peak
            {'type': 'mountain', 'cx': -50, 'cy': 100, 'radius': 100, 'height': 11},
            # Ridge running NE-SW
            {'type': 'ridge', 'cx': 0, 'cy': 40, 'radius': 180, 'height': 7, 'nx': 0.7, 'ny': 0.7, 'width': 50},
            # Deep valley (river channel)
            {'type': 'valley', 'cx': 80, 'cy': -30, 'radius': 90, 'height': 8},
        ],
        'sky_color': '0.15 0.45 0.7',
        'terrain_appearance': 'Grass',
        'tex_scale': 60,
        'tree_types': ['Pine', 'Pine', 'Pine', 'Oak'],  # Dominant pine with some oak
        'num_trees': 3200,
        'tree_elevation_rules': [
            {'min_z': 22, 'max_z': 31, 'types': ['Pine', 'Pine']},
            {'min_z': 15, 'max_z': 22, 'types': ['Pine', 'Pine', 'Oak']},
            {'min_z': 6, 'max_z': 15, 'types': ['Oak', 'Pine', 'BigSassafras']},
        ],
        'density_zones': [
            # Dense forest on mountain slopes
            {'cx': 30, 'cy': 60, 'radius': 140, 'density': 0.95},
            # Sparser near GCS
            {'cx': GCS_CENTER_X, 'cy': GCS_CENTER_Y, 'radius': 50, 'density': 0.05},
        ],
        'lake': {
            'cx': 80, 'cy': -30, 'r': 30,
            'depth': 8.0,
            'color_bed': '0.01 0.03 0.05',
            'color_water': '0.02 0.15 0.35',
            'transparency': 0.4,
        },
        'viewpoint': {
            'orientation': '0.17 -0.19 -0.97 4.72',
            'position': '-146.87 -251.04 51.69',
        },
    },

    # ─── WORLD 2: Akdeniz (Mediterranean) Dry Scrubland ───
    'Starling_Mediterranean.wbt': {
        'seed': 3391,
        'base_elev': 10.0,
        'gcs_elev': 15.0,
        'min_z': 4.0,
        'max_z': 28.0,
        'noise_freq': 0.015,
        'noise_amp': 2.5,
        'features': [
            # Rolling hills
            {'type': 'mountain', 'cx': -30, 'cy': 80, 'radius': 120, 'height': 12},
            {'type': 'mountain', 'cx': 90, 'cy': 50, 'radius': 90, 'height': 10},
            # Plateau (flat scrubland)
            {'type': 'plateau', 'cx': 40, 'cy': -20, 'radius': 100, 'height': 5},
            # Coastal valley
            {'type': 'valley', 'cx': -60, 'cy': -40, 'radius': 70, 'height': 4},
        ],
        'sky_color': '0.35 0.65 0.92',
        'terrain_appearance': 'DryMud',
        'tex_scale': 40,
        'tree_types': ['Cypress', 'Pine', 'Oak'],
        'num_trees': 1600,
        'tree_elevation_rules': [
            {'min_z': 18, 'max_z': 30, 'types': ['Pine', 'Cypress']},
            {'min_z': 10, 'max_z': 18, 'types': ['Cypress', 'Oak', 'Pine']},
            {'min_z': 4, 'max_z': 10, 'types': ['Oak', 'BigSassafras']},
        ],
        'density_zones': [
            # Moderate on hills
            {'cx': -30, 'cy': 80, 'radius': 100, 'density': 0.7},
            # Sparse on plateau
            {'cx': 40, 'cy': -20, 'radius': 100, 'density': 0.35},
            {'cx': GCS_CENTER_X, 'cy': GCS_CENTER_Y, 'radius': 50, 'density': 0.05},
        ],
        'lake': None,  # Mediterranean: no lake, it's dry
        'viewpoint': {
            'orientation': '0.15 -0.2 -0.97 4.6',
            'position': '-140 -260 45',
        },
    },

    # ─── WORLD 3: Alpine Valley with Mixed Forest ───
    'Starling_Alpine.wbt': {
        'seed': 5518,
        'base_elev': 14.0,
        'gcs_elev': 20.0,
        'min_z': 7.0,
        'max_z': 30.0,
        'noise_freq': 0.01,
        'noise_amp': 4.0,
        'features': [
            # Twin peaks
            {'type': 'mountain', 'cx': -40, 'cy': 120, 'radius': 130, 'height': 14},
            {'type': 'mountain', 'cx': 100, 'cy': 80, 'radius': 110, 'height': 12},
            # Central valley between peaks
            {'type': 'valley', 'cx': 30, 'cy': 90, 'radius': 80, 'height': 12},
            # Foothills
            {'type': 'mountain', 'cx': 60, 'cy': -40, 'radius': 80, 'height': 10},
            # Ridge connecting peaks
            {'type': 'ridge', 'cx': 30, 'cy': 100, 'radius': 150, 'height': 5, 'nx': 1.0, 'ny': 0.0, 'width': 40},
        ],
        'sky_color': '0.25 0.55 0.85',
        'terrain_appearance': 'Grass',
        'tex_scale': 55,
        'tree_types': ['Pine', 'Oak', 'Cypress', 'BigSassafras'],
        'num_trees': 1800,
        'tree_elevation_rules': [
            {'min_z': 24, 'max_z': 31, 'types': ['Pine']},  # Treeline - only hardy pines
            {'min_z': 18, 'max_z': 24, 'types': ['Pine', 'Pine', 'Cypress']},
            {'min_z': 14, 'max_z': 18, 'types': ['Oak', 'BigSassafras', 'Pine', 'Cypress']},
            {'min_z': 7, 'max_z': 14, 'types': ['Oak', 'BigSassafras']},
        ],
        'density_zones': [
            # Dense in valley
            {'cx': 30, 'cy': 90, 'radius': 70, 'density': 0.9},
            # Sparse above treeline
            {'cx': -40, 'cy': 120, 'radius': 60, 'density': 0.25},
            {'cx': 100, 'cy': 80, 'radius': 50, 'density': 0.2},
            {'cx': GCS_CENTER_X, 'cy': GCS_CENTER_Y, 'radius': 50, 'density': 0.05},
        ],
        'lake': {
            'cx': 30, 'cy': 50, 'r': 25,
            'depth': 10.0,
            'color_bed': '0.02 0.05 0.08',
            'color_water': '0.05 0.25 0.55',
            'transparency': 0.3,
        },
        'viewpoint': {
            'orientation': '0.18 -0.19 -0.97 4.73',
            'position': '-150 -245 55',
        },
    },
}


if __name__ == '__main__':
    print("=" * 55)
    print("   Starling World Generator - 3 Terrain Worlds")
    print("=" * 55)
    print()

    for filename, profile in PROFILES.items():
        print(f">> Building {filename}...")
        build_world(filename, profile)
        print()

    print("=" * 55)
    print("All worlds generated successfully.")
    print("Open any .wbt file in Webots R2025a and press SPACE to fly!")
