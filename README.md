# 🛸 Starling — Drone-Based Autonomous Forest Fire Detection

A Webots R2025a simulation featuring a fleet of DJI Mavic2Pro drones that autonomously patrol a 400×400m forested terrain to detect wildfires using YOLOv8 computer vision.

![Starling System Architecture](worlds/.Starling.jpg)

## 🔥 Features

- **Autonomous Swarm Patrol** — Fleet of 6 drones with dynamic K-Means zone partitioning to eliminate path-crossing collisions
- **YOLOv8 Fire & Smoke Detection** — Real-time inference via a separate Python process, communicating through shared files
- **Ground Control Station (GCS)** — Topographical map UI with real-time drone telemetry, radar visualization, and fire/smoke alerts
- **Additive Disturbance Flight Model** — Webots-proven physics for stable, cinematic flight at 5.0 m/s without tumbling
- **Active Gimbal Stabilization** — Camera always looks directly downward via IMU-based counter-rotation
- **Redundancy System** — Automatic backup drone launch on crash detection
- **Multi-Terrain Support** — 4 procedurally generated biomes:
  - 🌲 **Default** — Flat-green hilly terrain (~1800 pines)
  - 🏔️ **Black Sea** — Dense mountain forest (3200 trees, dark lake)
  - 🏜️ **Mediterranean** — Dry scrubland (1600 trees, sandy)
  - ⛰️ **Alpine** — Twin-peak valley (1800 mixed trees, alpine lake)

## 📁 Project Structure

```
Starling/
├── controllers/
│   ├── gcs_controller/        # Ground Control Station (supervisor)
│   ├── starling_controller/   # Drone flight controller + YOLO detector
│   ├── fire_movement/         # Fire spread simulation
│   ├── forest_generator/      # Procedural forest placement
│   ├── dataset_generator/     # Training data collection
│   ├── data_collector/        # Data pipeline utilities
│   └── base_builder/          # World construction helpers
├── worlds/
│   ├── Starling.wbt           # Primary world
│   ├── Starling_BlackSea.wbt  # Karadeniz biome
│   ├── Starling_Mediterranean.wbt
│   ├── Starling_Alpine.wbt
│   └── generate_worlds.py     # Procedural world generator
├── protos/                    # Custom Webots PROTO nodes (Fire, Smoke)
├── plugins/                   # Webots physics plugins
├── images/                    # YOLO training dataset (fire/smoke images)
├── labels/                    # YOLO annotation labels
├── cam_feed/                  # Live camera feed exchange directory
└── dataset.yaml               # YOLO dataset configuration
```

## 🚀 Getting Started

### Prerequisites

- [Webots R2025a](https://cyberbotics.com/)
- Python 3.12+
- [Ultralytics YOLOv8](https://docs.ultralytics.com/)

### Running the Simulation

1. Open any world file in Webots (e.g. `worlds/Starling.wbt`)
2. Press **Play** — drones will auto-launch and begin patrolling
3. Fire/smoke incidents spawn dynamically; detections appear on the GCS radar

### GCS Controls

| Key | Action |
|-----|--------|
| `1-6` | Select a specific drone |
| `SPACE` | Launch selected drone |
| `D` | Shoot down selected drone (test redundancy) |
| `TAB` | Cycle camera feed |

## 🧠 Technical Details

### Flight Physics
The drones use Webots' **Additive Disturbance Model** — the attitude PID always targets level flight (0°), and navigation is achieved by injecting thrust disturbances into the motors. This prevents the catastrophic tumbling that occurs with cascaded PID approaches at 16ms timesteps.

### Fire Detection Pipeline
A trained YOLOv8s model runs in a separate system-Python process (`yolo_detector.py`), reading camera frames from `cam_feed/` and writing detection results back. The GCS visualizes detections on a real-time radar overlay.

### Terrain
400×400m `ElevationGrid` (80×80 grid, ~5.06m spacing). Terrain origin at (-200, -200). New biomes can be added as dictionary profiles in `generate_worlds.py`.

## 📄 License

This project was developed as a graduation thesis (Bitirme Projesi).
