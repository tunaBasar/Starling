"""
Starling Swarm Controller - Autonomous Drone Early Warning System
Webots controller for DJI Mavic 2 Pro fleet.
Each drone instance dynamically identifies itself via robot.getName().
All state is local — 6 parallel processes share NO data.
Based on the official Webots Mavic2Pro controller convention.
"""

import math
import os
import sys
import subprocess
import json
from controller import Robot

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_ALTITUDE = 35.0  # meters — high enough to clear all terrain (max ~28m)

# Flight states
STATE_IDLE    = -1   # sitting on pad, motors off, waiting for activation
STATE_TAKEOFF = 0
STATE_HOVER_WAIT = 1 # reached altitude, hovering for 1 second
STATE_PATROL  = 2    # flying to mission location and patrolling
STATE_CRASHED = 3    # drone shot down / killed manually

# Takeoff stabilization
ALTITUDE_TOLERANCE = 1.0    # meters (wider tolerance so it transitions faster)
STABLE_COUNT_THRESHOLD = 5  # timesteps of stability before transitioning (much faster)

# Official Mavic2Pro constants (empirically found by Cyberbotics)
K_VERTICAL_THRUST = 68.5   # base thrust for hover
K_VERTICAL_OFFSET = 0.6    # vertical offset for stable hover
K_VERTICAL_P = 3.0         # P gain for altitude (applied to cubic)
K_VERTICAL_D = 2.0         # D gain for altitude (damps vertical velocity)
K_ROLL_P = 20.0            # P gain for roll stabilization
K_ROLL_D = 2.0             # D gain for roll stabilization
K_PITCH_P = 20.0           # P gain for pitch stabilization
K_PITCH_D = 2.0            # D gain for pitch stabilization
K_YAW_P = 1.0             # P gain for yaw heading hold
K_YAW_D = 0.5             # D gain for yaw rate damping

# Position hold: velocity-based station keeping
KP_POS_HOLD = 0.3          # Position error -> desired speed
KP_VEL_HOLD = 0.5          # Velocity error -> desired disturbance
MAX_HOLD_SPEED = 5.0       # Max speed during patrol
MAX_HOLD_DISTURBANCE = 3.0 # Max additive motor disturbance

# Mavic2Pro physical motor limit
MAX_MOTOR_VELOCITY = 576.0

# Camera frame capture interval (in timesteps)
CAMERA_CAPTURE_INTERVAL = 10  # capture every 10 timesteps
CAM_SAVE_INTERVAL       = 4   # save camera image every 4 timesteps (~15 FPS) to prevent YOLO CPU lag

# Camera gimbal scan parameters
CAMERA_PITCH_ANGLE = 0.785    # 45° downward tilt (π/4 rad) to see ground ahead
CAMERA_SCAN_AMPLITUDE = 1.4   # yaw sweep ±80 degrees (radians)
CAMERA_SCAN_SPEED = 0.6       # sweep speed (rad/s of the scan angle)

# ---------------------------------------------------------------------------
# YOLO Fire Detection
# ---------------------------------------------------------------------------
# Path to the trained YOLO model weights
# Using retrained model with negative samples (train-3) to reduce false positives
# (previously: fine_tuned_model-3 was misclassifying orange as fire, gray as smoke)
YOLO_MODEL_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..",
        "runs", "detect", "yolo26n_custom_fast-4", "weights", "best.pt"
    )
)
# Script that does the actual inference (runs as a separate system-Python process)
YOLO_DETECTOR_SCRIPT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "yolo_detector.py")
)

# --- Forward Navigation Constants (DISABLED — kept for future cruise phase) ---
# MAX_CRUISE_SPEED = 5.0
# KP_POS = 0.3
# KP_VEL = 0.2
# MAX_ROLL_DISTURBANCE = 0.5
# MAX_PITCH_DISTURBANCE = 0.5
# TARGET_X = 0.0
# TARGET_Y = 0.0
# ARRIVAL_TOLERANCE = 3.0

# ---------------------------------------------------------------------------
# GCS Transmission Mock-up
# ---------------------------------------------------------------------------
def prepare_frame_for_gcs(camera_device, timestep_count):
    """
    Mock-up function that captures a frame from the camera, converts it to
    a NumPy array (OpenCV-compatible BGR format), and packages it for
    Ground Control Station (GCS) transmission.

    In future iterations, this will send the frame via UDP socket to the GCS.
    """
    # Get raw image from camera
    try:
        image_data = camera_device.getImage()
    except ValueError:
        return None

    if image_data is None:
        return None

    width = camera_device.getWidth()
    height = camera_device.getHeight()

    # Raw image bytes (BGRA format from Webots)
    # In production with OpenCV+numpy:
    #   frame = np.frombuffer(image_data, dtype=np.uint8).reshape((height, width, 4))
    #   frame_bgr = frame[:, :, :3]
    frame_bgr = image_data  # raw bytes placeholder

    # --- GCS Transmission Pipeline (structural mock-up) ---
    # Step 1: Encode frame (e.g., JPEG compression)
    # encoded_frame = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])

    # Step 2: Build transmission packet
    packet = {
        "timestamp": timestep_count,
        "frame_shape": (height, width, 4),
        "frame_data": frame_bgr,  # In production: encoded bytes
        "status": "ready_for_transmission"
    }

    # Step 3: Send via UDP socket (placeholder)
    # sock.sendto(packet_bytes, (GCS_IP, GCS_PORT))

    return packet


# ---------------------------------------------------------------------------
# Clamp utility
# ---------------------------------------------------------------------------
def clamp(value, min_val, max_val):
    return max(min_val, min(max_val, value))


# ---------------------------------------------------------------------------
# Main Controller
# ---------------------------------------------------------------------------
def main():
    # --- Initialization ---
    robot = Robot()
    timestep = int(robot.getBasicTimeStep())

    # --- Dynamic Identity Detection ---
    drone_name = robot.getName()  # e.g. "Starling_1", "Starling_2", ...
    tag = f"[{drone_name}]"       # log prefix for this instance

    # --- Motors ---
    motor_names = [
        "front left propeller",
        "front right propeller",
        "rear left propeller",
        "rear right propeller"
    ]
    motors = []
    for name in motor_names:
        motor = robot.getDevice(name)
        motor.setPosition(float('inf'))  # Velocity control mode
        motor.setVelocity(0.0)           # Motors OFF at start (idle on pad)
        motors.append(motor)

    # --- Sensors ---
    gps = robot.getDevice("gps")
    gps.enable(timestep)

    imu = robot.getDevice("inertial unit")
    imu.enable(timestep)

    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    # --- Camera (NOT enabled initially — GCS controls it) ---
    camera = robot.getDevice("camera")
    # camera stays disabled until GCS sends CAM_ON
    cam_enabled = False
    cam_warmup = 0          # frames to wait after enabling before saving

    # Camera feed sharing path
    cam_feed_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "cam_feed")
    )
    os.makedirs(cam_feed_dir, exist_ok=True)
    cam_feed_path = os.path.join(cam_feed_dir, "active.jpg")
    cam_feed_tmp  = os.path.join(cam_feed_dir, "active_tmp.jpg")

    # YOLO detector subprocess (only started when this drone is GCS-selected)
    yolo_proc        = None       # subprocess.Popen handle
    last_detection   = None       # last parsed detection result dict
    detections_path  = os.path.join(cam_feed_dir, "detections.txt")
    detector_stop    = os.path.join(cam_feed_dir, "detector_stop.flag")
    detector_status  = os.path.join(cam_feed_dir, "detector_status.txt")
    last_det_mtime   = 0          # track when detection file last changed

    # --- Camera Gimbal ---
    camera_yaw_motor = robot.getDevice("camera yaw")
    camera_pitch_motor = robot.getDevice("camera pitch")
    camera_roll_motor = robot.getDevice("camera roll")

    if camera_pitch_motor:
        camera_pitch_motor.setPosition(CAMERA_PITCH_ANGLE)
    if camera_roll_motor:
        camera_roll_motor.setPosition(0.0)
    if camera_roll_motor:
        camera_roll_motor.setPosition(0.0)

    print(f"{tag} All devices initialized.")
    print(f"{tag} Target altitude: {TARGET_ALTITUDE}m")

    # --- Per-instance state (fully isolated, no shared globals) ---
    prev_altitude = None
    prev_pos_x = None
    prev_pos_y = None

    flight_state = STATE_IDLE
    stable_counter = 0
    timestep_count = 0
    hover_wait_start = 0
    camera_scan_angle = 0.0
    idle_announced = False

    # Home position: recorded once altitude is reached, used for station keeping
    home_x = None
    home_y = None

    # Wait 1 second for sensors to stabilize (matches official controller)
    while robot.step(timestep) != -1:
        if robot.getTime() > 1.0:
            break

    # Record initial yaw and slope so it doesn't violently spin or flip on sloped ground
    rpy = imu.getRollPitchYaw()
    target_yaw = rpy[2]
    
    cos_y = math.cos(target_yaw)
    sin_y = math.sin(target_yaw)
    initial_local_roll = rpy[0] * cos_y + rpy[1] * sin_y
    initial_local_pitch = -rpy[0] * sin_y + rpy[1] * cos_y

    # =======================================================================
    # MAIN LOOP
    # =======================================================================
    gps_vals = gps.getValues()
    initial_altitude = gps_vals[2]

    # Target mission location
    mission_x = None
    mission_y = None

    print(f"{tag} Sensors ready. Init Yaw: {math.degrees(target_yaw):.1f}° | Init Alt: {initial_altitude:.2f}m")

    # --- Main Flight Control Loop ---
    while robot.step(timestep) != -1:
        timestep_count += 1
        dt = timestep / 1000.0

        # ===== Sensor Readings =====
        gps_values = gps.getValues()
        pos_x = gps_values[0]
        pos_y = gps_values[1]
        altitude = gps_values[2]

        rpy = imu.getRollPitchYaw()
        roll = rpy[0]
        pitch = rpy[1]
        yaw = rpy[2]

        gyro_values = gyro.getValues()
        roll_velocity = gyro_values[0]
        pitch_velocity = gyro_values[1]
        yaw_velocity = gyro_values[2]

        # ===== Read GCS commands from customData =====
        custom_data = robot.getCustomData()

        # ===== Camera control (GCS decides which drone has camera on) =====
        if "CAM_ON" in custom_data:
            if not cam_enabled:
                camera.enable(timestep)
                cam_enabled = True
                cam_warmup = 10  # wait 10 frames for camera to initialize
                print(f"{tag} Camera ON (GCS selected)")

                # ── Launch YOLO detector subprocess ──────────────────────
                # Only ONE drone is selected at a time, so only one detector
                # process runs. It uses system Python (which has ultralytics).
                if yolo_proc is None or yolo_proc.poll() is not None:
                    # Clean up stale detection file so we start fresh
                    if os.path.exists(detections_path):
                        os.remove(detections_path)
                    try:
                        # Prefer the Python that has ultralytics. On Windows, Webots
                        # uses system Python, so sys.executable is correct. As a
                        candidates = [
                            r"C:\Users\ymanb\miniconda3\envs\yolo_env\python.exe",
                            sys.executable,
                        ]
                        python_exe = sys.executable
                        for c in candidates:
                            if os.path.exists(c):
                                python_exe = c
                                break
                        yolo_proc = subprocess.Popen(
                            [
                                python_exe,
                                YOLO_DETECTOR_SCRIPT,
                                YOLO_MODEL_PATH,
                                cam_feed_dir
                            ],
                            # stdout not piped — detector prints to Webots console
                            # and communicates results via detections.txt JSON file
                        )
                        print(f"{tag} YOLO detector subprocess started (PID={yolo_proc.pid}, py={python_exe})")
                    except Exception as e:
                        print(f"{tag} WARNING: Could not start YOLO detector — {e}")
                        yolo_proc = None

            # Save frame for GCS display (after warmup)
            if cam_warmup > 0:
                cam_warmup -= 1
            elif cam_enabled and timestep_count % CAM_SAVE_INTERVAL == 0:
                try:
                    camera.saveImage(cam_feed_tmp, 75)
                    if os.path.exists(cam_feed_tmp) and os.path.getsize(cam_feed_tmp) > 200:
                        os.replace(cam_feed_tmp, cam_feed_path)
                except Exception:
                    pass

            # NOTE: We do NOT read yolo_proc.stdout here — readline() blocks on
            # Windows when there is no output, which would freeze the simulation.
            # The detector process prints to its own console. Detection results
            # are communicated exclusively via the detections.txt JSON file below.

            # ── Read detection results from file ──────────────────────────
            try:
                if os.path.exists(detections_path):
                    mtime = os.path.getmtime(detections_path)
                    if mtime > last_det_mtime:
                        last_det_mtime = mtime
                        with open(detections_path, "r") as f:
                            last_detection = json.load(f)
            except Exception:
                pass

        else:
            if cam_enabled:
                camera.disable()
                cam_enabled = False
                print(f"{tag} Camera OFF")

                # ── Stop YOLO detector subprocess ─────────────────────────
                if yolo_proc is not None and yolo_proc.poll() is None:
                    try:
                        yolo_proc.kill()
                    except Exception:
                        pass
                    yolo_proc = None
                    last_detection = None
                    print(f"{tag} YOLO detector stopped.")

        # ===== Drone Commands (KILL & Waypoint) =====
        if "KILL" in custom_data and flight_state != STATE_CRASHED:
            flight_state = STATE_CRASHED
            print(f"{tag} \u26a0 KILL command received — dropping from sky!")

        if flight_state == STATE_CRASHED:
            for m in motors:
                m.setVelocity(0.0)
            prev_altitude = altitude
            prev_pos_x = pos_x
            prev_pos_y = pos_y
            continue

        for part in custom_data.split("|"):
            if part.startswith("WP:"):
                try:
                    coords = part[3:].split(",")
                    wp_x = float(coords[0])
                    wp_y = float(coords[1])
                    mission_x = wp_x
                    mission_y = wp_y
                except Exception:
                    pass

        # ===== IDLE STATE — motors off, waiting for GCS launch =====
        if flight_state == STATE_IDLE:
            # All motors off — drone sits on pad
            for m in motors:
                m.setVelocity(0.0)

            if not idle_announced:
                print(f"{tag} IDLE on pad. Waiting for GCS launch command.")
                idle_announced = True

            # Check for GCS launch command
            if "LAUNCH" in custom_data:
                flight_state = STATE_TAKEOFF
                home_x = pos_x
                home_y = pos_y
                print(f"{tag} ★ GCS LAUNCH command received! Liftoff.")

            # Update previous values but skip all motor logic
            prev_altitude = altitude
            prev_pos_x = pos_x
            prev_pos_y = pos_y
            continue

        # ===== State Machine Logic =====
        if flight_state == STATE_TAKEOFF:
            if abs(TARGET_ALTITUDE - altitude) < ALTITUDE_TOLERANCE:
                stable_counter += 1
            else:
                stable_counter = 0

            if stable_counter >= STABLE_COUNT_THRESHOLD:
                flight_state = STATE_HOVER_WAIT
                hover_wait_start = robot.getTime()
                print(f"{tag} Reached target altitude, hovering for 1 second.")
                
        elif flight_state == STATE_HOVER_WAIT:
            if robot.getTime() - hover_wait_start >= 1.0:
                flight_state = STATE_PATROL
                if mission_x is not None:
                    home_x = mission_x
                    home_y = mission_y
                print(f"{tag} Hover complete, starting patrol to mission location.")
                
        elif flight_state == STATE_PATROL:
            if mission_x is not None:
                home_x = mission_x
                home_y = mission_y

        # ===== Altitude Control (official Mavic2Pro cubic P + velocity damping) =====
        # Faster climb: triple the P gain during takeoff
        p_gain = K_VERTICAL_P * 3.0 if flight_state == STATE_TAKEOFF else K_VERTICAL_P
        
        clamped_diff_altitude = clamp(
            TARGET_ALTITUDE - altitude + K_VERTICAL_OFFSET, -1.0, 1.0
        )
        if prev_altitude is None:
            vertical_speed = 0.0
        else:
            vertical_speed = (altitude - prev_altitude) / dt
        prev_altitude = altitude

        vertical_input = p_gain * (clamped_diff_altitude ** 3) - K_VERTICAL_D * vertical_speed
        
        target_roll = 0.0
        target_pitch = 0.0

        if flight_state == STATE_TAKEOFF and initial_altitude is not None:
            height_above_ground = altitude - initial_altitude
            if height_above_ground < 0.5:
                # Stay parallel to the slope to prevent skids from pivoting and flipping the drone
                target_roll = initial_local_roll
                target_pitch = initial_local_pitch
            elif height_above_ground < 1.5:
                # Smoothly level out as we climb away from the ground
                blend = 1.0 - (height_above_ground - 0.5)
                target_roll = initial_local_roll * blend
                target_pitch = initial_local_pitch * blend

        # ===== Position Hold (active during WAIT and PATROL only) =====
        pitch_disturbance = 0.0
        roll_disturbance = 0.0
        
        # Disable position hold during TAKEOFF to prevent massive oscillations while ascending
        if flight_state in [STATE_HOVER_WAIT, STATE_PATROL] and home_x is not None:
            # Current velocity from GPS
            if prev_pos_x is None:
                vx = 0.0
                vy = 0.0
            else:
                vx = (pos_x - prev_pos_x) / dt
                vy = (pos_y - prev_pos_y) / dt

            # World-frame position error (hold home position)
            x_error = home_x - pos_x
            y_error = home_y - pos_y
            dist_from_home = math.sqrt(x_error**2 + y_error**2)

            # Desired correction velocity (proportional to drift, capped)
            if dist_from_home > 0.05:
                # Base patrol speed is linear. For long distances, add a distance-squared term to travel faster
                # Capped at a maximum cruise speed of 15.0 m/s
                desired_speed = min(15.0, KP_POS_HOLD * dist_from_home + 0.005 * (dist_from_home ** 2))
                dir_x = x_error / dist_from_home
                dir_y = y_error / dist_from_home
                desired_vx = desired_speed * dir_x
                desired_vy = desired_speed * dir_y
            else:
                desired_vx = 0.0
                desired_vy = 0.0

            # Velocity error (world frame)
            vel_err_x = desired_vx - vx
            vel_err_y = desired_vy - vy

            # Transform to body frame
            cos_yaw = math.cos(yaw)
            sin_yaw = math.sin(yaw)
            vel_err_body_x = cos_yaw * vel_err_x + sin_yaw * vel_err_y
            vel_err_body_y = -sin_yaw * vel_err_x + cos_yaw * vel_err_y

            # The velocity controller sets an additive thrust disturbance!
            # body_x (forward/nose) -> pitch disturbance (- is Nose DOWN = forward)
            pitch_disturbance = clamp(-(KP_VEL_HOLD * vel_err_body_x), -MAX_HOLD_DISTURBANCE, MAX_HOLD_DISTURBANCE)
            # body_y (lateral/left) -> roll disturbance (+ is Roll LEFT = left)
            roll_disturbance = clamp(KP_VEL_HOLD * vel_err_body_y, -MAX_HOLD_DISTURBANCE, MAX_HOLD_DISTURBANCE)

        # Update previous position for velocity computation
        prev_pos_x = pos_x
        prev_pos_y = pos_y

        # ===== Attitude Stabilization (OFFICIAL Webots Mavic2Pro) =====
        # Transform World Euler angles to Local Body frame
        # The IMU returns world-aligned roll/pitch. If the drone yaws, these axes no longer 
        # align with the drone's local gyro and motor axes, causing PID inversion and flipping!
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        local_roll = roll * cos_y + pitch * sin_y
        local_pitch = -roll * sin_y + pitch * cos_y
        
        # Standard PID targets 0 (or takeoff slope angle), navigation uses additive disturbance!
        roll_error = local_roll - target_roll
        pitch_error = local_pitch - target_pitch
        
        roll_input = K_ROLL_P * clamp(roll_error, -1.0, 1.0) + (K_ROLL_D * roll_velocity) + roll_disturbance
        pitch_input = K_PITCH_P * clamp(pitch_error, -1.0, 1.0) + (K_PITCH_D * pitch_velocity) + pitch_disturbance
        
        # Calculate yaw error (wrapped to -pi, pi)
        yaw_error = yaw - target_yaw
        while yaw_error > math.pi: yaw_error -= 2.0 * math.pi
        while yaw_error < -math.pi: yaw_error += 2.0 * math.pi
        
        yaw_input = -(K_YAW_P * clamp(yaw_error, -1.0, 1.0) + K_YAW_D * yaw_velocity)

        # ===== Motor Mixing (OFFICIAL Webots Mavic2Pro) =====
        
        # Tilt compensation for thrust (user requested)
        cos_p = math.cos(pitch)
        cos_r = math.cos(roll)
        tilt_comp = 1.0
        if cos_p * cos_r > 0.5:
            # Cap tilt_comp at 1.2 to prevent explosive thrust spikes if tumbling
            tilt_comp = clamp(1.0 / (cos_p * cos_r), 1.0, 1.2)
            
        base_thrust = K_VERTICAL_THRUST * tilt_comp + vertical_input
        
        fl = base_thrust - roll_input + pitch_input - yaw_input
        fr = base_thrust + roll_input + pitch_input + yaw_input
        rl = base_thrust - roll_input - pitch_input + yaw_input
        rr = base_thrust + roll_input - pitch_input - yaw_input

        fl = clamp(fl, 0.0, MAX_MOTOR_VELOCITY)
        fr = clamp(fr, 0.0, MAX_MOTOR_VELOCITY)
        rl = clamp(rl, 0.0, MAX_MOTOR_VELOCITY)
        rr = clamp(rr, 0.0, MAX_MOTOR_VELOCITY)

        motors[0].setVelocity(fl)    # Front left: positive
        motors[1].setVelocity(-fr)   # Front right: negated
        motors[2].setVelocity(-rl)   # Rear left: negated
        motors[3].setVelocity(rr)    # Rear right: positive

        # ===== Camera Gimbal Scan & Stabilization =====
        if camera_pitch_motor:
            # Clamp to prevent physics warnings
            target_p = clamp(CAMERA_PITCH_ANGLE - pitch, -0.5, 0.5)
            camera_pitch_motor.setPosition(target_p)
        if camera_roll_motor:
            # Clamp to prevent physics warnings
            target_r = clamp(-roll, -0.5, 0.5)
            camera_roll_motor.setPosition(target_r)

        camera_scan_angle += CAMERA_SCAN_SPEED * dt
        # The Mavic 2 Pro camera gimbal has physical limits (-1.7 to 1.7 rad)
        # It cannot spin 360 degrees. We must sweep back and forth.
        camera_yaw_target = CAMERA_SCAN_AMPLITUDE * math.sin(camera_scan_angle)
        if camera_yaw_motor:
            camera_yaw_motor.setPosition(camera_yaw_target)

        # ===== Camera & GCS Pipeline (per-drone identity) =====
        if cam_enabled and timestep_count % CAMERA_CAPTURE_INTERVAL == 0:
            prepare_frame_for_gcs(camera, timestep_count)

        # ===== Telemetry Logging (per-drone identity) =====
        if timestep_count % 20 == 0 and flight_state in [STATE_TAKEOFF, STATE_HOVER_WAIT]:
            # Print detailed PID and Motor logs during takeoff to debug tumbling
            print(f"{tag} [DEBUG] Roll: {math.degrees(roll):.2f}° | Pitch: {math.degrees(pitch):.2f}° | "
                  f"V_spd: {vertical_speed:.2f} | r_in: {roll_input:.2f} | p_in: {pitch_input:.2f} | "
                  f"v_in: {vertical_input:.2f} | b_thrust: {base_thrust:.2f} || "
                  f"M_fl: {fl:.1f} | M_fr: {fr:.1f} | M_rl: {rl:.1f} | M_rr: {rr:.1f}")

        if timestep_count % 200 == 0:
            state_names = {
                STATE_IDLE: "IDLE", 
                STATE_TAKEOFF: "TAKEOFF", 
                STATE_HOVER_WAIT: "HOVER", 
                STATE_PATROL: "PATROL",
                STATE_CRASHED: "CRASHED"
            }
            drift = 0.0
            if mission_x is not None:
                drift = math.sqrt((pos_x - mission_x)**2 + (pos_y - mission_y)**2)
            print(f"{tag} [{state_names.get(flight_state, 'UNKNOWN')}] "
                  f"Pos: ({pos_x:.1f}, {pos_y:.1f}, {altitude:.2f}) | "
                  f"Dist to WP: {drift:.2f}m | "
                  f"Roll: {math.degrees(roll):.1f}° | "
                  f"Pitch: {math.degrees(pitch):.1f}° | "
                  f"Yaw: {math.degrees(yaw):.1f}°")

            # ── YOLO detection status in telemetry ──────────────────────────
            if cam_enabled and last_detection is not None:
                dets = last_detection.get("detections", [])
                if dets:
                    det_str = ", ".join(
                        f"{d['class']}@{d['conf']:.2f}" for d in dets
                    )
                    print(f"{tag} 🔥 FIRE DETECTED by YOLO: {det_str}")
                else:
                    print(f"{tag} [YOLO] Camera active — no fire detected in last frame.")


if __name__ == "__main__":
    main()
