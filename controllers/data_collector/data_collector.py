import os
import random
import math
import sys
from controller import Supervisor

# Constants
TARGET_IMAGES = 1000
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "images", "negativesamples"))

def euler_to_axis_angle(roll, pitch, yaw):
    # Conversion from euler angles (roll, pitch, yaw) to Webots axis-angle format
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    q_w = cr * cp * cy + sr * sp * sy
    q_x = sr * cp * cy - cr * sp * sy
    q_y = cr * sp * cy + sr * cp * sy
    q_z = cr * cp * sy - sr * sp * cy

    angle = 2.0 * math.acos(max(-1.0, min(1.0, q_w)))
    
    s = math.sqrt(1.0 - q_w * q_w)
    if s < 0.001:
        x, y, z = 1.0, 0.0, 0.0
    else:
        x = q_x / s
        y = q_y / s
        z = q_z / s
        
    return [x, y, z, angle]

def main():
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    
    camera = robot.getDevice("cam")
    camera.enable(timestep)
    
    self_node = robot.getSelf()
    translation_field = self_node.getField("translation")
    rotation_field = self_node.getField("rotation")
    
    print("[Data Collector] Started negative sample collection.")
    
    count = 0
    # Wait a few timesteps to let physics settle and camera initialize
    for _ in range(10):
        robot.step(timestep)
        
    while robot.step(timestep) != -1:
        # Every 5 timesteps, take a picture and move
        if robot.getTime() % (5 * (timestep / 1000.0)) < (timestep / 1000.0):
            # Capture the previous frame
            if count > 0:
                filename = os.path.join(OUTPUT_DIR, f"neg_{count:04d}.jpg")
                camera.saveImage(filename, 100)
                print(f"[Data Collector] Saved {filename} ({count}/{TARGET_IMAGES})")
                
            if count > TARGET_IMAGES:
                print(f"[Data Collector] Finished collecting {TARGET_IMAGES} images. Stopping simulation.")
                robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
                break
                
            # For the FIRST 600 images, spawn anywhere and LOOK AT the center of the forest
            if count <= 600:
                x = random.uniform(-160.0, 160.0)
                y = random.uniform(-160.0, 160.0)
                z = random.uniform(15.0, 80.0) # Sometimes close-up, sometimes distant
                
                # Keep target well inside the map boundaries
                target_x = random.uniform(-100.0, 100.0)
                target_y = random.uniform(-100.0, 100.0)
            else:
                # For the LAST 400 images, spawn around the buildings and LOOK AT them
                x = random.uniform(-190.0, -120.0)
                y = random.uniform(-200.0, -120.0)
                z = random.uniform(15.0, 60.0) # Sometimes close-up, sometimes distant
                
                target_x = random.uniform(-165.0, -140.0) # Coordinates of the buildings
                target_y = random.uniform(-185.0, -145.0)
            
            translation_field.setSFVec3f([x, y, z])
            
            # Bulletproof Mathematical "Look-At" Vector
            dx = target_x - x
            dy = target_y - y
            # Terrain height varies between 0 and 20, add slight randomization
            target_z = random.uniform(5.0, 20.0)
            dz = target_z - z 
            
            length_v = math.sqrt(dx*dx + dy*dy + dz*dz)
            vx = dx / length_v
            vy = dy / length_v
            vz = dz / length_v
            
            # Drone Camera natively points FORWARD (+X), F = [1, 0, 0]. 
            # Rotation axis A = F x V = [1, 0, 0] x [vx, vy, vz] = [0, -vz, vy]
            length_a = math.sqrt((-vz)*(-vz) + vy*vy)
            if length_a < 0.001:
                # If pointing straight along X axis
                if vx > 0:
                    rot = [0.0, 1.0, 0.0, 0.0]
                else:
                    rot = [0.0, 1.0, 0.0, 3.14159]
            else:
                ax = 0.0
                ay = -vz / length_a
                az = vy / length_a
                angle = math.acos(max(-1.0, min(1.0, vx)))
                rot = [ax, ay, az, angle]
                
            rotation_field.setSFRotation(rot)
            
            count += 1

if __name__ == "__main__":
    main()
