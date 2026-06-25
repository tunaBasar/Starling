"""
YOLO Fire Detector — Starling Project
======================================
Standalone inference process that runs OUTSIDE Webots using the system Python
(which has ultralytics/numpy/cv2 installed).

Launched automatically by the starling_controller when the selected drone's
camera is active. Reads frames from cam_feed/active.jpg (written by the Webots
controller), runs YOLO inference, and writes results to cam_feed/detections.txt.

Usage (launched automatically by starling_controller.py):
    python yolo_detector.py <model_path> <cam_feed_dir>
"""

import sys
import os
import time
import json

def main():
    if len(sys.argv) < 3:
        print("[YOLO] Usage: yolo_detector.py <model_path> <cam_feed_dir>")
        sys.exit(1)

    model_path  = sys.argv[1]
    cam_feed_dir = sys.argv[2]
    feed_path    = os.path.join(cam_feed_dir, "active.jpg")
    out_path     = os.path.join(cam_feed_dir, "detections.txt")
    out_tmp      = os.path.join(cam_feed_dir, "detections_tmp.txt")
    status_path  = os.path.join(cam_feed_dir, "detector_status.txt")

    print(f"[YOLO] Detector starting...")
    print(f"[YOLO] Model : {model_path}")
    print(f"[YOLO] Feed  : {feed_path}")

    try:
        from ultralytics import YOLO
        import cv2
        import numpy as np
    except ImportError as e:
        print(f"[YOLO] FATAL: Missing dependency — {e}")
        sys.exit(1)

    # Write startup status
    with open(status_path, "w") as f:
        f.write("LOADING")

    try:
        model = YOLO(model_path)
        print(f"[YOLO] Model loaded successfully.")
    except Exception as e:
        print(f"[YOLO] FATAL: Could not load model — {e}")
        with open(status_path, "w") as f:
            f.write(f"ERROR: {e}")
        sys.exit(1)

    with open(status_path, "w") as f:
        f.write("READY")

    print("[YOLO] Detector READY. Watching for frames...")

    last_mtime = 0
    inference_count = 0

    while True:
        # Check if the controller wants us to stop
        stop_path = os.path.join(cam_feed_dir, "detector_stop.flag")
        if os.path.exists(stop_path):
            print("[YOLO] Stop flag detected. Shutting down.")
            os.remove(stop_path)
            with open(status_path, "w") as f:
                f.write("STOPPED")
            break

        # Check for a new frame
        if not os.path.exists(feed_path):
            time.sleep(0.05)
            continue

        try:
            mtime = os.path.getmtime(feed_path)
        except OSError:
            time.sleep(0.05)
            continue

        if mtime <= last_mtime:
            time.sleep(0.033)  # ~30 FPS poll rate
            continue

        last_mtime = mtime

        # Read and run inference
        try:
            frame = cv2.imread(feed_path)
            if frame is None:
                continue

            results = model.predict(
                source=frame,
                conf=0.25,       # confidence threshold
                iou=0.45,        # NMS IoU threshold
                verbose=False,
                device=0         # GPU'ya (ekran kartına) alındı!
            )

            inference_count += 1
            detections = []

            for r in results:
                for box in r.boxes:
                    cls_id   = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    cls_name = model.names[cls_id]
                    xyxy     = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

                    detections.append({
                        "class":  cls_name,
                        "conf":   round(conf_val, 3),
                        "bbox":   [round(v, 1) for v in xyxy]
                    })

            # Log to console
            if detections:
                det_str = ", ".join(
                    f"{d['class']}@{d['conf']:.2f}" for d in detections
                )
                print(f"[YOLO] #{inference_count} FIRE DETECTED: {det_str}")
            else:
                print(f"[YOLO] #{inference_count} No fire detected.")

            # Draw Yolo labels
            annotated_frame = results[0].plot()
            annotated_tmp = os.path.join(cam_feed_dir, "annotated_tmp.jpg")
            annotated_path = os.path.join(cam_feed_dir, "annotated.jpg")
            cv2.imwrite(annotated_tmp, annotated_frame)
            try:
                os.replace(annotated_tmp, annotated_path)
            except Exception:
                pass

            # Write results atomically with retry for Windows file locks
            payload = {
                "frame":      inference_count,
                "timestamp":  time.time(),
                "detections": detections,
                "fire_detected": len(detections) > 0
            }
            for _ in range(3):
                try:
                    with open(out_tmp, "w") as f:
                        json.dump(payload, f)
                    os.replace(out_tmp, out_path)
                    break
                except Exception:
                    time.sleep(0.01)

        except Exception as e:
            print(f"[YOLO] Inference error: {e}")
            time.sleep(0.1)


if __name__ == "__main__":
    main()
