"""Homework Part A, Example 3: count people crossing a horizontal line using YOLO tracking."""
from pathlib import Path
import cv2
import torch
torch.backends.nnpack.set_flags(False)
from ultralytics import YOLO


# SETTINGS: change these before running in Positron.
VIDEO_FILE = "input.mp4"  # Or "0" for the default webcam
LINE_FRACTION = 0.5       # Horizontal counting line at half the frame height
SHOW_WINDOW = False       # False for Chromebook / Positron

def main():
    source = int(VIDEO_FILE) if VIDEO_FILE.isdigit() else VIDEO_FILE
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError('Cannot open video source')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    line_y = int(height * LINE_FRACTION)
    output = Path('example3_people_counter.mp4')
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('Cannot write output video')
    model = YOLO('yolov8n.pt')
    previous_side = {}
    last_seen = {}
    counted_crossings = set()
    down = 0
    up = 0
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            results = model.track(frame, persist=True, classes=[0], conf=.3, tracker='bytetrack.yaml', verbose=False)[0]
            annotated = results.plot()
            cv2.line(annotated, (0, line_y), (width, line_y), (0, 255, 255), 2)
            if results.boxes is not None and results.boxes.id is not None:
                for box in results.boxes:
                    if box.id is None:
                        continue
                    track_id = int(box.id[0])
                    x1, y1, x2, y2 = [int(x) for x in box.xyxy[0].tolist()]
                    # Use the bottom center of the box (approximate foot position).
                    foot_y = y2
                    side = -1 if foot_y < line_y else 1
                    if track_id in previous_side and previous_side[track_id] != side:
                        direction = 'down' if side == 1 else 'up'
                        # Count each ID at most once in each direction.
                        key = (track_id, direction)
                        if key not in counted_crossings:
                            counted_crossings.add(key)
                            if direction == 'down':
                                down += 1
                            else:
                                up += 1
                    previous_side[track_id] = side
                    last_seen[track_id] = frame_index
            # Remove stale tracking state; the tracker itself manages ID assignment.
            for track_id in list(last_seen):
                if frame_index - last_seen[track_id] > 90:
                    del last_seen[track_id]
                    previous_side.pop(track_id, None)
            cv2.putText(annotated, f'Down: {down}  Up: {up}  Net: {down - up}', (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
            writer.write(annotated)
            if SHOW_WINDOW:
                cv2.imshow('People counter (q to quit)', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        writer.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()
    print(f'Frames: {frame_index}, down: {down}, up: {up}, net: {down-up}')
    print('Saved:', output)
    print('Counts are approximate; tracking ID switches and occlusion can cause errors.')


if __name__ == '__main__':
    main()
