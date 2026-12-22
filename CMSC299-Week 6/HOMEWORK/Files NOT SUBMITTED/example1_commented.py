"""Example 1: YOLOv8 object detection in an image and a video.

Run directly in Positron or from a terminal:
    python example1_commented.py

Change the SETTINGS section below to choose image and/or video processing.
Install: python -m pip install ultralytics opencv-python matplotlib
"""

import time
from collections import Counter

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO


# ==============================================================
# SETTINGS: edit these values before running the script.
# No command-line arguments are required (works in Positron).
# ==============================================================
IMAGE_FILE = "classroom4.jpg"   # Image must be in the current working folder.
VIDEO_FILE = "input.mp4"        # Video filename; use "0" for the default webcam.
CONFIDENCE = 0.30              # Minimum confidence required (0.0 to 1.0).
RUN_IMAGE = True               # Set to False to skip Task 1A.
RUN_VIDEO = False              # Set to True when ready for Task 1B.
SHOW_WINDOW = False            # Leave False in Positron/Chromebook Linux.



def detect_image(model, image_file, confidence):
    """Task 1A: detect, annotate, save, and summarize objects in one image."""
    image = cv2.imread(image_file)
    if image is None:
        print('ERROR: Cannot open image:', image_file)
        return

    # YOLO returns a list of results; a single image has one result.
    result = model.predict(image, conf=confidence, verbose=False)[0]
    annotated = result.plot()  # Adds class labels, boxes, and confidence values.

    output_file = 'example1_image_output.jpg'
    if not cv2.imwrite(output_file, annotated):
        print('WARNING: Could not save:', output_file)

    scores = []
    print('\nTASK 1A: IMAGE DETECTION')
    print('Total detected objects:', len(result.boxes))

    for number, box in enumerate(result.boxes, start=1):
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        score = float(box.conf[0])
        coordinates = [int(value) for value in box.xyxy[0].tolist()]
        scores.append(score)
        print(f'{number}. {class_name} (conf: {score:.2f}) at {coordinates}')

    if scores:
        print(f'Average confidence: {sum(scores) / len(scores):.3f}')
    else:
        print('Average confidence: N/A (no detections)')

    # Matplotlib avoids cv2.imshow() errors on some Linux/Chromebook setups.
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title('YOLOv8 Image Detection')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    print('Annotated image saved:', output_file)


def detect_video(model, video_file, confidence, show_window=False):
    """Task 1B: process frames and display per-frame and running statistics."""
    # '0' means the default webcam; otherwise video_file is a filename.
    source = int(video_file) if video_file.isdigit() else video_file
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print('ERROR: Cannot open video:', video_file)
        return

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 20.0  # Fallback if camera/video does not report FPS.

    output_file = 'example1_video_output.mp4'
    codec = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_file, codec, source_fps, (width, height))
    if not writer.isOpened():
        print('ERROR: Cannot create output video.')
        capture.release()
        return

    running_counts = Counter()
    frames_processed = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break  # End of video or failed webcam read.

            start_time = time.perf_counter()
            result = model.predict(frame, conf=confidence, verbose=False)[0]
            annotated = result.plot()

            # Count objects in this frame, then add them to running totals.
            frame_counts = Counter()
            for box in result.boxes:
                class_name = model.names[int(box.cls[0])]
                frame_counts[class_name] += 1
            running_counts.update(frame_counts)

            elapsed = max(time.perf_counter() - start_time, 0.000001)
            processing_fps = 1 / elapsed  # Processing speed, not source-video FPS.
            cv2.putText(annotated, f'Processing FPS: {processing_fps:.1f}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(annotated, f'Objects this frame: {len(result.boxes)}',
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            # Display the five most frequently detected classes so far.
            for index, (class_name, count) in enumerate(running_counts.most_common(5)):
                text = f'{class_name}: {count} detections'
                cv2.putText(annotated, text, (10, 90 + index * 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            writer.write(annotated)
            frames_processed += 1

            # Optional live display; disabled by default for Chromebook Linux.
            if show_window:
                cv2.imshow('YOLO Video (press q to quit)', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        capture.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    print('\nTASK 1B: VIDEO DETECTION')
    print('Frames processed:', frames_processed)
    print('Running detections by class:', dict(running_counts))
    if running_counts:
        print('Most frequent class:', running_counts.most_common(1)[0][0])
    else:
        print('Most frequent class: none')
    print('Annotated video saved:', output_file)
    print('Note: These are detections across frames, not unique tracked objects.')
    print('Pressing q exits only when SHOW_WINDOW is True.')


def main():
    """Load YOLO once, then run the tasks selected in SETTINGS."""
    if not 0 <= CONFIDENCE <= 1:
        print("ERROR: CONFIDENCE must be between 0 and 1.")
        return
    if not RUN_IMAGE and not RUN_VIDEO:
        print("Nothing selected. Set RUN_IMAGE or RUN_VIDEO to True.")
        return

    # YOLOv8n is the small COCO-pretrained model (80 object categories).
    model = YOLO("yolov8n.pt")
    print("Model: YOLOv8n (COCO pretrained)")
    print("Number of classes:", len(model.names))
    print("Model architecture:")
    print(model.model)

    if RUN_IMAGE:
        detect_image(model, IMAGE_FILE, CONFIDENCE)
    if RUN_VIDEO:
        detect_video(model, VIDEO_FILE, CONFIDENCE, SHOW_WINDOW)


if __name__ == "__main__":
    main()
