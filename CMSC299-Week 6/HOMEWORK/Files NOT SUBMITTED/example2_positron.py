"""Example 2: IoU Calculation and Evaluation (15 points).

Task 2A: Calculate IoU for two bounding boxes (8 points).
Task 2B: Evaluate YOLO detections against 3-5 manually labeled boxes (7 points).

Edit IMAGE_FILE and GROUND_TRUTH before running Task 2B.
"""

import cv2
import torch

# Prevent repeated NNPACK warnings on unsupported Chromebook CPUs.
torch.backends.nnpack.set_flags(False)

from ultralytics import YOLO


# ============================================================
# SETTINGS (Positron-friendly: no command-line arguments)
# ============================================================
IMAGE_FILE = "classroom4.jpg"
CONFIDENCE_THRESHOLD = 0.30
IOU_THRESHOLD = 0.50
RUN_TASK_2A = True
RUN_TASK_2B = True

# TASK 2B: Enter 3-5 REAL, manually checked boxes for IMAGE_FILE.
# Each entry must be [class_name, x1, y1, x2, y2].
# Coordinates are pixel positions, not percentages.
# Do not copy sample coordinates from a different image.
GROUND_TRUTH = [
    # ["person", 20, 30, 120, 220],
    # ["person", 140, 15, 300, 235],
    # ["person", 320, 10, 420, 230],
]


# ============================================================
# TASK 2A: IoU IMPLEMENTATION (8 points)
# ============================================================
def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two bounding boxes.

    Args:
        box1: [x1, y1, x2, y2] - ground truth box
        box2: [x1, y1, x2, y2] - predicted box

    Returns:
        iou: float between 0 and 1
    """
    # 1. Intersection rectangle coordinates.
    left = max(box1[0], box2[0])
    top = max(box1[1], box2[1])
    right = min(box1[2], box2[2])
    bottom = min(box1[3], box2[3])

    # max(0, ...) handles boxes that do not overlap.
    intersection_width = max(0, right - left)
    intersection_height = max(0, bottom - top)
    intersection_area = intersection_width * intersection_height

    # 2. Individual areas and union. Negative coordinates are valid.
    width1 = max(0, box1[2] - box1[0])
    height1 = max(0, box1[3] - box1[1])
    width2 = max(0, box2[2] - box2[0])
    height2 = max(0, box2[3] - box2[1])
    area1 = width1 * height1
    area2 = width2 * height2
    union_area = area1 + area2 - intersection_area

    # 3. Avoid division by zero and return valid IoU.
    if union_area <= 0:
        return 0.0
    iou = intersection_area / union_area
    return max(0.0, min(1.0, iou))


def test_task_2a():
    print("\n========== TASK 2A: IoU IMPLEMENTATION ==========")
    examples = [
        ("Identical boxes", [0, 0, 100, 100], [0, 0, 100, 100]),
        ("Partial overlap", [0, 0, 100, 100], [50, 50, 150, 150]),
        ("No overlap", [0, 0, 20, 20], [30, 30, 50, 50]),
        ("Zero-area box", [5, 5, 5, 20], [0, 0, 30, 30]),
        ("Negative coordinates", [-20, -20, 20, 20], [-10, -10, 30, 30]),
    ]
    for label, box1, box2 in examples:
        print(f"{label}: IoU = {calculate_iou(box1, box2):.3f}")


# ============================================================
# TASK 2B: DETECTION EVALUATION (7 points)
# ============================================================
def evaluate_detections(predictions, ground_truth, threshold=0.50):
    """Match each YOLO prediction to at most one ground-truth object."""
    matched_ground_truth = set()
    tp = 0
    fp = 0

    # Check higher-confidence predictions first.
    predictions.sort(key=lambda item: item[2], reverse=True)

    for class_name, predicted_box, confidence in predictions:
        best_iou = 0.0
        best_gt_index = -1

        # Find highest-IoU unmatched ground truth of the same class.
        for index, gt in enumerate(ground_truth):
            gt_class = gt[0]
            gt_box = gt[1:5]
            if index in matched_ground_truth or class_name != gt_class:
                continue
            iou = calculate_iou(gt_box, predicted_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = index

        if best_gt_index >= 0 and best_iou >= threshold:
            tp += 1
            matched_ground_truth.add(best_gt_index)
            print(f"TP: {class_name}, confidence={confidence:.2f}, IoU={best_iou:.3f}")
        else:
            fp += 1
            print(f"FP: {class_name}, confidence={confidence:.2f}, best IoU={best_iou:.3f}")

    # Ground-truth objects not matched to any prediction are false negatives.
    fn = len(ground_truth) - len(matched_ground_truth)
    for index, gt in enumerate(ground_truth):
        if index not in matched_ground_truth:
            print(f"FN: missed {gt[0]} at {gt[1:5]}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    print("\nEVALUATION RESULTS")
    print(f"True Positives (TP): {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"Precision = {tp} / ({tp} + {fp}) = {precision:.3f}")
    print(f"Recall    = {tp} / ({tp} + {fn}) = {recall:.3f}")
    print("Interpretation: Precision measures how many predictions were correct.")
    print("Recall measures how many ground-truth objects YOLO found.")
    return tp, fp, fn, precision, recall


def run_task_2b():
    print("\n========== TASK 2B: DETECTION EVALUATION ==========")
    if not 3 <= len(GROUND_TRUTH) <= 5:
        print("Task 2B needs 3-5 manually verified ground-truth boxes.")
        print("Edit GROUND_TRUTH near the top of the script, then rerun.")
        return

    image = cv2.imread(IMAGE_FILE)
    if image is None:
        print("ERROR: Could not open image:", IMAGE_FILE)
        return

    model = YOLO("yolov8n.pt")
    result = model.predict(image, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

    predictions = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        coordinates = box.xyxy[0].tolist()
        confidence = float(box.conf[0])
        predictions.append((class_name, coordinates, confidence))

    print("Image:", IMAGE_FILE)
    print("Ground-truth objects:", len(GROUND_TRUTH))
    print("YOLO predictions:", len(predictions))
    print("IoU match threshold:", IOU_THRESHOLD)
    evaluate_detections(predictions, GROUND_TRUTH, IOU_THRESHOLD)

    # Save annotated predictions without opening a Qt/Wayland window.
    output_file = "example2_yolo_predictions.jpg"
    cv2.imwrite(output_file, result.plot())
    print("Annotated predictions saved:", output_file)


def main():
    if RUN_TASK_2A:
        test_task_2a()
    if RUN_TASK_2B:
        run_task_2b()


if __name__ == "__main__":
    main()
