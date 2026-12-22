# Exercise 1B: Draw Bounding Boxes with YOLO
# Detect objects in classroom.jpg, draw labels and boxes, print statistics,
# and save the annotated image as classroom_annotated.jpg.

import os
from collections import Counter

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO


# --------------------------------------------------
# 1. Set up the model and image
# --------------------------------------------------

image_path = "classroom.jpg"
output_path = "classroom_annotated.jpg"
confidence_threshold = 0.25

if not os.path.exists(image_path):
    raise FileNotFoundError(
        f"Could not find '{image_path}'. "
        "Place classroom.jpg in the same folder as this script."
    )

# Load the image with OpenCV.
image = cv2.imread(image_path)

if image is None:
    raise ValueError(f"OpenCV could not read the image: {image_path}")

# OpenCV stores image dimensions as height, width, channels.
image_height, image_width = image.shape[:2]

# Keep the original image unchanged and draw on a copy.
annotated_image = image.copy()

# Load the pretrained YOLOv8 nano model.
model = YOLO("yolov8n.pt")

# Run object detection on the image using the CPU.
results = model.predict(
    source=image_path,
    conf=confidence_threshold,
    device="cpu",
    verbose=False
)

result = results[0]
boxes = result.boxes

# --------------------------------------------------
# 2. Draw a green box and a label for every detection
# --------------------------------------------------

class_counts = Counter()
confidence_scores = []

# Green in OpenCV's BGR color format.
green = (0, 255, 0)
white = (255, 255, 255)

for box in boxes:
    # Convert bounding-box tensor to four integer pixel coordinates.
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

    class_id = int(box.cls[0].item())
    class_name = model.names[class_id]
    confidence = float(box.conf[0].item())

    class_counts[class_name] += 1
    confidence_scores.append(confidence)

    # Draw the bounding box.
    cv2.rectangle(
        annotated_image,
        (x1, y1),
        (x2, y2),
        green,
        thickness=2
    )

    # Prepare the label text.
    label = f"{class_name}: {confidence:.2f}"

    # Calculate the size of the label background.
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text_thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, text_thickness
    )

    # Place the label above the box when possible.
    label_top = y1 - text_height - baseline - 8
    if label_top < 0:
        label_top = y1

    label_bottom = label_top + text_height + baseline + 8
    label_right = min(x1 + text_width + 8, image_width - 1)

    # Draw a filled green background behind the label.
    cv2.rectangle(
        annotated_image,
        (x1, label_top),
        (label_right, label_bottom),
        green,
        thickness=-1
    )

    # Draw the label text in white.
    text_y = label_top + text_height + 2
    cv2.putText(
        annotated_image,
        label,
        (x1 + 4, text_y),
        font,
        font_scale,
        white,
        text_thickness,
        lineType=cv2.LINE_AA
    )

# --------------------------------------------------
# 3. Display detection statistics
# --------------------------------------------------

total_detections = len(boxes)

if confidence_scores:
    average_confidence = sum(confidence_scores) / len(confidence_scores)
else:
    average_confidence = 0.0

print("=== Detection Statistics ===")
print(f"Image dimensions: {image_width}x{image_height}")
print(f"Total detections: {total_detections}")

print("\nObjects by class:")
if class_counts:
    for class_name, count in sorted(class_counts.items()):
        print(f"{class_name}: {count}")
else:
    print("No objects detected.")

print(f"\nAverage confidence: {average_confidence:.3f}")

# --------------------------------------------------
# 4. Save the annotated image
# --------------------------------------------------

saved = cv2.imwrite(output_path, annotated_image)

if not saved:
    raise OSError(f"Could not save the annotated image to '{output_path}'.")

print(f"\n✓ Annotated image saved as '{output_path}'")

# --------------------------------------------------
# 5. Display the annotated image
# --------------------------------------------------
# Matplotlib works well in Positron notebooks, where cv2.imshow()
# may not open a separate window.

annotated_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 8))
plt.imshow(annotated_rgb)
plt.title("YOLOv8 Object Detection - Exercise 1B")
plt.axis("off")
plt.tight_layout()
plt.show()

# If you run this script from a desktop terminal with GUI support and
# specifically need an OpenCV window, you can use the lines below instead.
# cv2.imshow("YOLOv8 Object Detection", annotated_image)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
