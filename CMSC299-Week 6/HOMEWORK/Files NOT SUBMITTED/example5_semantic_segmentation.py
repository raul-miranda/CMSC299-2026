"""Part B, Example 5: Basic Semantic Segmentation (Tasks 5A and 5B).

Run in Positron with the same Python environment used for YOLO.
Install if needed: python -m pip install torch torchvision pillow matplotlib numpy
The first run may download pretrained weights (internet required).
"""
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
from torchvision.models.segmentation import (
    deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
)

# ==================== SETTINGS ====================
IMAGE_FILE = "street.jpg"  # Change to your own street-scene image filename
OUTPUT_FOLDER = "example5_results"
ALPHA = 0.45
# To save memory on a Chromebook, resize the longer side to at most 640 pixels.
MAX_IMAGE_SIDE = 640


def main():
    output_dir = Path(OUTPUT_FOLDER)
    output_dir.mkdir(exist_ok=True)

    # ==================== TASK 5A: PRETRAINED SEGMENTATION ====================
    print("\n========== TASK 5A: SEMANTIC SEGMENTATION ==========")

    # 1. Load pretrained semantic segmentation model and list supported classes.
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    classes = list(weights.meta["categories"])
    print("Model: DeepLabV3-ResNet50")
    print("Task: Semantic segmentation (one class label per pixel)")
    print("Number of classes:", len(classes))
    for index, name in enumerate(classes):
        print(f"  {index:2d}: {name}")

    # Use CPU for compatibility with the Chromebook.
    device = torch.device("cpu")
    model = deeplabv3_resnet50(weights=weights).to(device)
    model.eval()

    # 2. Load image and optionally resize to reduce CPU processing time.
    image_path = Path(IMAGE_FILE)
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}. Set IMAGE_FILE to a real image path."
        )
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    image_array = np.array(image)
    height, width = image_array.shape[:2]
    print(f"\nImage: {image_path} ({width} x {height})")

    # Apply the normalization and resizing expected by the pretrained weights.
    preprocess = weights.transforms()
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    # Inference: out has shape [1, number_of_classes, H, W].
    with torch.inference_mode():
        out = model(input_tensor)["out"]

    # Resize predictions to the image's exact pixel dimensions.
    out = torch.nn.functional.interpolate(
        out, size=(height, width), mode="bilinear", align_corners=False
    )
    class_mask = out.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    # Save the numeric class label at every pixel as a NumPy array.
    np.save(output_dir / "class_label_mask.npy", class_mask)

    # 3. Create a stable color for each class. Class 0 (background) is dark gray.
    rng = np.random.default_rng(12)
    colors = rng.integers(40, 256, size=(len(classes), 3), dtype=np.uint8)
    colors[0] = [55, 55, 55]
    color_mask = colors[class_mask]
    overlay = (
        (1 - ALPHA) * image_array.astype(float)
        + ALPHA * color_mask.astype(float)
    ).astype(np.uint8)

    Image.fromarray(color_mask).save(output_dir / "color_segmentation_mask.png")
    Image.fromarray(overlay).save(output_dir / "segmentation_overlay.png")

    detected_ids, counts = np.unique(class_mask, return_counts=True)
    total_pixels = width * height

    # Side-by-side comparison plus a legend for detected classes.
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    axes[0].imshow(image_array)
    axes[0].set_title("Original image")
    axes[1].imshow(color_mask)
    axes[1].set_title("Semantic segmentation mask")
    axes[2].imshow(overlay)
    axes[2].set_title("Segmentation overlay")
    for ax in axes:
        ax.axis("off")

    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor=colors[int(i)] / 255.0, label=classes[int(i)])
        for i in detected_ids
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    fig.savefig(output_dir / "side_by_side_comparison.png", dpi=150)
    plt.close(fig)

    # ==================== TASK 5B: SEGMENTATION ANALYSIS ====================
    print("\n========== TASK 5B: PIXEL STATISTICS ==========")
    print(f"{'Class':<20} {'Pixels':>12} {'Percent':>12}")
    print("-" * 46)

    rows = []
    for class_id, count in zip(detected_ids, counts):
        class_name = classes[int(class_id)]
        percent = 100.0 * int(count) / total_pixels
        rows.append((class_name, int(count), percent))
        print(f"{class_name:<20} {int(count):>12,} {percent:>11.2f}%")

    with open(output_dir / "pixel_statistics.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Class", "Pixel Count", "Percent of Image"])
        for name, count, percent in rows:
            writer.writerow([name, count, round(percent, 2)])

    # Horizontal bar chart of image area occupied by each detected class.
    fig, ax = plt.subplots(figsize=(9, max(4, len(rows) * 0.55)))
    names = [r[0] for r in rows]
    percentages = [r[2] for r in rows]
    ax.barh(names, percentages)
    ax.set_xlabel("Percent of image (%)")
    ax.set_title("Semantic segmentation: pixel percentages by class")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_dir / "pixel_percentages_chart.png", dpi=150)
    plt.close(fig)

    # Quality assessment is visual, not automatically verifiable from predictions.
    print("\n========== TASK 5B: QUALITY ASSESSMENT ==========")
    print("Inspect side_by_side_comparison.png and record:")
    print("  1. Two or three regions that were segmented accurately.")
    print("  2. Two or three regions that were inaccurate or missed.")
    print("  3. Likely reasons: shadows, small objects, occlusion, blur,")
    print("     or objects outside the model's supported classes.")
    print("  4. Improvements: higher-resolution image, better lighting,")
    print("     domain-specific fine-tuning, or a different model.")
    print("IMPORTANT: DeepLabV3 here uses VOC-style classes, not a full")
    print("street-scene label set (e.g., road, sidewalk, sky).")
    print("\nFiles saved in:", output_dir.resolve())


if __name__ == "__main__":
    main()
