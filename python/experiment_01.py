
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Image path
image_path = ROOT / "dataset/original/01_dr.JPG"

# Read image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Retinal image not found!")

# Convert BGR to RGB
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Extract individual channels
red = rgb[:, :, 0]
green = rgb[:, :, 1]
blue = rgb[:, :, 2]

# Convert to grayscale
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

# Print image information
print("Image loaded successfully")
print("Image shape:", rgb.shape)
print("Height:", rgb.shape[0])
print("Width:", rgb.shape[1])
print("Channels:", rgb.shape[2])
print("Data type:", rgb.dtype)

# Display results
fig, ax = plt.subplots(2, 3, figsize=(15, 10))

ax[0, 0].imshow(rgb)
ax[0, 0].set_title("Original Retinal Image")

ax[0, 1].imshow(red, cmap="gray", vmin=0, vmax=255)
ax[0, 1].set_title("Red Channel")

ax[0, 2].imshow(green, cmap="gray", vmin=0, vmax=255)
ax[0, 2].set_title("Green Channel")

ax[1, 0].imshow(blue, cmap="gray", vmin=0, vmax=255)
ax[1, 0].set_title("Blue Channel")

ax[1, 1].imshow(gray, cmap="gray", vmin=0, vmax=255)
ax[1, 1].set_title("Grayscale Image")

# RGB intensity histogram
ax[1, 2].hist(red.ravel(), bins=256,
              range=(0, 256), color="red", alpha=0.5)

ax[1, 2].hist(green.ravel(), bins=256,
              range=(0, 256), color="green", alpha=0.5)

ax[1, 2].hist(blue.ravel(), bins=256,
              range=(0, 256), color="blue", alpha=0.5)

ax[1, 2].set_title("RGB Intensity Histogram")
ax[1, 2].set_xlabel("Pixel Intensity")
ax[1, 2].set_ylabel("Frequency")

for a in ax.flat[:5]:
    a.axis("off")

plt.tight_layout()

# Create output folders
graph_folder = ROOT / "results/graphs"
graph_folder.mkdir(parents=True, exist_ok=True)

enhanced_folder = ROOT / "results/enhanced"
enhanced_folder.mkdir(parents=True, exist_ok=True)

# Save research figure
plt.savefig(
    graph_folder / "experiment_01_RGB.png",
    dpi=300
)

# Save individual channels
cv2.imwrite(str(enhanced_folder / "red.png"), red)
cv2.imwrite(str(enhanced_folder / "green.png"), green)
cv2.imwrite(str(enhanced_folder / "blue.png"), blue)
cv2.imwrite(str(enhanced_folder / "gray.png"), gray)

print("All results saved successfully!")

plt.show()
