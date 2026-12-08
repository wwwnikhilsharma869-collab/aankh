
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Project directory
ROOT = Path(r"C:\Users\wwwni\Documents\OptiTort-Net")

# Create output folders
(ROOT / "dataset/degraded").mkdir(parents=True, exist_ok=True)
(ROOT / "results/graphs").mkdir(parents=True, exist_ok=True)
(ROOT / "results/metrics").mkdir(parents=True, exist_ok=True)

# Read original image
image = cv2.imread(
    str(ROOT / "dataset/original/01_dr.JPG")
)

if image is None:
    raise FileNotFoundError("Retinal image not found")

# Extract green channel
green = image[:, :, 1]

# Gaussian PSF parameters
sigma = 2.0
size = 25

# Generate coordinate grid
x = np.arange(-(size // 2), size // 2 + 1)
X, Y = np.meshgrid(x, x)

# Calculate Gaussian PSF
PSF = np.exp(-(X**2 + Y**2) / (2 * sigma**2))

# Normalize PSF
PSF = PSF / np.sum(PSF)

# Apply optical convolution
blurred = cv2.filter2D(
    green, -1, PSF,
    borderType=cv2.BORDER_REPLICATE
)

# Print results
print("Image dimensions:", green.shape)
print("PSF size:", PSF.shape)
print("Sigma:", sigma)
print("PSF sum:", np.sum(PSF))
print("FWHM:", 2.35482 * sigma, "pixels")

# Plot results
fig = plt.figure(figsize=(14, 10))

ax1 = fig.add_subplot(2, 2, 1)
ax1.imshow(green, cmap="gray", vmin=0, vmax=255)
ax1.set_title("Original Green Channel")
ax1.axis("off")

ax2 = fig.add_subplot(2, 2, 2)
ax2.imshow(blurred, cmap="gray", vmin=0, vmax=255)
ax2.set_title("Optically Blurred Image")
ax2.axis("off")

ax3 = fig.add_subplot(2, 2, 3)
ax3.imshow(PSF, cmap="hot")
ax3.set_title("2D Gaussian PSF")

ax4 = fig.add_subplot(2, 2, 4, projection="3d")
ax4.plot_surface(X, Y, PSF, cmap="viridis")
ax4.set_title("3D Gaussian PSF")
ax4.set_xlabel("X")
ax4.set_ylabel("Y")
ax4.set_zlabel("Intensity")

plt.tight_layout()

# Save blurred image
cv2.imwrite(
    str(ROOT / "dataset/degraded/blurred_sigma2.png"),
    blurred
)

# Save mathematical PSF matrix
np.save(
    ROOT / "results/metrics/PSF_sigma2.npy",
    PSF
)

# Save research figure
plt.savefig(
    ROOT / "results/graphs/experiment_03_PSF.png",
    dpi=300
)

print("PSF Experiment Completed Successfully")

plt.show()
