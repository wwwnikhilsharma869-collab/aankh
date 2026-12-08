import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "dataset" / "original"
OUTPUT = ROOT / "dataset" / "enhanced"
GRAPHS = ROOT / "results" / "graphs"

OUTPUT.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)

# Load retinal image
I = cv2.imread(str(INPUT / "01_dr.JPG"))

if I is None:
    raise FileNotFoundError("Retinal image not found")

# Extract green channel
G = I[:, :, 1]

# 1. Histogram Equalization
HE = cv2.equalizeHist(G)

# 2. CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

CLAHE = clahe.apply(G)

# 3. Gamma Correction
gamma = 0.7

Gamma = np.uint8(
    255 * (G / 255.0) ** gamma
)

# 4. Gaussian Filtering
Gaussian = cv2.GaussianBlur(G, (5, 5), 1)

# 5. Unsharp Masking
Unsharp = cv2.addWeighted(
    G, 1.5, Gaussian, -0.5, 0
)

# 6. Background Correction
background = cv2.GaussianBlur(
    G.astype(np.float32), (0, 0), 30
)

Corrected = G.astype(np.float32) - background

Corrected = np.clip(
    Corrected + 128, 0, 255
).astype(np.uint8)

# Approximate retinal field of view
mask = G > 10

for img in [HE, CLAHE, Gamma,
            Gaussian, Unsharp, Corrected]:
    img[~mask] = 0

# Store results
images = {
    "Original Green": G,
    "Histogram Equalization": HE,
    "CLAHE": CLAHE,
    "Gamma Correction": Gamma,
    "Gaussian Filtering": Gaussian,
    "Unsharp Masking": Unsharp,
    "Background Correction": Corrected
}

# Display results
plt.figure(figsize=(16, 10))

for i, (name, img) in enumerate(images.items()):

    plt.subplot(2, 4, i + 1)
    plt.imshow(img, cmap="gray",
               vmin=0, vmax=255)
    plt.title(name)
    plt.axis("off")

    filename = name.lower().replace(" ", "_")

    cv2.imwrite(
        str(OUTPUT / f"01_dr_{filename}.png"),
        img
    )

plt.suptitle("Retinal Image Enhancement Analysis")
plt.tight_layout()

plt.savefig(
    GRAPHS / "experiment_07_enhancement.png",
    dpi=300
)

print("Experiment 07 Completed Successfully")

plt.show()