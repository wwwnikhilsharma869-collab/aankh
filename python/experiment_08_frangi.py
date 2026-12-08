
# ============================================================
# OPTITORT-NET
# Experiment 08A: Multiscale Frangi Vesselness Analysis
# Application: Diabetic Retinal Vessel Analysis
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from skimage.filters import frangi

# ============================================================
# 1. PROJECT DIRECTORY
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "dataset" / "original"

OUTPUT = ROOT / "results" / "experiment_08_frangi"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("Project directory:", ROOT)

# ============================================================
# 2. LOAD RETINAL IMAGE
# ============================================================

image_path = INPUT / "01_dr.JPG"

if not image_path.exists():

    if not INPUT.exists():
        raise FileNotFoundError(f"Folder not found: {INPUT}")

    files = sorted([
        p for p in INPUT.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
    ])

    if not files:
        raise FileNotFoundError("No retinal images found.")

    image_path = files[0]

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to read retinal image.")

RGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Image loaded:", image_path.name)
print("Image dimensions:", RGB.shape)

# ============================================================
# 3. GREEN CHANNEL EXTRACTION
# ============================================================

green_uint8 = RGB[:, :, 1]

green = green_uint8.astype(np.float32) / 255.0

# ============================================================
# 4. RETINAL FIELD OF VIEW MASK
# ============================================================

mask_uint8 = (
    RGB.max(axis=2) > 15
).astype(np.uint8)

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (15, 15)
)

mask_uint8 = cv2.morphologyEx(
    mask_uint8,
    cv2.MORPH_CLOSE,
    kernel
)

contours, _ = cv2.findContours(
    mask_uint8,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise ValueError("Retinal field of view not detected.")

largest = max(contours, key=cv2.contourArea)

mask_uint8 = np.zeros_like(mask_uint8)

cv2.drawContours(
    mask_uint8,
    [largest],
    -1,
    1,
    thickness=-1
)

# Remove boundary artifacts

boundary_kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (73, 73)
)

mask_uint8 = cv2.erode(
    mask_uint8,
    boundary_kernel
)

mask = mask_uint8.astype(bool)

if not np.any(mask):
    raise ValueError("Retinal mask is empty.")

# ============================================================
# 5. CLAHE ENHANCEMENT
# ============================================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

clahe_uint8 = clahe.apply(green_uint8)

clahe_image = (
    clahe_uint8.astype(np.float32) / 255.0
)

# ============================================================
# 6. HYBRID ENHANCEMENT
# ============================================================

background = cv2.GaussianBlur(
    clahe_image,
    (0, 0),
    sigmaX=25
)

corrected = clahe_image - background + 0.5

corrected = np.clip(corrected, 0, 1)

smooth = cv2.GaussianBlur(
    corrected,
    (0, 0),
    sigmaX=1.0
)

hybrid = cv2.addWeighted(
    corrected,
    1.5,
    smooth,
    -0.5,
    0
)

hybrid = np.clip(hybrid, 0, 1)

# ============================================================
# 7. FRANGI PARAMETERS
# ============================================================

SIGMAS = [1, 2, 4, 8, 12]

ALPHA = 0.5
BETA = 0.5

# ============================================================
# 8. SINGLE SCALE FRANGI FUNCTION
# ============================================================

def single_scale_frangi(img, sigma):

    V = frangi(
        img,
        sigmas=[sigma],
        alpha=ALPHA,
        beta=BETA,
        gamma=None,
        black_ridges=True,
        mode="reflect"
    )

    V = np.nan_to_num(
        V,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype(np.float32)

    V[~mask] = 0

    return V

# ============================================================
# 9. CORRECTED MULTISCALE FRANGI FUNCTION
# ============================================================

def vesselness(img, sigmas):

    combined = np.zeros(
        img.shape,
        dtype=np.float32
    )

    for sigma in sigmas:

        V = single_scale_frangi(img, sigma)

        combined = np.maximum(combined, V)

    return combined

# ============================================================
# 10. DISPLAY ENHANCEMENT FUNCTION
# ============================================================

def enhance_display(V):

    positive = V[mask & (V > 0)]

    if positive.size == 0:
        return np.zeros_like(V)

    upper = np.percentile(positive, 99)

    D = np.clip(
        V / max(upper, 1e-12),
        0,
        1
    )

    # Gamma-based display enhancement

    D = np.sqrt(D)

    D[~mask] = 0

    return D

# ============================================================
# 11. INDIVIDUAL SIGMA ANALYSIS
# ============================================================

scale_results = {}

print("\nCalculating individual Frangi responses...")

for sigma in SIGMAS:

    print(f"Processing sigma = {sigma}")

    scale_results[sigma] = single_scale_frangi(
        clahe_image,
        sigma
    )

# ============================================================
# 12. MULTISCALE MAXIMUM FUSION
# ============================================================

multi_frangi = np.maximum.reduce(
    [scale_results[s] for s in SIGMAS]
)

print("\nMultiscale fusion completed.")

# ============================================================
# 13. PREPROCESSING COMPARISON
# ============================================================

print("\nProcessing original green channel...")

frangi_original = vesselness(
    green,
    SIGMAS
)

print("Processing CLAHE image...")

frangi_clahe = vesselness(
    clahe_image,
    SIGMAS
)

print("Processing hybrid image...")

frangi_hybrid = vesselness(
    hybrid,
    SIGMAS
)

# ============================================================
# 14. VERIFY MULTISCALE FUSION
# ============================================================

print("\n========== FUSION VERIFICATION ==========")

for sigma in SIGMAS:

    V = scale_results[sigma]

    print(
        f"Sigma = {sigma:2d} | "
        f"Maximum = {V.max():.8f} | "
        f"Mean = {V[mask].mean():.8f}"
    )

print(
    "\nMultiscale maximum:",
    multi_frangi.max()
)

fusion_correct = np.allclose(
    multi_frangi,
    frangi_clahe
)

print("Fusion verification:", fusion_correct)

# ============================================================
# 15. FIGURE 1: MULTISCALE FRANGI ANALYSIS
# ============================================================

fig1, axes = plt.subplots(
    2, 4,
    figsize=(18, 10)
)

axes = axes.ravel()

images = [
    green,
    clahe_image,
    scale_results[1],
    scale_results[2],
    scale_results[4],
    scale_results[8],
    scale_results[12],
    multi_frangi
]

titles = [
    "Original Green",
    "CLAHE",
    "Sigma = 1",
    "Sigma = 2",
    "Sigma = 4",
    "Sigma = 8",
    "Sigma = 12",
    "Multiscale Frangi"
]

for i, (ax, img, title) in enumerate(
    zip(axes, images, titles)
):

    if i >= 2:
        img = enhance_display(img)

    ax.imshow(
        img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(title, fontsize=13)
    ax.axis("off")

fig1.suptitle(
    "Multiscale Frangi Vesselness Analysis",
    fontsize=19
)

fig1.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig1.savefig(
    OUTPUT / "01_multiscale_frangi.png",
    dpi=300,
    bbox_inches="tight"
)

# ============================================================
# 16. FIGURE 2: PREPROCESSING COMPARISON
# ============================================================

fig2, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

comparison_images = [
    green,
    clahe_image,
    hybrid,
    frangi_original,
    frangi_clahe,
    frangi_hybrid
]

comparison_titles = [
    "Original Green",
    "CLAHE",
    "Hybrid Enhancement",
    "Frangi on Original",
    "Frangi on CLAHE",
    "Frangi on Hybrid"
]

for i, (ax, img, title) in enumerate(
    zip(
        axes.ravel(),
        comparison_images,
        comparison_titles
    )
):

    if i >= 3:
        img = enhance_display(img)

    ax.imshow(
        img,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(title, fontsize=14)
    ax.axis("off")

fig2.suptitle(
    "Preprocessing vs Vesselness Response",
    fontsize=19
)

fig2.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig2.savefig(
    OUTPUT / "02_preprocessing_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

# ============================================================
# 17. QUANTITATIVE VESSELNESS ANALYSIS
# ============================================================

records = []

def calculate_metrics(name, V):

    pixels = V[mask]

    return {
        "Method": name,
        "Maximum_Response": float(np.max(pixels)),
        "Mean_Response": float(np.mean(pixels)),
        "Standard_Deviation": float(np.std(pixels)),
        "P99_Response": float(
            np.percentile(pixels, 99)
        ),
        "Vesselness_Energy": float(
            np.mean(pixels ** 2)
        )
    }

for sigma in SIGMAS:

    records.append(
        calculate_metrics(
            f"Sigma_{sigma}",
            scale_results[sigma]
        )
    )

records.append(
    calculate_metrics(
        "Multiscale",
        multi_frangi
    )
)

records.append(
    calculate_metrics(
        "Frangi_Original",
        frangi_original
    )
)

records.append(
    calculate_metrics(
        "Frangi_CLAHE",
        frangi_clahe
    )
)

records.append(
    calculate_metrics(
        "Frangi_Hybrid",
        frangi_hybrid
    )
)

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "frangi_metrics.csv",
    index=False
)

print("\n========== QUANTITATIVE RESULTS ==========")

print(df.to_string(index=False))

# ============================================================
# 18. FIGURE 3: QUANTITATIVE GRAPHS
# ============================================================

fig3, axes = plt.subplots(
    2, 2,
    figsize=(16, 10)
)

metrics = [
    "Maximum_Response",
    "Mean_Response",
    "Standard_Deviation",
    "Vesselness_Energy"
]

graph_titles = [
    "Maximum Vesselness Response",
    "Mean Vesselness Response",
    "Vesselness Standard Deviation",
    "Mean Squared Vesselness"
]

for ax, metric, title in zip(
    axes.ravel(),
    metrics,
    graph_titles
):

    ax.bar(
        df["Method"],
        df[metric]
    )

    ax.set_title(title)

    ax.tick_params(
        axis="x",
        labelrotation=45
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

fig3.suptitle(
    "Quantitative Frangi Vesselness Analysis",
    fontsize=18
)

fig3.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig3.savefig(
    OUTPUT / "03_quantitative_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

# ============================================================
# 19. SAVE VESSELNESS IMAGES
# ============================================================

def save_vesselness(name, V):

    display = enhance_display(V)

    output_image = np.round(
        display * 255
    ).astype(np.uint8)

    cv2.imwrite(
        str(OUTPUT / f"{name}.png"),
        output_image
    )

    # Preserve original numerical response
    np.save(
        OUTPUT / f"{name}.npy",
        V
    )

for sigma in SIGMAS:

    save_vesselness(
        f"frangi_sigma_{sigma}",
        scale_results[sigma]
    )

save_vesselness(
    "multiscale_frangi",
    multi_frangi
)

save_vesselness(
    "frangi_original",
    frangi_original
)

save_vesselness(
    "frangi_clahe",
    frangi_clahe
)

save_vesselness(
    "frangi_hybrid",
    frangi_hybrid
)

cv2.imwrite(
    str(OUTPUT / "retinal_mask.png"),
    mask_uint8 * 255
)

# ============================================================
# 20. COMPLETION
# ============================================================

print("\n==========================================")

print("Experiment 08A Completed Successfully")

print("Fusion verification:", fusion_correct)

print("Results saved in:", OUTPUT)

print("==========================================")

plt.show()
