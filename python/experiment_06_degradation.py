
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from skimage.metrics import structural_similarity


# ==========================================
# EXPERIMENT 06: OPTICAL DEGRADATION
# OptiTort-Net Research Project
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "dataset" / "original"
OUTPUT = ROOT / "dataset" / "degraded"
GRAPHS = ROOT / "results" / "graphs"
METRICS = ROOT / "results" / "metrics"

for folder in [OUTPUT, GRAPHS, METRICS]:
    folder.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


# ==========================================
# 1. GAUSSIAN BLUR
# ==========================================

def gaussian_blur(image, sigma):

    return cv2.GaussianBlur(
        image, (0, 0), sigmaX=sigma
    )


# ==========================================
# 2. MOTION BLUR
# ==========================================

def motion_blur(image, size=15):

    kernel = np.zeros((size, size), np.float32)

    kernel[size // 2, :] = 1.0 / size

    return cv2.filter2D(image, -1, kernel)


# ==========================================
# 3. GAUSSIAN NOISE
# ==========================================

def gaussian_noise(image, sigma=0.03):

    noise = rng.normal(
        0, sigma, image.shape
    ).astype(np.float32)

    return np.clip(image + noise, 0, 1)


# ==========================================
# 4. GAMMA CORRECTION
# ==========================================

def gamma_correction(image, gamma):

    return np.power(image, gamma)


# ==========================================
# 5. RESOLUTION DEGRADATION
# ==========================================

def resolution_loss(image, scale=0.5):

    h, w = image.shape[:2]

    small = cv2.resize(
        image,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )

    restored = cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    return restored


# ==========================================
# 6. COMBINED DEGRADATION
# ==========================================

def combined_degradation(image):

    result = gaussian_blur(image, 4)

    result = gamma_correction(result, 1.4)

    result = gaussian_noise(result, 0.03)

    return result


# ==========================================
# 7. RETINAL FIELD OF VIEW MASK
# ==========================================

def retinal_mask(image):

    mask = (
        image[:, :, 0] > 0.08
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (31, 31)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filled = np.zeros_like(mask)

    if not contours:
        raise ValueError("Retinal region not found")

    largest = max(contours, key=cv2.contourArea)

    cv2.drawContours(
        filled, [largest], -1, 1, -1
    )

    filled = cv2.erode(filled, kernel)

    return filled.astype(bool)


# ==========================================
# 8. IMAGE QUALITY METRICS
# ==========================================

def calculate_metrics(original, degraded, mask):

    # Evaluate the green channel
    a = original[:, :, 1]
    b = degraded[:, :, 1]

    mse = np.mean((a[mask] - b[mask]) ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(1.0 / mse)

    _, ssim_map = structural_similarity(
        a, b, data_range=1.0, full=True
    )

    ssim = np.mean(ssim_map[mask])

    return mse, psnr, ssim


# ==========================================
# 9. LOAD DATASET
# ==========================================

extensions = {
    ".jpg", ".jpeg", ".png",
    ".tif", ".tiff", ".bmp"
}

files = sorted(
    p for p in INPUT.iterdir()
    if p.is_file()
    and p.suffix.lower() in extensions
)

if not files:
    raise FileNotFoundError(
        f"No images found in {INPUT}"
    )

print("Total retinal images:", len(files))

records = []
processed = 0


# ==========================================
# 10. PROCESS ALL IMAGES
# ==========================================

for index, path in enumerate(files):

    print(f"\nProcessing: {path.name}")

    image = cv2.imread(str(path))

    if image is None:
        print("Unable to read image")
        continue

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    # Preserve original spatial resolution
    image = image.astype(np.float32) / 255.0

    mask = retinal_mask(image)

    if not mask.any():
        print("Empty retinal mask; skipping")
        continue

    variants = {
        "gaussian_sigma1":
            gaussian_blur(image, 1),

        "gaussian_sigma2":
            gaussian_blur(image, 2),

        "gaussian_sigma4":
            gaussian_blur(image, 4),

        "gaussian_sigma8":
            gaussian_blur(image, 8),

        "motion_blur15":
            motion_blur(image, 15),

        "noise_003":
            gaussian_noise(image, 0.03),

        "gamma_06":
            gamma_correction(image, 0.6),

        "gamma_16":
            gamma_correction(image, 1.6),

        "resolution_50":
            resolution_loss(image, 0.5),

        "combined":
            combined_degradation(image)
    }

    # ======================================
    # 11. SAVE DEGRADED IMAGES AND METRICS
    # ======================================

    for name, degraded in variants.items():

        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)

        degraded = np.clip(degraded, 0, 1)

        # Quantize before evaluation so metrics
        # correspond to the saved PNG images
        saved = np.rint(
            degraded * 255
        ).astype(np.uint8)

        success = cv2.imwrite(
            str(folder / (path.stem + ".png")),
            cv2.cvtColor(saved, cv2.COLOR_RGB2BGR)
        )

        if not success:
            raise IOError("Image saving failed")

        evaluated = saved.astype(np.float32) / 255.0

        mse, psnr, ssim = calculate_metrics(
            image, evaluated, mask
        )

        records.append({
            "Image": path.name,
            "Degradation": name,
            "MSE": mse,
            "PSNR_dB": psnr,
            "SSIM": ssim
        })

        print(
            f"{name:20s} "
            f"PSNR={psnr:.2f} dB "
            f"SSIM={ssim:.4f}"
        )

    # ======================================
    # 12. DISPLAY FIRST PROCESSED IMAGE
    # ======================================

    if processed == 0:

        fig, axes = plt.subplots(
            3, 4, figsize=(18, 12)
        )

        display_images = {
            "Original": image,
            **variants
        }

        for ax, (name, img) in zip(
            axes.flat, display_images.items()
        ):

            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(name)
            ax.axis("off")

        axes.flat[-1].axis("off")

        fig.suptitle(
            "OptiTort-Net: Optical Degradation",
            fontsize=18
        )

        plt.tight_layout()

        plt.savefig(
            GRAPHS / "experiment_06_degradation.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    processed += 1


# ==========================================
# 13. SAVE CSV RESULTS
# ==========================================

if not records:
    raise RuntimeError("No images processed")

df = pd.DataFrame(records)

df.to_csv(
    METRICS / "experiment_06_metrics.csv",
    index=False
)

summary = df.groupby("Degradation")[
    ["MSE", "PSNR_dB", "SSIM"]
].mean()

summary.to_csv(
    METRICS / "experiment_06_summary.csv"
)

print("\nAVERAGE QUALITY METRICS:\n")
print(summary.round(4))


# ==========================================
# 14. COMPARISON GRAPHS
# ==========================================

fig, axes = plt.subplots(
    1, 2, figsize=(16, 7)
)

summary["PSNR_dB"].plot(
    kind="bar",
    ax=axes[0],
    color="steelblue"
)

axes[0].set_title("PSNR Comparison")
axes[0].set_ylabel("PSNR (dB)")
axes[0].grid(axis="y", alpha=0.3)

summary["SSIM"].plot(
    kind="bar",
    ax=axes[1],
    color="seagreen"
)

axes[1].set_title("SSIM Comparison")
axes[1].set_ylabel("SSIM")
axes[1].set_ylim(0, 1.05)
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    GRAPHS / "experiment_06_quality_metrics.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nTotal original images processed:", processed)
print("Total degraded images:", len(records))
print("Experiment 06 Completed Successfully")

plt.show()
