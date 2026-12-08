
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd
from scipy.io import loadmat

# Project directory
ROOT = Path(r"C:\Users\wwwni\Documents\OptiTort-Net")

graph_folder = ROOT / "results/graphs"
metric_folder = ROOT / "results/metrics"

graph_folder.mkdir(parents=True, exist_ok=True)
metric_folder.mkdir(parents=True, exist_ok=True)

# Read original retinal image
image = cv2.imread(
    str(ROOT / "dataset/original/01_dr.JPG")
)

if image is None:
    raise FileNotFoundError("Retinal image not found")

green = image[:, :, 1].astype(np.float32) / 255.0

# Gaussian blur levels
sigmas = [1, 2, 4, 8]

# FFT size
N = 512

# Spatial frequency axis
frequency = np.fft.fftfreq(N)
f = frequency[:N//2 + 1].copy()
f[-1] = 0.5

results = []

# Create figure
fig, ax = plt.subplots(2, 3, figsize=(16, 10))

# Process MATLAB PSF matrices
for sigma in sigmas:

    psf_path = metric_folder / (
        f"MATLAB_PSF_sigma{sigma}.mat"
    )

    PSF = loadmat(psf_path)["PSF"]

    # Optical Transfer Function
    OTF = np.fft.fft2(PSF, s=(N, N))

    # Modulation Transfer Function
    MTF = np.abs(OTF)
    MTF = MTF / MTF[0, 0]

    # Horizontal frequency response
    mtf_curve = MTF[0, :N//2 + 1]

    # Theoretical Gaussian MTF
    theoretical = np.exp(
        -2 * np.pi**2 * sigma**2 * f**2
    )

    # Calculate numerical MTF50
    mtf50 = np.interp(
        0.5,
        mtf_curve[::-1],
        f[::-1]
    )

    # Calculate theoretical MTF50
    theoretical_mtf50 = np.sqrt(
        np.log(2) / (2 * np.pi**2 * sigma**2)
    )

    # Numerical vs theoretical error
    rmse = np.sqrt(
        np.mean((mtf_curve - theoretical)**2)
    )

    results.append({
        "Sigma": sigma,
        "FWHM_pixels": 2.35482 * sigma,
        "MTF50_numerical": mtf50,
        "MTF50_theoretical": theoretical_mtf50,
        "MTF_RMSE": rmse
    })

    # Plot MTF curves
    ax[0, 0].plot(
        f, mtf_curve,
        label=f"Sigma = {sigma}"
    )

    # Store sigma 2 for comparison
    if sigma == 2:

        ax[0, 1].plot(
            f, mtf_curve,
            label="FFT-based MTF"
        )

        ax[0, 1].plot(
            f, theoretical, "--",
            label="Theoretical MTF"
        )

        ax[0, 2].imshow(
            np.fft.fftshift(MTF),
            cmap="hot",
            extent=[-0.5, 0.5, -0.5, 0.5]
        )

        ax[0, 2].set_title("2D MTF: Sigma = 2")
        ax[0, 2].set_xlabel("fx (cycles/pixel)")
        ax[0, 2].set_ylabel("fy (cycles/pixel)")

# Configure MTF plot
ax[0, 0].axhline(0.5, linestyle="--", color="gray")
ax[0, 0].set_title("MTF for Different Blur Levels")
ax[0, 0].set_xlabel("Spatial Frequency (cycles/pixel)")
ax[0, 0].set_ylabel("MTF")
ax[0, 0].legend()
ax[0, 0].grid(True)

# Numerical and theoretical comparison
ax[0, 1].set_title("Numerical vs Theoretical MTF")
ax[0, 1].set_xlabel("Spatial Frequency (cycles/pixel)")
ax[0, 1].set_ylabel("MTF")
ax[0, 1].legend()
ax[0, 1].grid(True)

# Read previously generated blurred image
blurred = cv2.imread(
    str(ROOT / "dataset/degraded/MATLAB_blur_sigma8.png"),
    cv2.IMREAD_GRAYSCALE
)

if blurred is None:
    raise FileNotFoundError("MATLAB blurred image missing")

blurred = blurred.astype(np.float32) / 255.0

# Compute image frequency spectrum
def spectrum(img):

    F = np.fft.fft2(img)
    F = np.fft.fftshift(F)

    return np.log1p(np.abs(F))

original_spectrum = spectrum(green)
blurred_spectrum = spectrum(blurred)

# Use identical display scaling
vmax = np.percentile(original_spectrum, 99.9)

ax[1, 0].imshow(
    original_spectrum,
    cmap="gray",
    vmin=0,
    vmax=vmax
)

ax[1, 0].set_title("Original Image FFT")
ax[1, 0].axis("off")

ax[1, 1].imshow(
    blurred_spectrum,
    cmap="gray",
    vmin=0,
    vmax=vmax
)

ax[1, 1].set_title("Blurred Image FFT: Sigma = 8")
ax[1, 1].axis("off")

# Convert results into table
df = pd.DataFrame(results)

# Plot MTF50 comparison
ax[1, 2].bar(
    df["Sigma"].astype(str),
    df["MTF50_numerical"]
)

ax[1, 2].set_title("MTF50 vs Optical Blur")
ax[1, 2].set_xlabel("Gaussian Sigma")
ax[1, 2].set_ylabel("MTF50 (cycles/pixel)")
ax[1, 2].grid(axis="y")

plt.tight_layout()

# Save research results
df.to_csv(
    metric_folder / "experiment_05_MTF_metrics.csv",
    index=False
)

plt.savefig(
    graph_folder / "experiment_05_MTF.png",
    dpi=300
)

print("\nMTF ANALYSIS RESULTS\n")
print(df.to_string(index=False))

print("\nExperiment 05 Completed Successfully")

plt.show()
