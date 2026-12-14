# Multi-Focus Image Fusion using Wavelet Transform

Digital Image Processing (DIP) project.

## What does the project do?
In some photos only part of the scene is sharp (the rest is blurred).
The Lytro dataset gives two photos of the same scene: **A** (one part in focus) and **B** (another part in focus).
This project **fuses each A/B pair into one image that is sharp everywhere**, using the 2D Discrete Wavelet Transform.

## How it works
1. Read the two images (A and B) and split them into R, G, B channels.
2. Apply a 2-level wavelet decomposition (`db2` wavelet) to each channel.
3. **Approximation (low-frequency) coefficients:** take the average of both images.
4. **Detail (high-frequency) coefficients:** for each coefficient, keep the one with the larger absolute value (the sharper one).
5. Rebuild the image with the inverse wavelet transform and merge the 3 channels.
6. Save the result in the `results/` folder.

## Libraries used
| Library | Purpose |
|---|---|
| `opencv-python` (cv2) | Read / write / resize images, convert colors |
| `numpy` | Array and math operations |
| `PyWavelets` (pywt) | Wavelet decomposition (`wavedec2`) and reconstruction (`waverec2`) |
| `os`, `re`, `sys` | Built-in Python modules (files, sorting names, command-line arguments) |

## Project structure
```
dip_project/
├── python.py          # the full code
├── requirements.txt   # libraries to install
├── README.md          # this file
├── LytroDataset/      # input images (lytro-01-A.jpg, lytro-01-B.jpg, ...)
└── results/           # output fused images (fused_01.png, ...)
```

## Code overview (`python.py`)
- `fuse_wavelet_2d(img1, img2, wavelet="db2", level=2)` – fuses two grayscale images.
- `fuse_wavelet_rgb(img1, img2, ...)` – applies the fusion to each color channel.
- `natural_key(name)` – sorts file names in natural order (1, 2, ..., 10).
- `main()` – loads the images in pairs (A, B), fuses them, and saves `fused_XX.png`.

## How to run
1. Install Python 3.8 or newer.
2. Open a terminal inside the project folder and install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run the program:
   ```
   python python.py
   ```
   To use another images folder:
   ```
   python python.py path/to/your/folder
   ```
   (Images must be sorted so each pair is next to each other: `..-A` then `..-B`.)
4. The fused images appear in the `results/` folder.

## Dataset
Lytro multi-focus dataset (20 image pairs).
