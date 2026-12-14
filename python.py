import os
import re
import sys

import cv2
import numpy as np
import pywt


def fuse_wavelet_2d(
    img1_gray: np.ndarray,
    img2_gray: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
) -> np.ndarray:
  if img1_gray.shape != img2_gray.shape:
    raise ValueError(
        f"Images must have the same shape, got {img1_gray.shape} and {img2_gray.shape}"
    )

  a = img1_gray.astype(np.float64)
  b = img2_gray.astype(np.float64)
  coeffs_of_a = pywt.wavedec2(a, wavelet=wavelet, level=level)
  coeffs_of_b = pywt.wavedec2(b, wavelet=wavelet, level=level)

  ca_fused = 0.5 * (coeffs_of_a[0] + coeffs_of_b[0]) # that is done as the first coefficient is the brightness of  the two images as we put the level to be two levels
  # so we average them so no brightness of any of the two pictures be more than the other
  fused_coeffs = [ca_fused]
# we have the coeff has 3 details level 0 , 1 and 2 2(brightness) we will interate through the remaining and go to the inner loop
  for details_a, details_b in zip(coeffs_of_a[1:], coeffs_of_b[1:]):
    fused_level = []
    # and iterate on the cv and ch and cd which is subband horizontal and vertical and diagonal
    for sub_a, sub_b in zip(details_a, details_b):
      mask = np.abs(sub_a) >= np.abs(sub_b) # zero means flat other means sharper so what is why we need boolian values
      fused_sub = np.where(mask, sub_a, sub_b)
      fused_level.append(fused_sub)
    fused_coeffs.append(tuple(fused_level))

  fused = pywt.waverec2(fused_coeffs, wavelet=wavelet) # reconstruct the image
  fused = fused[: a.shape[0], : a.shape[1]] # removing the pads that the wavdec2 put if the image was odd (has odd dimensions)
  return np.clip(fused, 0, 255).astype(np.uint8) # keeping the values 20 the intended values 


def fuse_wavelet_rgb(
    img1_rgb: np.ndarray,
    img2_rgb: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
  ) -> np.ndarray:
  if img1_rgb.shape != img2_rgb.shape:
    raise ValueError(f"RGB images must have the same shape, got {img1_rgb.shape} and {img2_rgb.shape}")

  fused_channels = [
      fuse_wavelet_2d(
          img1_rgb[:, :, c], img2_rgb[:, :, c], wavelet=wavelet, level=level
      )
      for c in range(3)
  ]
  return np.stack(fused_channels, axis=-1)


def natural_key(name):
  return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def main() -> None:
  base = os.path.dirname(os.path.abspath(__file__))
  folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "LytroDataset")
  out_dir = os.path.join(base, "results")
  os.makedirs(out_dir, exist_ok=True)

  names = sorted(
      (f for f in os.listdir(folder)
       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))),
      key=natural_key,
  )

  for i in range(0, len(names) - 1, 2):
    img1_bgr = cv2.imread(os.path.join(folder, names[i]), cv2.IMREAD_COLOR)
    img2_bgr = cv2.imread(os.path.join(folder, names[i + 1]), cv2.IMREAD_COLOR)

    img1_rgb = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2RGB)

    if img1_rgb.shape[:2] != img2_rgb.shape[:2]:
      img2_rgb = cv2.resize(
          img2_rgb,
          (img1_rgb.shape[1], img1_rgb.shape[0]),
          interpolation=cv2.INTER_AREA,
      )

    fused_rgb = fuse_wavelet_rgb(img1_rgb, img2_rgb, wavelet="db2", level=2)
    fused_bgr = cv2.cvtColor(fused_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, f"fused_{i // 2 + 1:02d}.png"), fused_bgr)
    print(names[i], "+", names[i + 1], "->", f"fused_{i // 2 + 1:02d}.png")


if __name__ == "__main__":
  main()