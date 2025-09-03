# -*- coding: utf-8 -*-
"""
Edge Detection with Gaussian Derivative + Hysteresis Thresholding
"""

import cv2
import numpy as np
import os

# ---------- Debug: check working directory ----------
print("Current working dir:", os.getcwd())
print("Image exists?", os.path.exists("lena.jpg"))

# ---------- Step 0: Read the image ----------
img_color = cv2.imread("lena.jpg", cv2.IMREAD_COLOR)
if img_color is None:
    print("❌ Error: Image not loaded. Check path/filename.")
    exit()

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

cv2.imshow("Original Color", img_color)
cv2.imshow("Original Gray", img_gray)
cv2.imwrite("output_original_gray.png", img_gray)

# ---------- Step 1: Generate Gaussian derivative kernels ----------
def gaussian_derivative_kernels(sigma):
    size = int(7 * sigma)
    if size % 2 == 0:
        size += 1
    k = size // 2
    x, y = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    gauss = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    gx = -x / (sigma ** 2) * gauss
    gy = -y / (sigma ** 2) * gauss
    return gx, gy

sigma = 1.4  # can tune
gx_kernel, gy_kernel = gaussian_derivative_kernels(sigma)

# ---------- Step 2: Apply convolution ----------
gx = cv2.filter2D(img_gray.astype(np.float32), -1, gx_kernel)
gy = cv2.filter2D(img_gray.astype(np.float32), -1, gy_kernel)

cv2.imshow("Gradient X", cv2.convertScaleAbs(gx))
cv2.imshow("Gradient Y", cv2.convertScaleAbs(gy))
cv2.imwrite("output_gradient_x.png", cv2.convertScaleAbs(gx))
cv2.imwrite("output_gradient_y.png", cv2.convertScaleAbs(gy))

# ---------- Step 3: Gradient magnitude (normalized) ----------
gradient_magnitude = cv2.magnitude(gx, gy)
gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
gradient_magnitude = gradient_magnitude.astype(np.uint8)

cv2.imshow("Gradient Magnitude", gradient_magnitude)
cv2.imwrite("output_gradient_magnitude.png", gradient_magnitude)

# ---------- Step 4: Hysteresis Thresholding ----------
def hysteresis_threshold(img, T_low, T_high):
    strong, weak = 255, 75
    h, w = img.shape
    result = np.zeros((h, w), dtype=np.uint8)

    # First pass: classify strong/weak/non-edges
    for i in range(h):
        for j in range(w):
            pixel = img[i, j]
            if pixel >= T_high:
                result[i, j] = strong
            elif pixel >= T_low:
                result[i, j] = weak
            else:
                result[i, j] = 0

    # Second pass: edge tracking by hysteresis
    # Weak pixels connected to strong pixels → promoted to strong
    for i in range(1, h-1):
        for j in range(1, w-1):
            if result[i, j] == weak:
                # check 8 neighbors
                if np.any(result[i-1:i+2, j-1:j+2] == strong):
                    result[i, j] = strong
                else:
                    result[i, j] = 0
    return result

T_low, T_high = 20, 40
edge_map = hysteresis_threshold(gradient_magnitude, T_low, T_high)

cv2.imshow("After Hysteresis Thresholding", edge_map)
cv2.imwrite("output_edges_hysteresis.png", edge_map)

# ---------- Exit properly ----------
cv2.waitKey(0)
cv2.destroyAllWindows()
