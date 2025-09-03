# -*- coding: utf-8 -*-
"""
Created on Wed Sep  3 13:41:31 2025

@author: Hp
"""

import cv2
import numpy as np

def manual_histogram_equalization(image_array):
    height, width = image_array.shape
    total_pixels = height * width

    # 1. Calculate Histogram
    hist = np.zeros(256, dtype=int)
    for row in range(height):
        for col in range(width):
            intensity = image_array[row, col]
            hist[intensity] += 1

    # 2. PDF
    pdf = hist / total_pixels

    # 3. CDF
    cdf = np.cumsum(pdf)

    # 4. Transformation (cdf_min normalization)
    cdf_min = cdf[cdf > 0].min()
    L = 256
    equalized_intensity_map = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        equalized_intensity_map[i] = round(((cdf[i] - cdf_min) / (1 - cdf_min)) * (L - 1))

    # 5. Apply mapping
    equalized_image = np.zeros_like(image_array, dtype=np.uint8)
    for row in range(height):
        for col in range(width):
            original_intensity = image_array[row, col]
            equalized_image[row, col] = equalized_intensity_map[original_intensity]

    return equalized_image

def manual_otsu_threshold(image_array):
    # Compute histogram
    hist = np.zeros(256, dtype=int)
    for val in image_array.flatten():
        hist[val] += 1

    total = image_array.size
    sum_total = np.sum([i * hist[i] for i in range(256)])

    sumB = 0
    wB = 0
    max_var = 0
    otsu_thresh = 0

    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        var_between = wB * wF * (mB - mF) ** 2
        if var_between > max_var:
            max_var = var_between
            otsu_thresh = t

    return otsu_thresh

# ---------------- Main ----------------
# Step 0: Load image
img = cv2.imread("lena.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("❌ Image not found. Check the filename/path.")
    exit()

# Step 1: Equalize
equalized_img = manual_histogram_equalization(img)

# Step 2: Apply Otsu on equalized image
otsu_thresh = manual_otsu_threshold(equalized_img)
segmented = np.zeros_like(equalized_img, dtype=np.uint8)
segmented[equalized_img >= otsu_thresh] = 255

print(f"Otsu threshold = {otsu_thresh}")

# Show results
cv2.imshow("Original Image", img)
cv2.imshow("Manual Histogram Equalized", equalized_img)
cv2.imshow("Otsu Segmentation", segmented)

# Save results
cv2.imwrite("output_original.png", img)
cv2.imwrite("output_manual_equalized.png", equalized_img)
cv2.imwrite("output_otsu_segmented.png", segmented)

cv2.waitKey(0)
cv2.destroyAllWindows()
