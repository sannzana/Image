# -*- coding: utf-8 -*-
"""
Created on Wed Sep  3 13:37:43 2025

@author: Hp
"""

import cv2
import numpy as np

def manual_histogram_equalization(image_array):
    # Ensure image is grayscale
    height, width = image_array.shape
    total_pixels = height * width

    # 1. Calculate Histogram
    hist = np.zeros(256, dtype=int)
    for row in range(height):
        for col in range(width):
            intensity = image_array[row, col]
            hist[intensity] += 1

    # 2. Calculate PDF
    pdf = hist / total_pixels

    # 3. Calculate CDF
 #  cdf = np.cumsum(pdf)
    
    
    cdf = np.zeros_like(pdf, dtype=float)
    running_sum = 0.0
    for i in range(len(pdf)):
       running_sum += pdf[i]
       cdf[i] = running_sum

    # 4. Perform Transformation (using cdf_min normalization)
    cdf_min = cdf[cdf > 0].min()
    L = 256  # gray levels
    equalized_intensity_map = np.zeros(256, dtype=np.uint8)

    for i in range(256):
        equalized_intensity_map[i] = round(((cdf[i] - cdf_min) / (1 - cdf_min)) * (L - 1))

    # 5. Create Equalized Image
    equalized_image = np.zeros_like(image_array, dtype=np.uint8)
    for row in range(height):
        for col in range(width):
            original_intensity = image_array[row, col]
            equalized_image[row, col] = equalized_intensity_map[original_intensity]

    return equalized_image

# ---------------- Main Program ----------------
# Step 0: Load image (grayscale)
img = cv2.imread("lena.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("❌ Image not found. Check the filename/path.")
    exit()

# Apply manual histogram equalization
equalized_img = manual_histogram_equalization(img)

# Show results
cv2.imshow("Original Image", img)
cv2.imshow("Manual Histogram Equalized", equalized_img)

# Save results
cv2.imwrite("output_original.png", img)
cv2.imwrite("output_manual_equalized.png", equalized_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
