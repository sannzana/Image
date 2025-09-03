# -*- coding: utf-8 -*-
"""
Created on Wed Sep  3 12:05:09 2025

@author: Hp
"""

import cv2
import numpy as np

# Step 0: Read image (grayscale)
img = cv2.imread("lena.jpg", cv2.IMREAD_GRAYSCALE)

# Step 1: Gradient magnitude using Sobel (manual abs + sqrt)
gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
grad_mag = np.sqrt(gx**2 + gy**2)
grad_mag = np.uint8(255 * grad_mag / np.max(grad_mag))  # normalize

# Step 2: Threshold to create mask
T = 50  # threshold value
mask = np.zeros_like(img, dtype=np.uint8)
mask[grad_mag >= T] = 1   # binary mask

# Step 3: Select pixels from original image using mask
selected_pixels = img[mask == 1]

# Step 4: Compute histogram manually (0–255 bins)
hist = np.zeros(256, dtype=int)
for val in selected_pixels:
    hist[val] += 1

# Step 5: Compute normalized CDF (Cumulative Distribution Function)
cdf = np.cumsum(hist)
cdf_normalized = cdf * 255 / cdf[-1]  # scale to [0,255]

# Step 6: Histogram equalization (map old intensity → new)
equalized_img = np.zeros_like(img)
h, w = img.shape
for i in range(h):
    for j in range(w):
        equalized_img[i, j] = cdf_normalized[img[i, j]]

# Step 7: Apply Otsu thresholding manually
# Compute histogram of the whole image
hist_all = np.zeros(256, dtype=int)
for val in img.flatten():
    hist_all[val] += 1

total_pixels = img.size
sum_total = np.sum([i * hist_all[i] for i in range(256)])

sumB, wB, max_var, otsu_thresh = 0, 0, 0, 0
for t in range(256):
    wB += hist_all[t]
    if wB == 0:
        continue
    wF = total_pixels - wB
    if wF == 0:
        break
    sumB += t * hist_all[t]
    mB = sumB / wB
    mF = (sum_total - sumB) / wF
    var_between = wB * wF * (mB - mF)**2
    if var_between > max_var:
        max_var = var_between
        otsu_thresh = t

# Apply Otsu threshold
segmented = np.zeros_like(equalized_img, dtype=np.uint8)
segmented[equalized_img >= otsu_thresh] = 255

# Save results
# Show + Save all results

cv2.imshow("Original", img)
cv2.imwrite("output_original.png", img)

cv2.imshow("Gradient Magnitude", grad_mag)
cv2.imwrite("output_gradient_mag.png", grad_mag)

cv2.imshow("Mask (Strong Edges)", mask*255)   # multiply by 255 so mask is visible
cv2.imwrite("output_mask.png", mask*255)

cv2.imshow("Equalized Image", equalized_img)
cv2.imwrite("output_equalized.png", equalized_img)

cv2.imshow("Segmented (Otsu)", segmented)
cv2.imwrite("output_segmented.png", segmented)

print(f"Otsu threshold found: {otsu_thresh}")

cv2.waitKey(0)
cv2.destroyAllWindows()



