# -*- coding: utf-8 -*-
"""
Created on Mon Sep  1 16:33:56 2025

@author: Hp
"""

# -*- coding: utf-8 -*-
"""
Edge Detection Comparison:
1. Double Thresholding
2. Hysteresis Thresholding
3. Canny (OpenCV)
"""

import cv2
import numpy as np
import os

# ---------- Step 0: Read the image ----------
img_color = cv2.imread("lena.jpg", cv2.IMREAD_COLOR)
if img_color is None:
    print("❌ Error: Image not loaded. Check path/filename.")
    exit()

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
cv2.imwrite("output_original_gray.png", img_gray)

# ---------- Step 1: Gaussian derivative kernels ----------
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

sigma = 1.4
gx_kernel, gy_kernel = gaussian_derivative_kernels(sigma)

# ---------- Step 2: Gradient magnitude ----------
gx = cv2.filter2D(img_gray.astype(np.float32), -1, gx_kernel)
gy = cv2.filter2D(img_gray.astype(np.float32), -1, gy_kernel)
gradient_magnitude = cv2.magnitude(gx, gy)
gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
gradient_magnitude = gradient_magnitude.astype(np.uint8)
cv2.imwrite("output_gradient_magnitude.png", gradient_magnitude)

# ---------- Step 3a: Double Thresholding ----------
def double_threshold(img, T_low, T_high):
    h, w = img.shape
    result = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            pixel = img[i, j]
            if pixel >= T_high:
                result[i, j] = 255  # strong edge
            elif pixel >= T_low:
                result[i, j] = 128  # weak edge
            else:
                result[i, j] = 0
    return result

# ---------- Step 3b: Hysteresis Thresholding ----------





def hysteresis_threshold(img, T_low, T_high):
    strong, weak = 255, 75
    h, w = img.shape
    result = np.zeros((h, w), dtype=np.uint8)

    # Step 1: classify pixels
    for i in range(h):
        for j in range(w):
            pixel = img[i, j]
            if pixel >= T_high:
                result[i, j] = strong
            elif pixel >= T_low:
                result[i, j] = weak
            else:
                result[i, j] = 0

    # Step 2: recursive expansion
    def recurse(i, j):
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w:
                    if result[ni, nj] == weak:
                        result[ni, nj] = strong
                        recurse(ni, nj)

    # Start recursion from each strong edge
    for i in range(h):
        for j in range(w):
            if result[i, j] == strong:
                recurse(i, j)

    # Step 3: remove leftover weak pixels
    result[result == weak] = 0
    return result



# ---------- Step 3c: Canny ----------
def canny_edges(img_gray, low, high):
    return cv2.Canny(img_gray, low, high)

# ---------- Threshold values ----------
T_low, T_high = 50, 100
double_edges = double_threshold(gradient_magnitude, T_low, T_high)
hyst_edges = hysteresis_threshold(gradient_magnitude, T_low, T_high)
canny_result = canny_edges(img_gray, 50, 150)

cv2.imwrite("output_edges_double.png", double_edges)
cv2.imwrite("output_edges_hysteresis.png", hyst_edges)
cv2.imwrite("output_edges_canny.png", canny_result)

# ---------- Show all results ----------
cv2.imshow("Gradient Magnitude", gradient_magnitude)
cv2.imshow("Double Thresholding", double_edges)
cv2.imshow("Hysteresis Thresholding", hyst_edges)
cv2.imwrite("HysteresisThresholding.png", hyst_edges)
cv2.imshow("Canny (OpenCV)", canny_result)

cv2.waitKey(0)
cv2.destroyAllWindows()
