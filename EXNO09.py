import cv2
import numpy as np
import matplotlib.pyplot as plt

left = cv2.imread("left.png", 0)
right = cv2.imread("right.png", 0)

if left is None or right is None:
    print("Images not found")
    exit()

# Stereo Matching
stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
disparity = stereo.compute(left, right)

# Normalize
disp_norm = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)

plt.imshow(disp_norm, cmap='gray')
plt.title("Disparity Map")
plt.axis("off")
plt.show()