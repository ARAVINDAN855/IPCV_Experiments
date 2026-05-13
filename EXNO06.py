import cv2
import numpy as np

img = cv2.imread("wrapping.png")

if img is None:
    print("Image not found")
    exit()

cv2.imshow("Original", img)

# Source points (adjust if needed)
src_pts = np.float32([
    [420,170], [650,150], [680,420], [400,440]
])

# Destination points
width, height = 300, 420
dst_pts = np.float32([
    [0,0], [width,0], [width,height], [0,height]
])

# Transform
M = cv2.getPerspectiveTransform(src_pts, dst_pts)
warped = cv2.warpPerspective(img, M, (width, height))

cv2.imshow("Warped", warped)
cv2.waitKey(0)
cv2.destroyAllWindows()