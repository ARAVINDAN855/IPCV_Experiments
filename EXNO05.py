import cv2
import numpy as np

img = cv2.imread("face.jpg")

if img is None:
    print("Image not found")
    exit()

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower_skin = np.array([0, 20, 70])
upper_skin = np.array([20, 255, 255])

mask = cv2.inRange(hsv, lower_skin, upper_skin)

skin = cv2.bitwise_and(img, img, mask=mask)

skin_pixels = cv2.countNonZero(mask)
total_pixels = img.shape[0] * img.shape[1]

skin_percentage = (skin_pixels / total_pixels) * 100

print("Skin Pixels:", skin_pixels)
print("Total Pixels:", total_pixels)
print("Skin Percentage:", round(skin_percentage, 2), "%")

cv2.imshow("Original Image", img)
cv2.imshow("Skin Mask", mask)
cv2.imshow("Extracted Skin", skin)

cv2.waitKey(0)
cv2.destroyAllWindows()