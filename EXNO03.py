import cv2
import numpy as np

img = cv2.imread("image.jpg")

if img is None:
    print("Image not found")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Edge Detection
edges = cv2.Canny(gray, 100, 200)

# Line Detection
lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

line_img = img.copy()

if lines is not None:
    for rho, theta in lines[:, 0]:
        a = np.cos(theta)
        b = np.sin(theta)

        x0 = a * rho
        y0 = b * rho

        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))

        cv2.line(line_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

# Corner Detection
corner_img = img.copy()
gray_float = np.float32(gray)

corners = cv2.cornerHarris(gray_float, 2, 3, 0.04)
corner_img[corners > 0.01 * corners.max()] = [0, 255, 0]

cv2.imshow("Edges", edges)
cv2.imshow("Lines", line_img)
cv2.imshow("Corners", corner_img)

cv2.waitKey(0)
cv2.destroyAllWindows()