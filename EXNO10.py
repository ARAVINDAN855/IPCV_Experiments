import cv2
import numpy as np

ref = cv2.imread("left.png")
scene = cv2.imread("right.png")

if ref is None or scene is None:
    print("Images not found")
    exit()

ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

# ORB
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(ref_gray, None)
kp2, des2 = orb.detectAndCompute(scene_gray, None)

# Matching
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append(m)

# Homography
src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# Draw detected area
h, w = ref.shape[:2]
pts = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
dst = cv2.perspectiveTransform(pts, H)

result = cv2.polylines(scene.copy(), [np.int32(dst)], True, (0,255,0), 3)

cv2.imshow("AR Output", result)
cv2.waitKey(0)
cv2.destroyAllWindows()