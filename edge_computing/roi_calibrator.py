import cv2
import numpy as np

VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"

points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
        if len(points) > 1:
            cv2.line(display, tuple(points[-2]), tuple(points[-1]), (0, 255, 0), 2)
        cv2.imshow("Click road corners IN ORDER, then press 'q'", display)

cap = cv2.VideoCapture(VIDEO_SOURCE)
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Could not read a frame from the video source.")

display = frame.copy()
cv2.namedWindow("Click road corners IN ORDER, then press 'q'", cv2.WINDOW_NORMAL)
cv2.imshow("Click road corners IN ORDER, then press 'q'", display)
cv2.setMouseCallback("Click road corners IN ORDER, then press 'q'", click_event)

print("Click 4+ points tracing the ROAD SURFACE ONLY (bottom-left -> bottom-right -> top-right -> top-left).")
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\nROI_POLYGON = np.array(", points, ", dtype=np.int32)")