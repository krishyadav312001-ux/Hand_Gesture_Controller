import cv2
import time
import numpy as np
import pyautogui
import math
from HandTrackingModule import HandDetector

# Camera setup
wCam, hCam = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

detector = HandDetector(detectionCon=0.8)
screenW, screenH = pyautogui.size()

prevX, prevY = 0, 0
smooth = 0.3
pTime = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = detector.find_hands(img)
    lmList = detector.find_position(img, draw=False)

    if len(lmList) != 0:
        x1, y1 = lmList[8][1], lmList[8][2]   # Index finger
        x2, y2 = lmList[4][1], lmList[4][2]   # Thumb

        # Convert camera coords → screen coords
        X = np.interp(x1, [0, wCam], [0, screenW])
        Y = np.interp(y1, [0, hCam], [0, screenH])

        # Smooth mouse movement
        curX = prevX + (X - prevX) * smooth
        curY = prevY + (Y - prevY) * smooth
        pyautogui.moveTo(curX, curY)
        prevX, prevY = curX, curY

        # Click when fingers are close
        distance = math.hypot(x2 - x1, y2 - y1)
        if distance < 35:
            pyautogui.click()
            cv2.circle(img, ((x1 + x2)//2, (y1 + y2)//2), 12, (0, 255, 0), cv2.FILLED)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime + 0.01)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Gesture Mouse", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
