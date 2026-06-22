import cv2
import mediapipe as mp
import pyautogui
import math
import time

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=0,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

screen_w, screen_h = pyautogui.size()

prev_x = 0
prev_y = 0

smoothening = 5
click_ready = True
last_click_time = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        h, w, _ = frame.shape

        thumb = hand.landmark[4]
        index = hand.landmark[8]

        index_x = int(index.x * w)
        index_y = int(index.y * h)

        thumb_x = int(thumb.x * w)
        thumb_y = int(thumb.y * h)

        screen_x = int(index.x * screen_w)
        screen_y = int(index.y * screen_h)

        curr_x = prev_x + (screen_x - prev_x) / smoothening
        curr_y = prev_y + (screen_y - prev_y) / smoothening

        pyautogui.moveTo(curr_x, curr_y)

        prev_x = curr_x
        prev_y = curr_y

        distance = math.sqrt(
            (thumb_x - index_x) ** 2 +
            (thumb_y - index_y) ** 2
        )

        if distance < 25:
            current_time = time.time()

            if click_ready and current_time - last_click_time > 0.5:
                pyautogui.click()
                last_click_time = current_time
                click_ready = False

        else:
            click_ready = True

    cv2.imshow("Gesture Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()