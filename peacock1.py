import cv2
import numpy as np
import serial
import time
import threading
from ultralytics import YOLO
import pygame  # faster non-blocking sound

MODEL_PATH = "v1.3.pt" 
CONF_THRESH = 0.55
BLUE_RATIO_THRESH = 0.12
SKIN_RATIO_THRESH = 0.12
DEBUG = False
PREDATOR_SOUND = "predator.mp3"
SERIAL_PORT = "COM3"
BAUD_RATE = 9600
FRAME_WIDTH = 640  # smoother video
FRAME_HEIGHT = 480

# --- Arduino Connection ---
try:
    arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    print("✅ Arduino connected!")
except Exception as e:
    print(f"⚠️ Could not connect to Arduino: {e}")
    arduino = None

# --- YOLO + Camera ---
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap.set(3, FRAME_WIDTH)
cap.set(4, FRAME_HEIGHT)
if not cap.isOpened():
    print("Camera couldn't Access!!!")
    exit()

# --- Face Cascade ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# --- Sound Setup ---
pygame.mixer.init()
sound_playing = False
sound_lock = threading.Lock()

def play_predator_sound():
    global sound_playing
    with sound_lock:
        if not sound_playing:
            sound_playing = True
            pygame.mixer.music.load(PREDATOR_SOUND)
            pygame.mixer.music.play(-1)  
            print("🔊 Predator sound ON")

def stop_predator_sound():
    global sound_playing
    with sound_lock:
        if sound_playing:
            pygame.mixer.music.stop()
            sound_playing = False
            print("🔇 Predator sound OFF")

def clamp_box(x1, y1, x2, y2, W, H):
    return (
        max(0, min(W - 1, x1)),
        max(0, min(H - 1, y1)),
        max(0, min(W - 1, x2)),
        max(0, min(H - 1, y2)),
    )

# --- YOLO detection in a thread ---
latest_frame = None
latest_result = None
stop_thread = False

def detection_thread():
    global latest_frame, latest_result, stop_thread
    while not stop_thread:
        if latest_frame is not None:
            results = model.predict(source=latest_frame, stream=False, verbose=False)
            latest_result = results
        time.sleep(0.05)  # balance between speed and CPU load

# start YOLO detection thread
threading.Thread(target=detection_thread, daemon=True).start()

while True:
    success, img = cap.read()
    if not success:
        break

    latest_frame = img.copy()
    results = latest_result
    peacock_detected = False

    if results:
        r = results[0]
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls)
            label = model.names.get(cls, "").lower()

            if label != "peacock" or conf < CONF_THRESH:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, FRAME_WIDTH, FRAME_HEIGHT)

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            blue_mask = cv2.inRange(hsv, (80, 60, 40), (150, 255, 255))
            blue_ratio = (blue_mask > 0).sum() / (crop.shape[0] * crop.shape[1])

            ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
            skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
            skin_ratio = (skin_mask > 0).sum() / (crop.shape[0] * crop.shape[1])

            if blue_ratio < BLUE_RATIO_THRESH or skin_ratio > SKIN_RATIO_THRESH:
                continue

            peacock_detected = True
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            servoX = np.interp(cx, [0, FRAME_WIDTH], [180, 0])
            servoY = np.interp(cy, [0, FRAME_HEIGHT], [180, 0])

            if arduino:
                arduino.write(f"{int(servoX)},{int(servoY)},1\n".encode())

            play_predator_sound()

            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(img, "PEACOCK LOCKED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            break

    if not peacock_detected:
        if arduino:
            arduino.write("90,90,0\n".encode())
        stop_predator_sound()
        cv2.putText(img, "NO PEACOCK", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Peacock Tracking", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

stop_thread = True
stop_predator_sound()
cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()
print("🔴 System stopped.")
