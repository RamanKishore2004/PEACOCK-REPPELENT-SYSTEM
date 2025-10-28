import cv2
import numpy as np
import serial
import time
import threading
from ultralytics import YOLO
from playsound import playsound

arduino = serial.Serial('COM3', 9600)  
time.sleep(2)
print("✅ Arduino connected!")

# --- Load YOLO model ---
model = YOLO("v1.3.pt")
print("✅ Model loaded!")

# --- Initialize webcam ---
cap = cv2.VideoCapture(1,cv2.CAP_DSHOW)
cap.set(3, 1280)
cap.set(4, 720)

frame_center = (640, 360)
servoX, servoY = 90, 90
sound_playing = False
stop_sound_flag = False

def map_range(x, in_min, in_max, out_min, out_max):
    return int((x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min)

# --- Predator sound thread ---
def play_predator_sound():
    global sound_playing, stop_sound_flag
    if sound_playing:
        return
    sound_playing = True
    print("🔊 Playing predator sound...")
    while not stop_sound_flag:
        playsound("predator.mp3")
    sound_playing = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)
    peacock_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]

            if label.lower() == "peacock" and conf > 0.5:
                peacock_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                servoX = map_range(cx, 0, 1280, 0, 180)
                servoY = map_range(cy, 0, 720, 0, 180)

                command = f"{servoX},{servoY},1\n"
                arduino.write(command.encode())

                if not sound_playing:
                    stop_sound_flag = False
                    threading.Thread(target=play_predator_sound, daemon=True).start()

    if not peacock_detected:
        command = f"{servoX},{servoY},0\n"
        arduino.write(command.encode())

        stop_sound_flag = True

    cv2.circle(frame, frame_center, 5, (255, 255, 255), -1)
    cv2.imshow("Peacock Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

stop_sound_flag = True
time.sleep(1)
cap.release()
cv2.destroyAllWindows()
arduino.close()
print(" System stopped.")
