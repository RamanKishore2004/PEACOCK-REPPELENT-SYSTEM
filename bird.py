import cv2
import numpy as np
import serial
import time
from ultralytics import YOLO

# --- Connect to Arduino ---
try:
    arduino = serial.Serial('COM3', 9600)  # 🔹 Change this COM port if needed
    time.sleep(2)
    print("✅ Arduino connected successfully!")
except Exception as e:
    print("❌ Arduino not connected:", e)
    arduino = None

# --- Initialize external webcam (use 1 or 2 depending on your system) ---
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
ws, hs = 1280, 720
cap.set(3, ws)
cap.set(4, hs)

if not cap.isOpened():
    print("❌ Camera couldn't access!")
    exit()

# --- Load YOLOv8 model ---
model = YOLO("yolov8n.pt")  # You can replace with your custom model
print("✅ YOLOv8 model loaded... Starting tracking!")

while True:
    success, img = cap.read()
    if not success:
        break

    # --- Run YOLO detection ---
    results = model(img, stream=True)
    bird_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            label = model.names.get(cls, "")

            if label.lower() == "bird":  # Detect peacock as 'bird'
                bird_detected = True

                # --- Get bounding box coordinates ---
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # --- Map camera pixel position to servo angle (0–180) ---
                servoX = np.interp(cx, [0, ws], [180, 0])
                servoY = np.interp(cy, [0, hs], [180, 0])
                servoX = int(np.clip(servoX, 0, 180))
                servoY = int(np.clip(servoY, 0, 180))

                # --- Send servo + laser control data to Arduino ---
                if arduino:
                    data = f"{servoX},{servoY}\n"
                    arduino.write(data.encode())
                    print(f"➡️ Sent to Arduino: {data.strip()}")

                # --- Draw bounding box + info ---
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.circle(img, (cx, cy), 8, (0, 255, 0), cv2.FILLED)
                cv2.putText(img, f"({cx},{cy})", (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
                cv2.putText(img, "PEACOCK LOCKED", (850, 50),
                            cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
                break  # Track only one bird for stability

    # --- If no bird detected ---
    if not bird_detected:
        cv2.putText(img, "NO TARGET", (880, 50),
                    cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 3)
        cv2.circle(img, (640, 360), 15, (0, 0, 255), cv2.FILLED)

        # --- Send reset signal to Arduino (laser OFF + servo center) ---
        if arduino:
            arduino.write(b"0,0\n")

    # --- Show window ---
    cv2.imshow("Peacock Detection and Laser Control", img)

    # --- Quit on 'q' ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()
