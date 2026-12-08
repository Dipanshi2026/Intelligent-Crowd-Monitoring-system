
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not connected!")
    exit()

# Zone crowd thresholds
LOW_LIMIT = 2
HIGH_LIMIT = 5

print("Zone-wise Congestion Monitoring Started!")
print("Press Q to close.")

while True:
    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame.")
        break

    height, width = frame.shape[:2]

    # Divide frame into 3 vertical zones
    zone_width = width // 3

    # Detect people
    results = model(frame, classes=[0], verbose=False)

    zone_counts = [0, 0, 0]

    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Identify zone
            zone_id = min(center_x // zone_width, 2)
            zone_counts[zone_id] += 1

            # Draw person box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    # Draw zones and congestion status
    for i in range(3):

        x_start = i * zone_width
        x_end = (i + 1) * zone_width if i < 2 else width

        count = zone_counts[i]

        if count <= LOW_LIMIT:
            status = "LOW"
            color = (0, 255, 0)

        elif count <= HIGH_LIMIT:
            status = "MEDIUM"
            color = (0, 255, 255)

        else:
            status = "HIGH"
            color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x_start, 0),
            (x_end, height),
            color,
            2
        )

        cv2.putText(
            frame,
            f"Zone {i+1}: {count} | {status}",
            (x_start + 10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        if status == "HIGH":
            cv2.putText(
                frame,
                f"WARNING: HIGH CROWD IN ZONE {i+1}",
                (20, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

    cv2.imshow("Crowd Congestion Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
