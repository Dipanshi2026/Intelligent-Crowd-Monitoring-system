
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not connected!")
    exit()

previous_positions = {}
movement_threshold = 5

print("Movement Analysis Started!")
print("Press Q to close.")

while True:
    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame.")
        break

    # Detect and track people
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        verbose=False
    )

    boxes = results[0].boxes
    people_count = len(boxes)

    if boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().numpy()

        for track_id, box in zip(track_ids, coordinates):

            x1, y1, x2, y2 = map(int, box)

            # Calculate center position
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            current_position = (center_x, center_y)

            direction = "NEW"

            if track_id in previous_positions:

                old_x, old_y = previous_positions[track_id]

                dx = center_x - old_x
                dy = center_y - old_y

                if abs(dx) > movement_threshold or abs(dy) > movement_threshold:

                    if abs(dx) > abs(dy):
                        direction = "RIGHT" if dx > 0 else "LEFT"
                    else:
                        direction = "DOWN" if dy > 0 else "UP"

                    cv2.arrowedLine(
                        frame,
                        (old_x, old_y),
                        current_position,
                        (0, 255, 0),
                        2
                    )
                else:
                    direction = "STATIONARY"

            # Save current position
            previous_positions[track_id] = current_position

            # Draw person box and information
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                current_position,
                4,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                f"ID: {track_id} | {direction}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

    # Display people count
    cv2.putText(
        frame,
        f"People Detected: {people_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow("Crowd Movement Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
