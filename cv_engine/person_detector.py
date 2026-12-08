
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found!")
    exit()

entry_count = 0
exit_count = 0

# Previous position of each tracked person
previous_positions = {}

print("Entry Exit Monitoring Started")
print("Press Q to exit")

while True:
    success, frame = camera.read()

    if not success:
        break

    height, width = frame.shape[:2]
    line_y = height // 2

    results = model.track(
        frame,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        verbose=False
    )

    boxes = results[0].boxes

    if boxes.id is not None:
        for box in boxes:
            track_id = int(box.id[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Person center position
            center_y = (y1 + y2) // 2

            if track_id in previous_positions:
                previous_y = previous_positions[track_id]

                # Entry: top to bottom
                if previous_y < line_y <= center_y:
                    entry_count += 1

                # Exit: bottom to top
                elif previous_y > line_y >= center_y:
                    exit_count += 1

            previous_positions[track_id] = center_y

    annotated_frame = results[0].plot()

    # Draw virtual line
    cv2.line(
        annotated_frame,
        (0, line_y),
        (width, line_y),
        (0, 255, 255),
        2
    )

    current_crowd = entry_count - exit_count

    cv2.putText(
        annotated_frame,
        f"Entries: {entry_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 0), 2
    )

    cv2.putText(
        annotated_frame,
        f"Exits: {exit_count}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 0, 255), 2
    )

    cv2.putText(
        annotated_frame,
        f"Current Crowd: {current_crowd}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2
    )

    cv2.imshow("Crowd Entry Exit Monitoring", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
