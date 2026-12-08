import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found!")
    exit()

while True:
    success, frame = camera.read()

    if not success:
        break

    results = model(frame, classes=[0], verbose=False)

    person_count = len(results[0].boxes)

    if person_count <= 2:
        density = "LOW"
        color = (0, 255, 0)

    elif person_count <= 5:
        density = "MEDIUM"
        color = (0, 255, 255)

    else:
        density = "HIGH"
        color = (0, 0, 255)

    annotated_frame = results[0].plot()

    cv2.putText(
        annotated_frame,
        f"People: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, color, 2
    )

    cv2.putText(
        annotated_frame,
        f"Crowd Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, color, 2
    )

    cv2.imshow("Crowd Density Analysis", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()