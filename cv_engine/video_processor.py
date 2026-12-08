import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found!")
    exit()

print("Live Camera Started")
print("Press Q to close the camera")

while True:
    success, frame = camera.read()

    if not success:
        print("Unable to read frame")
        break

    cv2.imshow("Crowd Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()