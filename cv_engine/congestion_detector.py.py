
import cv2
import time
import os
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from torchreid.utils import FeatureExtractor

from backend_sender import send_crowd_data, send_movement_data


# ==================================================
# PATH SETTINGS
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FRAME_PATH = os.path.join(
    BASE_DIR, "data", "latest_frame.jpg"
)

TRACKER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "custom_bytetrack.yaml"
)

os.makedirs(os.path.dirname(FRAME_PATH), exist_ok=True)


# ==================================================
# MODEL SETTINGS
# ==================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

print("Downloading/loading OSNet ReID model...")

WEIGHT_NAME = (
    "osnet_x0_25_msmt17_combineall_256x128_"
    "amsgrad_ep150_stp60_lr0.0015_b64_fb10_"
    "softmax_labelsmooth_flip_jitter.pth"
)

WEIGHT_PATH = hf_hub_download(
    repo_id="kaiyangzhou/osnet",
    filename=WEIGHT_NAME
)

reid_model = FeatureExtractor(
    model_name="osnet_x0_25",
    model_path=WEIGHT_PATH,
    device=DEVICE,
    verbose=False
)

print("OSNet Person ReID Loaded!")


# ==================================================
# CAMERA
# ==================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not connected!")
    exit()


# ==================================================
# CROWD SETTINGS
# ==================================================

LOW_LIMIT = 2
HIGH_LIMIT = 5

SEND_INTERVAL = 5
last_send_time = 0

FRAME_SAVE_INTERVAL = 0.1
last_frame_save_time = 0


# ==================================================
# PERSON REIDENTIFICATION SETTINGS
# ==================================================

MEMORY_SECONDS = 60
TRACK_LOST_GRACE = 1.0

SIMILARITY_THRESHOLD = 0.60
MATCH_MARGIN = 0.04

FEATURE_UPDATE_INTERVAL = 3
MAX_FEATURES_PER_PERSON = 6

tracker_to_person = {}
lost_gallery = []

next_person_id = 1

previous_zones = {}
transition_history = []

frame_number = 0

print("Intelligent Crowd Monitoring Started!")
print("Person ReID memory: 60 seconds")
print("Press Q to close camera.")


# ==================================================
# FEATURE EXTRACTION
# ==================================================

def extract_features(crops):

    if not crops:
        return []

    try:

        features = reid_model(crops)

        features = F.normalize(
            features,
            p=2,
            dim=1
        )

        return features.cpu().numpy()

    except Exception as error:

        print("ReID feature extraction error:", error)

        return [None] * len(crops)


# ==================================================
# MATCH LOST PERSON
# ==================================================

def find_matching_person(
    feature,
    current_time,
    allow_close_match=False
):

    if feature is None or not lost_gallery:
        return None

    candidates = []

    for index, person in enumerate(lost_gallery):

        if current_time - person["last_seen"] > MEMORY_SECONDS:
            continue

        saved_features = person.get("features", [])

        if not saved_features and person.get("feature") is not None:
            saved_features = [person["feature"]]

        if not saved_features:
            continue

        similarity = max(
            float(np.dot(feature, saved_feature))
            for saved_feature in saved_features
        )

        candidates.append(
            (similarity, index, person["person_id"])
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    best_similarity, best_index, best_person_id = candidates[0]

    print(
        f"ReID best candidate: ID {best_person_id}, "
        f"similarity={best_similarity:.3f}"
    )

    if best_similarity < SIMILARITY_THRESHOLD:

        print("ReID score too low; registering a new ID.")
        return None

    if len(candidates) > 1:

        second_similarity = candidates[1][0]

        if best_similarity - second_similarity < MATCH_MARGIN:

            if allow_close_match:

                print(
                    "Single-person scene: using the best ReID "
                    "candidate despite a close second score."
                )

            else:

                print(
                    "Ambiguous ReID match; registering a new ID "
                    "to avoid a false identity."
                )

                return None

    print(
        f"Recovered Person ID {best_person_id} "
        f"(Similarity: {best_similarity:.3f})"
    )

    return best_index


# ==================================================
# MAIN LOOP
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read camera frame.")
            break

        frame_number += 1

        height, width = frame.shape[:2]

        zone_width = max(width // 3, 1)

        current_time = time.time()

        # ------------------------------------------
        # YOLO + BYTETRACK
        # ------------------------------------------

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            tracker=TRACKER_PATH,
            verbose=False
        )

        boxes = results[0].boxes

        detections = []

        if boxes is not None and boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()
            coordinates = boxes.xyxy.cpu().numpy()

            for track_id, box in zip(track_ids, coordinates):

                x1, y1, x2, y2 = map(int, box)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    (track_id, x1, y1, x2, y2)
                )

        active_tracker_ids = {
            item[0] for item in detections
        }

        # ------------------------------------------
        # MOVE DISAPPEARED TRACKS INTO LOST GALLERY
        # ------------------------------------------

        for old_track_id in list(tracker_to_person.keys()):

            info = tracker_to_person[old_track_id]

            if old_track_id not in active_tracker_ids:

                missing_time = (
                    current_time - info["last_seen"]
                )

                if missing_time >= TRACK_LOST_GRACE:

                    saved_features = info.get("features", [])

                    if not saved_features and info["feature"] is not None:
                        saved_features = [info["feature"]]

                    if saved_features:

                        lost_gallery.append({
                            "person_id": info["person_id"],
                            "feature": info["feature"],
                            "features": [
                                item.copy()
                                for item in saved_features
                            ],
                            "last_seen": info["last_seen"]
                        })

                    del tracker_to_person[old_track_id]

        # ------------------------------------------
        # REMOVE EXPIRED LOST PERSONS
        # ------------------------------------------

        lost_gallery = [
            person
            for person in lost_gallery
            if current_time - person["last_seen"] <= MEMORY_SECONDS
        ]

        # ------------------------------------------
        # PREPARE REID CROPS
        # ------------------------------------------

        crops = []
        crop_detection_indices = []

        for index, detection in enumerate(detections):

            track_id, x1, y1, x2, y2 = detection

            needs_feature = (
                track_id not in tracker_to_person
                or frame_number % FEATURE_UPDATE_INTERVAL == 0
            )

            if not needs_feature:
                continue

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            crop_rgb = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB
            )

            crops.append(crop_rgb)
            crop_detection_indices.append(index)

        extracted = extract_features(crops)

        features_by_detection = {}

        for index, feature in zip(
            crop_detection_indices,
            extracted
        ):

            if feature is not None:
                features_by_detection[index] = feature

        # ------------------------------------------
        # ZONE COUNTS
        # ------------------------------------------

        zone_people = [set(), set(), set()]

        for index, detection in enumerate(detections):

            track_id, x1, y1, x2, y2 = detection

            feature = features_by_detection.get(index)

            # --------------------------------------
            # NEW TRACK OR REID RECOVERY
            # --------------------------------------

            if track_id not in tracker_to_person:

                matched_gallery_index = None

                if feature is not None:

                    matched_gallery_index = find_matching_person(
                        feature,
                        current_time,
                        allow_close_match=(len(detections) == 1)
                    )

                if matched_gallery_index is not None:

                    recovered = lost_gallery.pop(
                        matched_gallery_index
                    )

                    person_id = recovered["person_id"]

                    stored_feature = recovered["feature"]

                    stored_features = [
                        item.copy()
                        for item in recovered.get("features", [])
                    ]

                else:

                    person_id = next_person_id
                    next_person_id += 1

                    stored_feature = feature

                    stored_features = (
                        [feature.copy()]
                        if feature is not None
                        else []
                    )

                    print(
                        f"New Person Registered: ID {person_id}"
                    )

                tracker_to_person[track_id] = {
                    "person_id": person_id,
                    "last_seen": current_time,
                    "feature": stored_feature,
                    "features": stored_features[
                        -MAX_FEATURES_PER_PERSON:
                    ]
                }

            # --------------------------------------
            # EXISTING TRACK
            # --------------------------------------

            info = tracker_to_person[track_id]

            info["last_seen"] = current_time

            if feature is not None:

                feature_bank = info.setdefault("features", [])

                feature_bank.append(feature.copy())

                if len(feature_bank) > MAX_FEATURES_PER_PERSON:
                    feature_bank.pop(0)

                feature_mean = np.mean(
                    np.stack(feature_bank, axis=0),
                    axis=0
                )

                norm = np.linalg.norm(feature_mean)

                if norm > 0:
                    info["feature"] = feature_mean / norm

            person_id = info["person_id"]

            # --------------------------------------
            # ZONE IDENTIFICATION
            # --------------------------------------

            center_x = (x1 + x2) // 2

            zone_id = min(
                center_x // zone_width,
                2
            )

            zone_people[zone_id].add(person_id)

            # --------------------------------------
            # MOVEMENT HISTORY
            # --------------------------------------

            if person_id in previous_zones:

                old_zone = previous_zones[person_id]

                if old_zone != zone_id:

                    message = (
                        f"ID {person_id}: "
                        f"Zone {old_zone + 1} "
                        f"-> Zone {zone_id + 1}"
                    )

                    transition_history.append(message)

                    send_movement_data(
                        person_id,
                        old_zone + 1,
                        zone_id + 1
                    )

                    print(message)

            previous_zones[person_id] = zone_id

            # --------------------------------------
            # DRAW TRACKING BOX
            # --------------------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Person ID: {person_id}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

        # ------------------------------------------
        # ZONE STATUS
        # ------------------------------------------

        zone_counts = []
        zone_statuses = []

        for i in range(3):

            x_start = i * zone_width

            x_end = (
                (i + 1) * zone_width
                if i < 2
                else width
            )

            count = len(zone_people[i])

            if count <= LOW_LIMIT:

                status = "LOW"
                color = (0, 255, 0)

            elif count <= HIGH_LIMIT:

                status = "MEDIUM"
                color = (0, 255, 255)

            else:

                status = "HIGH"
                color = (0, 0, 255)

            zone_counts.append(count)
            zone_statuses.append(status)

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

        # ------------------------------------------
        # SEND CROWD DATA
        # ------------------------------------------

        if current_time - last_send_time >= SEND_INTERVAL:

            send_crowd_data(
                zone_counts,
                zone_statuses
            )

            last_send_time = current_time

        # ------------------------------------------
        # DISPLAY MOVEMENT HISTORY
        # ------------------------------------------

        cv2.putText(
            frame,
            "Recent Zone Movements:",
            (10, height - 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        for i, message in enumerate(
            transition_history[-5:]
        ):

            cv2.putText(
                frame,
                message,
                (10, height - 120 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

        # ------------------------------------------
        # SAVE FRAME FOR DJANGO
        # ------------------------------------------

        if current_time - last_frame_save_time >= FRAME_SAVE_INTERVAL:

            cv2.imwrite(FRAME_PATH, frame)

            last_frame_save_time = current_time

        # ------------------------------------------
        # SHOW CAMERA
        # ------------------------------------------

        cv2.imshow(
            "Intelligent Crowd Monitoring",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):

            print("Closing camera...")
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("Camera released successfully.")
