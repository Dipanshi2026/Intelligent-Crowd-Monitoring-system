
import os
import time
import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from torchreid.utils import FeatureExtractor


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_bytetrack.yaml")
YOLO_PATH = os.path.join(PROJECT_ROOT, "yolov8n.pt")
API_CROWD = "http://127.0.0.1:8000/api/receive-crowd-data/"
API_MOVEMENT = "http://127.0.0.1:8000/api/receive-movement/"

LOW_LIMIT = 2
HIGH_LIMIT = 5
MEMORY_SECONDS = 60
SIMILARITY_THRESHOLD = 0.60
MATCH_MARGIN = 0.04
MAX_FEATURES = 6


def _send_crowd(counts, statuses):
    try:
        requests.post(API_CROWD, json={
            "zone_counts": counts,
            "zone_statuses": statuses
        }, timeout=3)
    except requests.RequestException as exc:
        print("Recorded-video crowd API error:", exc)


def _send_movement(person_id, old_zone, new_zone):
    try:
        requests.post(API_MOVEMENT, json={
            "person_id": int(person_id),
            "from_zone": f"Zone {old_zone}",
            "to_zone": f"Zone {new_zone}"
        }, timeout=3)
    except requests.RequestException as exc:
        print("Recorded-video movement API error:", exc)


def _extract_features(extractor, crops):
    if not crops:
        return []
    try:
        values = extractor(crops)
        values = F.normalize(values, p=2, dim=1)
        return values.cpu().numpy()
    except Exception as exc:
        print("Recorded-video ReID feature error:", exc)
        return [None] * len(crops)


def _match_person(feature, gallery, video_seconds):
    if feature is None:
        return None
    candidates = []
    for index, person in enumerate(gallery):
        if video_seconds - person["last_seen"] > MEMORY_SECONDS:
            continue
        bank = person.get("features", [])
        if not bank:
            continue
        score = max(float(np.dot(feature, item)) for item in bank)
        candidates.append((score, index, person["person_id"]))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    best_score, best_index, _ = candidates[0]
    if best_score < SIMILARITY_THRESHOLD:
        return None
    if len(candidates) > 1 and best_score - candidates[1][0] < MATCH_MARGIN:
        return None
    return best_index


def process_recorded_video(input_path, output_path, progress_callback=None):
    """
    Analyse an uploaded CCTV video using the same YOLO + ByteTrack + OSNet
    approach as the live camera pipeline. Writes an annotated MP4 for playback.
    """
    # Reset the previous feed state so HIGH transitions in this recording
    # can create fresh alerts in the existing Django alert pipeline.
    _send_crowd([0, 0, 0], ["LOW", "LOW", "LOW"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading YOLO for recorded CCTV...")
    detector = YOLO(YOLO_PATH)

    print("Loading OSNet ReID for recorded CCTV...")
    weight_name = (
        "osnet_x0_25_msmt17_combineall_256x128_"
        "amsgrad_ep150_stp60_lr0.0015_b64_fb10_"
        "softmax_labelsmooth_flip_jitter.pth"
    )
    weight_path = hf_hub_download(
        repo_id="kaiyangzhou/osnet",
        filename=weight_name
    )
    reid = FeatureExtractor(
        model_name="osnet_x0_25",
        model_path=weight_path,
        device=device,
        verbose=False
    )

    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise RuntimeError("Uploaded video could not be opened. Try MP4 or AVI.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer = None
    frame_index = 0
    tracker_to_person = {}
    lost_gallery = []
    previous_zones = {}
    next_person_id = 1
    last_db_video_second = -5
    summary_counts = [0, 0, 0]
    summary_statuses = ["LOW", "LOW", "LOW"]

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame_index += 1
            height, width = frame.shape[:2]
            zone_width = max(width // 3, 1)
            video_seconds = frame_index / fps

            if writer is None:
                # H.264 is preferred for browser playback; mp4v is a fallback.
                fourcc = cv2.VideoWriter_fourcc(*"avc1")
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if not writer.isOpened():
                    writer.release()
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not create the processed MP4 video.")

            result = detector.track(
                frame,
                persist=True,
                classes=[0],
                tracker=TRACKER_PATH,
                verbose=False
            )[0]
            boxes = result.boxes
            detections = []
            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                coords = boxes.xyxy.cpu().numpy()
                for track_id, box in zip(track_ids, coords):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 > x1 and y2 > y1:
                        detections.append((track_id, x1, y1, x2, y2))

            active_ids = {item[0] for item in detections}
            for old_track_id in list(tracker_to_person):
                info = tracker_to_person[old_track_id]
                if old_track_id not in active_ids:
                    if video_seconds - info["last_seen"] >= 1.0:
                        if info["features"]:
                            lost_gallery.append({
                                "person_id": info["person_id"],
                                "features": [v.copy() for v in info["features"]],
                                "last_seen": info["last_seen"]
                            })
                        del tracker_to_person[old_track_id]

            lost_gallery = [
                item for item in lost_gallery
                if video_seconds - item["last_seen"] <= MEMORY_SECONDS
            ]

            crops, crop_indices = [], []
            for index, detection in enumerate(detections):
                track_id, x1, y1, x2, y2 = detection
                if track_id not in tracker_to_person or frame_index % 3 == 0:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size:
                        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        crop_indices.append(index)
            features = _extract_features(reid, crops)
            feature_by_index = {
                idx: feature for idx, feature in zip(crop_indices, features)
            }

            zone_people = [set(), set(), set()]
            for index, detection in enumerate(detections):
                track_id, x1, y1, x2, y2 = detection
                feature = feature_by_index.get(index)

                if track_id not in tracker_to_person:
                    match_index = _match_person(feature, lost_gallery, video_seconds)
                    if match_index is not None:
                        recovered = lost_gallery.pop(match_index)
                        person_id = recovered["person_id"]
                        bank = [v.copy() for v in recovered["features"]]
                    else:
                        person_id = next_person_id
                        next_person_id += 1
                        bank = [feature.copy()] if feature is not None else []
                    tracker_to_person[track_id] = {
                        "person_id": person_id,
                        "last_seen": video_seconds,
                        "features": bank[-MAX_FEATURES:]
                    }

                info = tracker_to_person[track_id]
                info["last_seen"] = video_seconds
                if feature is not None:
                    info["features"].append(feature.copy())
                    info["features"] = info["features"][-MAX_FEATURES:]

                person_id = info["person_id"]
                center_x = (x1 + x2) // 2
                zone_id = min(center_x // zone_width, 2)
                zone_people[zone_id].add(person_id)

                if person_id in previous_zones and previous_zones[person_id] != zone_id:
                    _send_movement(
                        person_id,
                        previous_zones[person_id] + 1,
                        zone_id + 1
                    )
                previous_zones[person_id] = zone_id

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"Person ID: {person_id}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
                )

            counts, statuses = [], []
            for zone_index in range(3):
                x_start = zone_index * zone_width
                x_end = (zone_index + 1) * zone_width if zone_index < 2 else width
                count = len(zone_people[zone_index])
                if count <= LOW_LIMIT:
                    status, color = "LOW", (0, 255, 0)
                elif count <= HIGH_LIMIT:
                    status, color = "MEDIUM", (0, 255, 255)
                else:
                    status, color = "HIGH", (0, 0, 255)
                counts.append(count)
                statuses.append(status)
                cv2.rectangle(frame, (x_start, 0), (x_end, height), color, 2)
                cv2.putText(
                    frame, f"Zone {zone_index + 1}: {count} | {status}",
                    (x_start + 10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            summary_counts, summary_statuses = counts, statuses
            if video_seconds - last_db_video_second >= 5:
                _send_crowd(counts, statuses)
                last_db_video_second = video_seconds

            cv2.putText(
                frame, "RECORDED CCTV ANALYSIS",
                (10, height - 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2
            )
            writer.write(frame)

            if progress_callback and (frame_index % 10 == 0 or frame_index == total_frames):
                percent = int(frame_index * 100 / total_frames) if total_frames else 0
                progress_callback(percent, frame_index, total_frames)

        if frame_index == 0:
            raise RuntimeError("The uploaded video contains no readable frames.")

        # Persist final crowd state too.
        _send_crowd(summary_counts, summary_statuses)
        if progress_callback:
            progress_callback(100, frame_index, total_frames)

        return {
            "frames_processed": frame_index,
            "duration_seconds": round(frame_index / fps, 2),
            "final_zone_counts": summary_counts,
            "final_zone_statuses": summary_statuses
        }
    finally:
        capture.release()
        if writer is not None:
            writer.release()
