
import json
import os
import sys
import uuid
import threading
from pathlib import Path

from django.shortcuts import render
from django.http import JsonResponse, HttpResponse, FileResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings

from .models import CrowdRecord, CrowdAlert, MovementRecord


def dashboard(request):
    records = CrowdRecord.objects.order_by('-timestamp')[:20]
    alerts = CrowdAlert.objects.order_by('-timestamp')[:10]
    movements = MovementRecord.objects.order_by('-timestamp')[:10]

    latest_zone_data = []

    for zone_name in ["Zone 1", "Zone 2", "Zone 3"]:
        latest_record = CrowdRecord.objects.filter(
            zone=zone_name
        ).order_by("-timestamp").first()

        latest_zone_data.append({
            "zone": zone_name,
            "count": latest_record.people_count if latest_record else 0,
            "status": latest_record.crowd_level if latest_record else "LOW"
        })

    context = {
        'records': records,
        'alerts': alerts,
        'total_alerts': CrowdAlert.objects.count(),
        'movements': movements,
        'latest_zone_data': latest_zone_data,
    }

    return render(request, 'monitoring/dashboard.html', context)


def crowd_data(request):
    records = CrowdRecord.objects.order_by('-timestamp')[:20]
    alerts = CrowdAlert.objects.order_by('-timestamp')[:10]
    movements = MovementRecord.objects.order_by('-timestamp')[:10]

    latest_zone_data = []

    for zone_name in ["Zone 1", "Zone 2", "Zone 3"]:
        latest = CrowdRecord.objects.filter(
            zone=zone_name
        ).order_by("-timestamp").first()

        latest_zone_data.append({
            "zone": zone_name,
            "count": latest.people_count if latest else 0,
            "status": latest.crowd_level if latest else "LOW"
        })

    return JsonResponse({
        'crowd_data': [
            {
                'zone': record.zone,
                'people_count': record.people_count,
                'crowd_level': record.crowd_level,
                'timestamp': record.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            }
            for record in records
        ],
        'latest_zone_data': latest_zone_data,
        'alerts': [
            {
                'id': alert.id,
                'zone': alert.zone,
                'people_count': alert.people_count,
                'message': alert.message,
                'status': alert.status,
                'timestamp': alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')
            }
            for alert in alerts
        ],
        'movements': [
            {
                'person_id': movement.person_id,
                'from_zone': movement.from_zone,
                'to_zone': movement.to_zone,
                'timestamp': movement.timestamp.strftime('%Y-%m-%d %H:%M:%S')
            }
            for movement in movements
        ],
        'total_alerts': CrowdAlert.objects.count()
    })


@csrf_exempt
def receive_crowd_data(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST method required'}, status=405)

    try:
        data = json.loads(request.body)

        zone_counts = data.get('zone_counts', [])
        zone_statuses = data.get('zone_statuses', [])

        if len(zone_counts) != 3 or len(zone_statuses) != 3:
            return JsonResponse(
                {'error': 'Exactly 3 zones required'},
                status=400
            )

        for i in range(3):
            zone_name = f'Zone {i + 1}'
            count = int(zone_counts[i])
            status = str(zone_statuses[i]).upper()

            if count < 0 or status not in ['LOW', 'MEDIUM', 'HIGH']:
                return JsonResponse(
                    {'error': 'Invalid crowd data'},
                    status=400
                )

            # Check the previous status before saving the new record.
            previous_record = CrowdRecord.objects.filter(
                zone=zone_name
            ).order_by('-timestamp').first()

            CrowdRecord.objects.create(
                zone=zone_name,
                people_count=count,
                crowd_level=status
            )

            # Create an alert only when the zone enters HIGH status.
            if status == 'HIGH' and (
                previous_record is None
                or previous_record.crowd_level != 'HIGH'
            ):
                CrowdAlert.objects.create(
                    zone=zone_name,
                    people_count=count,
                    message=(
                        f'HIGH CROWD ALERT: {zone_name} '
                        f'has {count} people!'
                    )
                )

        return JsonResponse({
            'message': 'Crowd data saved successfully'
        })

    except (ValueError, TypeError, json.JSONDecodeError):
        return JsonResponse(
            {'error': 'Invalid data format'},
            status=400
        )


@csrf_exempt
def receive_movement_data(request):
    if request.method != 'POST':
        return JsonResponse(
            {'error': 'POST required'},
            status=405
        )

    try:
        data = json.loads(request.body)

        MovementRecord.objects.create(
            person_id=int(data['person_id']),
            from_zone=data['from_zone'],
            to_zone=data['to_zone']
        )

        return JsonResponse({
            'message': 'Movement saved successfully'
        })

    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return JsonResponse(
            {'error': 'Invalid movement data'},
            status=400
        )


def camera_frame(request):
    frame_path = settings.BASE_DIR.parent / "data" / "latest_frame.jpg"

    if not frame_path.exists():
        return HttpResponse(
            "Camera feed not available yet.",
            status=404
        )

    with open(frame_path, "rb") as image_file:
        response = HttpResponse(
            image_file.read(),
            content_type="image/jpeg"
        )

    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


# ==========================================================
# RECORDED CCTV VIDEO ANALYSIS
# ==========================================================

RECORDED_JOBS = {}
RECORDED_JOBS_LOCK = threading.Lock()
MAX_RECORDED_VIDEO_SIZE = 500 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _recorded_video_worker(job_id, input_path, output_path):
    project_root = Path(settings.BASE_DIR).parent
    cv_engine_path = project_root / "cv_engine"
    reid_path = project_root / "deep-person-reid"
    if str(cv_engine_path) not in sys.path:
        sys.path.insert(0, str(cv_engine_path))
    if str(reid_path) not in sys.path:
        sys.path.insert(0, str(reid_path))

    def update_progress(percent, frame_number, total_frames):
        with RECORDED_JOBS_LOCK:
            job = RECORDED_JOBS.get(job_id)
            if job:
                job["progress"] = max(0, min(100, int(percent)))
                job["message"] = (
                    f"Analysing frame {frame_number}"
                    + (f" of {total_frames}" if total_frames else "")
                )

    try:
        from recorded_video_processor import process_recorded_video

        with RECORDED_JOBS_LOCK:
            RECORDED_JOBS[job_id]["status"] = "processing"
            RECORDED_JOBS[job_id]["message"] = (
                "Loading YOLO and OSNet models. This may take a little time..."
            )

        summary = process_recorded_video(
            input_path,
            output_path,
            progress_callback=update_progress
        )

        with RECORDED_JOBS_LOCK:
            RECORDED_JOBS[job_id].update({
                "status": "completed",
                "progress": 100,
                "message": "Video analysis completed. Your annotated video is ready.",
                "output_url": f"/recorded-video/{job_id}/",
                "summary": summary
            })

    except Exception as exc:
        print("Recorded video processing failed:", repr(exc))
        with RECORDED_JOBS_LOCK:
            if job_id in RECORDED_JOBS:
                RECORDED_JOBS[job_id].update({
                    "status": "failed",
                    "message": str(exc)[:500]
                })


@csrf_exempt
def upload_recorded_video(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST method required"}, status=405)

    uploaded_video = request.FILES.get("video")
    if not uploaded_video:
        return JsonResponse({"error": "Please select a video first."}, status=400)

    extension = Path(uploaded_video.name).suffix.lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        return JsonResponse({
            "error": "Unsupported format. Upload MP4, AVI, MOV or MKV."
        }, status=400)

    if uploaded_video.size > MAX_RECORDED_VIDEO_SIZE:
        return JsonResponse({
            "error": "Video is too large. Maximum allowed size is 500 MB."
        }, status=400)

    with RECORDED_JOBS_LOCK:
        if any(job.get("status") in {"queued", "processing"} for job in RECORDED_JOBS.values()):
            return JsonResponse({
                "error": "Another recorded video is already being processed. Please wait."
            }, status=409)

    project_root = Path(settings.BASE_DIR).parent
    input_dir = project_root / "data" / "videos" / "input"
    output_dir = project_root / "data" / "videos" / "processed"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex
    input_path = input_dir / f"{job_id}{extension}"
    output_path = output_dir / f"{job_id}.mp4"

    with open(input_path, "wb+") as destination:
        for chunk in uploaded_video.chunks():
            destination.write(chunk)

    with RECORDED_JOBS_LOCK:
        RECORDED_JOBS[job_id] = {
            "status": "queued",
            "progress": 0,
            "message": "Video uploaded. Waiting for analysis to start.",
            "output_url": None
        }

    worker = threading.Thread(
        target=_recorded_video_worker,
        args=(job_id, str(input_path), str(output_path)),
        daemon=True
    )
    worker.start()

    return JsonResponse({
        "job_id": job_id,
        "status": "queued",
        "message": "Video uploaded successfully. Analysis has started."
    })


def recorded_video_status(request, job_id):
    with RECORDED_JOBS_LOCK:
        job = RECORDED_JOBS.get(job_id)

    if not job:
        return JsonResponse({"error": "Video job not found. Upload the video again."}, status=404)

    return JsonResponse(job)


def processed_recorded_video(request, job_id):
    with RECORDED_JOBS_LOCK:
        job = RECORDED_JOBS.get(job_id)

    if not job or job.get("status") != "completed":
        return HttpResponse("Processed video is not ready.", status=404)

    output_path = (
        Path(settings.BASE_DIR).parent
        / "data" / "videos" / "processed" / f"{job_id}.mp4"
    )
    if not output_path.exists():
        return HttpResponse("Processed video file not found.", status=404)

    response = FileResponse(open(output_path, "rb"), content_type="video/mp4")
    response["Content-Disposition"] = f'inline; filename="crowd-analysis-{job_id[:8]}.mp4"'
    response["Cache-Control"] = "no-cache"
    return response
