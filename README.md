# Intelligent-Crowd-Monitoring-system

## About the Project

The Intelligent Crowd Monitoring System is a computer vision-based application designed to monitor crowd density, detect people, track their movement, and identify congestion in different zones.

The system supports live camera monitoring and recorded video analysis through an interactive web dashboard.

## Key Features

- Real-time person detection.
- Multi-object tracking with tracking IDs.
- Person re-identification support.
- Three-zone crowd monitoring.
- Crowd density and congestion analysis.
- Automated crowd alerts.
- Live camera monitoring.
- Recorded video upload and processing.
- Crowd records and movement history.
- Interactive web dashboard.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| OpenCV | Video processing |
| YOLOv8n | Person detection |
| ByteTrack | Object tracking |
| OSNet | Person re-identification |
| Django | Backend framework |
| HTML, CSS, JavaScript | Frontend |
| Docker | Application containerization |

## System Workflow

1. Input is received from a live camera or uploaded video.
2. OpenCV processes the video frames.
3. YOLOv8n detects people.
4. ByteTrack tracks detected people across frames.
5. OSNet supports person re-identification.
6. The frame is divided into three monitoring zones.
7. Crowd density and congestion levels are analysed.
8. Django manages the backend and stores records.
9. The dashboard displays crowd statistics, alerts and movement history.

## Project Structure

- `cv_engine/` – Computer vision and video processing modules.
- `web_app/` – Django web application.
- `backend_sender.py` – Communication between CV engine and backend.
- `dashboard.html` – Monitoring dashboard.
- `Dockerfile` – Docker image configuration.
- `docker-compose.yml` – Container orchestration configuration.

## Project Objective

The objective is to automate crowd observation and provide useful information about crowd distribution, movement and congestion to support better crowd management.

## Project Status

Developed as an academic project. Features and deployment configurations are subject to ongoing testing and improvement.
