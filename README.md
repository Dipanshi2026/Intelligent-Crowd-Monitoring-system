
# Intelligent Crowd Monitoring & Entry Management System

## About the Project

The Intelligent Crowd Monitoring & Entry Management System is a computer vision-based project designed to monitor crowd activity, estimate venue occupancy, analyse movement patterns, and identify potential congestion.

The system will analyse video footage from CCTV cameras and provide useful information to monitoring staff through a web-based dashboard.

## Problem Statement

Monitoring large crowds manually is challenging, especially during college events, festivals, concerts, and other public gatherings.

It can be difficult for security staff to continuously monitor multiple camera feeds, identify overcrowded areas, and respond quickly to congestion.

This project aims to assist monitoring teams through automated video analysis and timely alerts.

## Key Features (Planned)

- Person detection using YOLO.
- Automatic people counting.
- Entry and exit monitoring.
- Venue occupancy estimation.
- Crowd density analysis.
- Movement tracking.
- Congestion indicator detection.
- Administrator dashboard.
- Alerts and historical reports.

## Technology Stack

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
 e7542d941ae34ff8e9c3ff5ccf99bdbb553e6334

| Technology | Purpose |
|---|---|
| Python | Core programming |
| OpenCV | Video processing |
<<<<<<< HEAD
| YOLO | Person detection |
| ByteTrack | Object tracking |
| Django | Backend development |
| SQL | Database management |
| HTML, CSS, JavaScript | Frontend development |

## Project Structure

```text
Intelligent-Crowd-Monitoring-System/
│
├── docs/
├── cv_engine/
├── web_app/
├── data/
├── venv/
│
├── README.md
└── requirements.txt
```

## Development Approach

The project will be developed in phases:

1. Python fundamentals and environment setup.
2. Computer vision and video processing.
3. Person detection and counting.
4. Entry and exit tracking.
5. Crowd density and movement analysis.
6. Django backend and database integration.
7. Dashboard and alert management.
8. Testing and deployment.

## Current Status

Project setup and initial documentation are in progress.

## Important Note

This system is intended to support human monitoring teams. It provides crowd-related information and congestion indicators; final safety decisions and physical crowd management remain the responsibility of authorized personnel.

## Recorded CCTV Video Analysis

See [docs/RECORDED_VIDEO_SETUP.md](docs/RECORDED_VIDEO_SETUP.md) for setup and usage of the recorded-video upload and annotated playback feature.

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
 e7542d941ae34ff8e9c3ff5ccf99bdbb553e6334
