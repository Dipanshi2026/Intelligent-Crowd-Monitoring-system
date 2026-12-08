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

| Technology | Purpose |
|---|---|
| Python | Core programming |
| OpenCV | Video processing |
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
