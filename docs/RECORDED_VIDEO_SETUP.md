# Recorded CCTV Video Analysis - Setup

This update adds a recorded-video workflow to the existing dashboard without removing Live Camera.

## What was added
- Upload MP4, AVI, MOV, or MKV CCTV recordings from **Live Monitoring**.
- Background processing so the Django upload request does not wait for the full video.
- YOLO person detection + ByteTrack tracking + OSNet ReID features.
- Three vertical zones, person IDs, zone counts, and LOW / MEDIUM / HIGH labels drawn onto the output.
- Crowd and movement records are sent to the existing Django APIs.
- HIGH transitions use the existing alert table and dashboard siren/notification flow.
- Annotated MP4 playback appears in the same dashboard after processing completes.

## Run
1. Keep the project virtual environment and installed packages as before.
2. Start Django in one PowerShell window:

   ```powershell
   cd C:\Projects\Intelligent-Crowd-Monitoring-System\web_app
   ..\venv\Scripts\Activate.ps1
   python manage.py runserver
   ```

3. Open `http://127.0.0.1:8000/`.
4. In the dashboard, open **Live Monitoring**.
5. Enable the Security Siren once in the browser if you want automatic audio alerts.
6. Under **Recorded CCTV Video Analysis**, choose a video and click **Upload & Analyse Video**.
7. Wait while the models load and frames are analysed. The annotated playback appears below when complete.

## Notes
- No database migration is required; existing CrowdRecord, CrowdAlert, and MovementRecord models are reused.
- The upload limit is 500 MB. One recorded video is processed at a time.
- Processing speed depends on CPU/GPU, video resolution, and video length. It may take longer than the video's original duration.
- The recorded-video analysis runs inside the Django server process. Keep the server window open until processing completes.
- The browser siren plays on the computer where the dashboard is open; it is not a physical or remote siren.
- OSNet ReID is similarity-based and cannot guarantee identity matching in every frame or camera condition.
- If the processed MP4 does not play in the browser, the local OpenCV build may be using a codec unsupported by that browser. Share the processing message and browser error so the output codec can be adjusted.
