# Realtime Detection with Wireless Cameras (GUI)

This guide shows how to run realtime YOLO detection from USB cameras, RTSP streams, and MJPEG URLs, then save MP4 event segments when selected objects are detected.

## Open Realtime Control

In Annolid desktop, open the **Realtime Control** dock from the Tools/Realtime menu.

At the top of the panel, the **Realtime Session** header displays live session state (`Idle`, `Starting`, `Running`, `Reconnecting`, `Stopping`, `Error`) along with live `FPS`, `Latency`, `Detections`, `Clips`, and active `Source` telemetry.

Below the telemetry strip, settings are organized into two tabs:

1. `Setup`
2. `Run & Output`

## Setup Tab

### 1. Select a model

- Choose a realtime-compatible preset (YOLO / YOLOE or MediaPipe) from **Preset**, or
- Select **Custom…** and browse to your own `*.pt`, `*.onnx`, `*.engine`, `*.mlpackage`, or `*.task` model.
- Enable **View only (no detection or inference)** when you only want to watch a camera or video stream. In this mode Annolid skips model loading, inference, bot detection reports, and detection-triggered clips while preserving your saved inference checkboxes for when you turn View only back off.

### 2. Enter and test camera source

In **Camera / Stream**, you can use:

- USB camera index: `0`
- RTSP: `rtsp://camera-host:554/stream1`
- RTP multicast: `rtp://@239.0.0.1:5004`
- MJPEG URL: `http://camera-host/img/video.mjpeg`
- Local video file path (via **File…**)

Click **Test** to probe the camera or network URL in the background and confirm resolution and frame rate before starting a session.

For many IP cameras that expose a control page such as `http://camera.local/img/main.cgi?next_file=main.htm`, Annolid automatically normalizes it to `.../img/video.mjpeg`.

### 3. Configure transport and endpoints

- **RTSP Transport**: `Auto` (default), `TCP`, or `UDP`
- **Target Behaviours**: optional comma-separated labels to focus reporting.
- Expand **Network & ZMQ Endpoints** only if you need a custom remote server or custom **Publisher Bind** / **Subscriber Address** ports (an inline warning appears if the ports do not match).

## Run & Output Tab

### 1. Performance & Viewer

- **Preferred Viewer**: `PyQt Canvas` or `Three.js Viewer`
- **Frame Size** (`Width × Height`), **Max FPS**, and **Confidence** threshold
- **Publish frames to GUI** and **Send annotated frames**

### 2. Interactive & Blink Controls

- **Enable Eye Control** and **Enable Hand Control** (can also be toggled live while a Three.js realtime session is running)
- **Classify Eye Blinks** (available when a MediaPipe Face model is selected), with **Blink EAR Threshold** and **Blink Min Frames**

### 3. Recording & Logging

- **Log detections to NDJSON** with optional output directory
- Enable **Save MP4 segments on detections** and set:
  - **Segment Targets**: default `animal,car,person`
  - **Segment Output**: folder path for event clips (with **Browse…**)
  - **Prebuffer**: seconds before first detection
  - **Postbuffer**: seconds after last detection
  - **Min Duration / Max Duration**: clip length bounds

This records only when detections match the target classes.

### 4. Bot Reports & Cloud Upload

Expand **Bot Reports & Cloud Upload** to enable Annolid Bot detection digests, email alerts, or automatic Google Drive upload of saved detection clips (uploads run in the background without blocking the UI).

## Start, Inspect Logs, and Stop

- Click **Start Realtime** (or **Start Viewer** in view-only mode) to launch
- Monitor live FPS, latency, detections, and clip counts in the top telemetry strip
- Click **Open Logs** to jump directly to the saved clips or NDJSON logs directory
- Click **Stop** to end realtime inference or viewing

## Recommended Wireless Camera Preset

Use this as a starting point for IP cameras:

- Source: `http://camera-host/img/video.mjpeg`
- Max FPS: `15`
- Confidence: `0.25`
- Save segments: enabled
- Segment targets: `animal,car,person`
- Pre/Post buffer: `2.0 / 3.0`

## Troubleshooting

- Stream does not open:
  - verify camera URL in browser first,
  - try RTSP with `TCP` transport,
  - check firewall/network route from Annolid host to camera.
- Black or stuttering frames:
  - lower **Frame Width/Height**,
  - reduce **Max FPS**,
  - prefer `TCP` for unstable Wi‑Fi.
- No MP4 clips saved:
  - confirm **Save MP4 segments on detections** is enabled,
  - ensure detected class names match **Segment Targets**,
  - verify output folder is writable.
- High latency:
  - reduce input resolution and FPS,
  - use wired Ethernet for camera uplink when possible.

## Related

- [Video Processing with FFmpeg](video_ffmpeg_processing.md)
- [Tutorials Overview](../tutorials.md)
