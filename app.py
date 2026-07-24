"""
Fire Detection Web Application - Flask Backend

A web-based fire detection system that processes live camera feeds,
uploaded images, and uploaded videos. Uses OpenCV + NumPy for
HSV-based fire detection with water splash particle effects.

Routes:
    /               - Main page (index.html)
    /video_feed     - MJPEG stream from live webcam with detection
    /camera/start   - Start the webcam
    /camera/stop    - Stop the webcam
    /camera/status  - Get camera status
    /upload/photo   - Upload an image for fire detection
    /upload/video   - Upload a video for fire detection processing
    /processed_video_feed/<file_id> - MJPEG stream of processed video
"""

import os
import math
import uuid
import time
import threading
import cv2
import numpy as np
from flask import (
    Flask,
    render_template,
    Response,
    request,
    jsonify,
    send_file,
    url_for,
)
from werkzeug.utils import secure_filename

from detection.fire_detector import FireDetector, DetectionConfig
from effects.water_splash import WaterSplashEngine, SplashConfig
from ml_model.fire_classifier_transfer import FireTransferClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_IMAGE_SIZE = 16 * 1024 * 1024  # 16 MB
MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500 MB

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_SIZE

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
camera = None
camera_lock = threading.Lock()
camera_active = False
camera_fps = 0.0

# Shared detector and splash engine (created once, reused)
detector = FireDetector(
    DetectionConfig(
        min_area=200,
        sensitivity=0.5,
    )
)
splash_engine = WaterSplashEngine(
    SplashConfig(
        gravity=350.0,
        particles_per_fire=25,
    )
)

# ML model classifier (lazy-initialized)
classifier = None
detection_mode = "ml"  # "hsv" or "ml" (ML is default now)
ml_confidence_threshold = 0.35  # optimal threshold from Youden's J

# Stores the latest processed frame for snapshot capture
_last_processed_frame = None
_last_processed_frame_lock = threading.Lock()

def get_classifier():
    """Get or initialize the ML classifier (lazy init)."""
    global classifier
    if classifier is None:
        print("  [App] Initializing ML classifier (MobileNetV3-Small, 95.4% accuracy)...")
        classifier = FireTransferClassifier(confidence_threshold=ml_confidence_threshold)
    return classifier

# Store for processed video feeds (file_id -> list of JPEG bytes)
video_buffers = {}
video_buffers_lock = threading.Lock()
video_processing_status = {}  # file_id -> "processing" | "ready" | "error"
video_info = {}  # file_id -> {"total_frames": int, "frame_step": int}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def allowed_image(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_IMAGE_EXTENSIONS


def allowed_video(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_VIDEO_EXTENSIONS


def get_camera():
    """Get or create the shared webcam instance (thread-safe)."""
    global camera, camera_active
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 25)
                camera_active = True
            else:
                camera = None
                camera_active = False
        return camera


def release_camera():
    """Release the webcam (thread-safe)."""
    global camera, camera_active
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
        camera_active = False


def draw_fire_mask_overlay(frame: np.ndarray, mask: np.ndarray, regions) -> np.ndarray:
    """
    Draw a semi-transparent green overlay showing which pixels are
    classified as fire by the HSV mask. This gives visual feedback
    about what the model is detecting at the pixel level.

    Args:
        frame: BGR image to draw on
        mask: Binary fire mask (H, W) with 255 for fire pixels
        regions: List of FireRegion (to only overlay within boxes)

    Returns:
        Frame with green overlay on fire pixels
    """
    if mask is None or np.sum(mask > 0) < 10:
        return frame

    result = frame.copy()
    # Create green overlay
    overlay = np.zeros_like(frame)
    overlay[mask > 0] = (0, 200, 0)  # green

    # Semi-transparent blend (40% green, 60% original)
    alpha = 0.4
    mask_3ch = (mask > 0).astype(float)[:, :, None]
    result = (result * (1 - mask_3ch * alpha) + overlay * (mask_3ch * alpha)).astype(np.uint8)

    return result


def draw_water_targets(frame: np.ndarray, regions, fire_mask: np.ndarray = None) -> np.ndarray:
    """
    Draw blue dot markers at water splash target points.
    Uses fire pixel distribution from the mask to scatter satellite
    dots naturally across the fire area (not just in a circle).

    Args:
        frame: BGR image to draw on
        regions: List of FireRegion objects
        fire_mask: Optional binary mask of fire pixels (for scatter pattern)

    Returns:
        Frame with water target dots
    """
    for r in regions:
        cx, cy = r.centroid

        # ── Center target (bright cyan crosshair) ──
        cv2.circle(frame, (cx, cy), 20, (200, 100, 0), 2)   # outer ring
        cv2.circle(frame, (cx, cy), 8, (255, 200, 0), -1)    # filled dot
        cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)  # bright center
        # Crosshair lines
        cv2.line(frame, (cx - 25, cy), (cx - 12, cy), (255, 200, 0), 1)
        cv2.line(frame, (cx + 12, cy), (cx + 25, cy), (255, 200, 0), 1)
        cv2.line(frame, (cx, cy - 25), (cx, cy - 12), (255, 200, 0), 1)
        cv2.line(frame, (cx, cy + 12), (cx, cy + 25), (255, 200, 0), 1)

        # ── Satellite dots: scatter according to fire pixel distribution ──
        if fire_mask is not None and r.w > 20 and r.h > 20:
            # Use actual fire pixels within the bounding box for scatter positions
            roi_mask = fire_mask[r.y:r.y + r.h, r.x:r.x + r.w]
            ys, xs = np.where(roi_mask > 0)
            if len(xs) >= 8:
                # Randomly sample N points from fire pixels
                n_dots = min(12, len(xs))
                indices = np.random.choice(len(xs), n_dots, replace=False)
                for idx in indices:
                    sx = xs[idx] + r.x
                    sy = ys[idx] + r.y
                    cv2.circle(frame, (sx, sy), 4, (255, 180, 0), -1)
                continue  # skip the uniform circle fallback

        # Fallback: uniform circle satellite dots
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            sx = int(cx + 22 * math.cos(rad))
            sy = int(cy + 22 * math.sin(rad))
            cv2.circle(frame, (sx, sy), 4, (255, 180, 0), -1)

    return frame


def process_image_frame(frame: np.ndarray) -> np.ndarray:
    """
    Run detection + splash on a single frame.
    Returns the annotated frame.

    Detection mode is controlled by global `detection_mode`:
      - "hsv": HSV+LAB color-space based detection (classic)
      - "ml":  PyTorch CNN classifier
    """
    global _last_processed_frame

    if frame is None:
        return frame

    if detection_mode == "ml":
        clf = get_classifier()
        fire_regions = clf.detect_fire_regions(
            frame, min_confidence=ml_confidence_threshold
        )
        # Get the refined fire mask for visualization
        fire_mask = getattr(clf, '_last_refined_mask', None)

        # Layer 1: Fire pixel overlay (green tint on detected pixels)
        if fire_regions:
            frame = draw_fire_mask_overlay(frame, fire_mask, fire_regions)

        # Layer 2: Bounding boxes + labels
        frame = detector.draw_detections(frame, fire_regions)

        # Layer 3: Water target dots (using mask for scatter pattern)
        frame = draw_water_targets(frame, fire_regions, fire_mask)

        # Layer 4: Water splash particles
        frame = splash_engine.render(frame, fire_regions)

        # Layer 5: Status HUD
        frame = detector.draw_status_hud(
            frame, fire_regions, fps=camera_fps,
            source=f"ML CNN ({len(fire_regions)} region(s))"
        )
    else:
        # HSV-based detection
        fire_regions = detector.process_frame(frame)
        # Get HSV fire mask for visualization
        fire_mask = detector.get_fire_mask(frame) if fire_regions else None

        # Layer 1: Fire pixel overlay
        if fire_regions:
            frame = draw_fire_mask_overlay(frame, fire_mask, fire_regions)

        # Layer 2: Bounding boxes + labels
        frame = detector.draw_detections(frame, fire_regions)

        # Layer 3: Water target dots
        frame = draw_water_targets(frame, fire_regions, fire_mask)

        # Layer 4: Water splash particles
        frame = splash_engine.render(frame, fire_regions)

        # Layer 5: Status HUD
        frame = detector.draw_status_hud(frame, fire_regions, fps=camera_fps)

    # Store the processed frame for snapshot capture
    with _last_processed_frame_lock:
        _last_processed_frame = frame.copy()

    return frame


def generate_mjpeg_frames(source="camera", video_cap=None, file_id=None):
    """
    Generate MJPEG frames from a source.

    Args:
        source: "camera" for live webcam, "video" for video file
        video_cap: cv2.VideoCapture object (for video source)
        file_id: file identifier for storing processed frames
    """
    global camera_fps
    frame_count = 0
    start_time = time.time()

    while True:
        frame = None

        if source == "camera":
            with camera_lock:
                if camera is not None and camera.isOpened():
                    ret, frame = camera.read()
                    if not ret:
                        # Try to reconnect
                        release_camera()
                        time.sleep(1)
                        get_camera()
                        continue

        elif source == "video" and video_cap is not None:
            ret, frame = video_cap.read()
            if not ret:
                break  # End of video

        if frame is None:
            # If camera wasn't ready, send a placeholder
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "Camera not available",
                (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            yield _frame_to_jpeg(frame)
            time.sleep(0.5)
            continue

        # Process the frame
        frame = process_image_frame(frame)

        # Update FPS
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed > 0:
            camera_fps = frame_count / elapsed
        if frame_count > 150:
            frame_count = 0
            start_time = time.time()

        # Encode to JPEG
        jpeg_bytes = _frame_to_jpeg(frame)
        if jpeg_bytes is None:
            continue

        # If this is a video being processed, store the buffer
        if file_id is not None:
            with video_buffers_lock:
                if file_id not in video_buffers:
                    video_buffers[file_id] = []
                video_buffers[file_id].append(jpeg_bytes)
                # Keep last 600 frames (~20 seconds)
                if len(video_buffers[file_id]) > 600:
                    video_buffers[file_id] = video_buffers[file_id][-600:]

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
        )


def _frame_to_jpeg(frame: np.ndarray) -> bytes:
    """Convert a numpy frame to JPEG bytes."""
    ret, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ret:
        return None
    return jpeg.tobytes()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main application page."""
    return render_template("index.html")


# -- Camera routes -----------------------------------------------------------

@app.route("/video_feed")
def video_feed():
    """MJPEG stream from live webcam with fire detection."""
    return Response(
        generate_mjpeg_frames(source="camera"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/camera/start", methods=["POST"])
def camera_start():
    """Start the webcam."""
    cam = get_camera()
    if cam and cam.isOpened():
        return jsonify({"status": "ok", "message": "Camera started"})
    return jsonify({"status": "error", "message": "Failed to open camera"}), 500


@app.route("/camera/snapshot", methods=["POST"])
def camera_snapshot():
    """Capture the latest processed frame and save it as a snapshot."""
    global _last_processed_frame
    with _last_processed_frame_lock:
        if _last_processed_frame is None:
            return jsonify({"status": "error", "message": "No frame available"}), 400

        # Save to uploads
        file_id = str(uuid.uuid4())
        output_path = os.path.join(UPLOAD_FOLDER, f"{file_id}.jpg")
        cv2.imwrite(output_path, _last_processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    return jsonify({
        "status": "ok",
        "file_id": file_id,
        "image_url": url_for("get_processed_image", file_id=file_id),
    })


@app.route("/camera/stop", methods=["POST"])
def camera_stop():
    """Stop the webcam."""
    release_camera()
    splash_engine.reset()
    detector.reset_tracking()
    return jsonify({"status": "ok", "message": "Camera stopped"})


@app.route("/camera/status")
def camera_status():
    """Get current camera status."""
    with camera_lock:
        active = camera is not None and camera.isOpened()
    return jsonify({"active": active, "fps": round(camera_fps, 1)})


# -- Photo upload route ------------------------------------------------------

@app.route("/upload/photo", methods=["POST"])
def upload_photo():
    """
    Upload an image file for fire detection.

    Accepts multipart/form-data with field 'image'.
    Returns the processed image with fire detection and water splash overlays.
    """
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400

    if not allowed_image(file.filename):
        return jsonify({"status": "error", "message": "Invalid image format. Supported: PNG, JPG, JPEG, BMP, TIFF"}), 400

    # Read the image
    file_bytes = file.read()
    if len(file_bytes) > MAX_IMAGE_SIZE:
        return jsonify({"status": "error", "message": "Image too large (max 16 MB)"}), 400

    nparr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode image"}), 400

    # Reset tracking for each independent photo analysis
    detector.reset_tracking()

    if detection_mode == "ml":
        clf = get_classifier()
        fire_regions = clf.detect_fire_regions(frame, min_confidence=ml_confidence_threshold)
        fire_mask = getattr(clf, '_last_refined_mask', None)
    else:
        # HSV-based detection
        saved_temp_frames = detector.config.temporal_min_frames
        detector.config.temporal_min_frames = 1
        fire_regions = []
        for _ in range(3):
            fire_regions = detector.process_frame(frame)
        detector.config.temporal_min_frames = saved_temp_frames
        fire_mask = detector.get_fire_mask(frame) if fire_regions else None

    # Draw overlay layers
    if fire_regions:
        frame = draw_fire_mask_overlay(frame, fire_mask, fire_regions)
    frame = detector.draw_detections(frame, fire_regions)
    frame = draw_water_targets(frame, fire_regions, fire_mask)
    frame = splash_engine.render(frame, fire_regions)
    frame = detector.draw_status_hud(frame, fire_regions, source=f"Photo ({detection_mode.upper()})")

    # Save processed image
    file_id = str(uuid.uuid4())
    output_filename = f"{file_id}.jpg"
    output_path = os.path.join(UPLOAD_FOLDER, output_filename)
    cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Clean up splash state
    splash_engine.reset()

    return jsonify(
        {
            "status": "ok",
            "file_id": file_id,
            "fire_count": len(fire_regions),
            "regions": [
                {
                    "x": r.x,
                    "y": r.y,
                    "w": r.w,
                    "h": r.h,
                    "confidence": r.confidence,
                }
                for r in fire_regions
            ],
            "image_url": url_for("get_processed_image", file_id=file_id),
        }
    )


@app.route("/result/photo/<file_id>")
def get_processed_image(file_id):
    """Return a processed image file."""
    # Check if file_id has an extension already
    if "." in file_id:
        path = os.path.join(UPLOAD_FOLDER, file_id)
    else:
        path = os.path.join(UPLOAD_FOLDER, f"{file_id}.jpg")

    if os.path.exists(path):
        return send_file(path, mimetype="image/jpeg")
    return jsonify({"status": "error", "message": "Image not found"}), 404


# -- Mobile/Phone camera frame detection ------------------------------------

@app.route("/detect/frame", methods=["POST"])
def detect_frame():
    """
    Accept a single video frame from a phone/browser camera (via getUserMedia).
    Returns JSON with fire regions + an annotated image URL.

    Accepts multipart/form-data with field 'frame' (JPEG bytes).
    """
    global _last_processed_frame
    if "frame" not in request.files:
        return jsonify({"status": "error", "message": "No frame provided"}), 400

    file = request.files["frame"]
    file_bytes = file.read()
    if len(file_bytes) == 0:
        return jsonify({"status": "error", "message": "Empty frame"}), 400

    nparr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode frame"}), 400

    h, w = frame.shape[:2]

    # Run ML detection
    if detection_mode == "ml":
        clf = get_classifier()
        fire_regions = clf.detect_fire_regions(frame, min_confidence=ml_confidence_threshold)
        fire_mask = getattr(clf, '_last_refined_mask', None)
    else:
        detector.reset_tracking()
        fire_regions = detector.process_frame(frame)
        fire_mask = detector.get_fire_mask(frame) if fire_regions else None

    # Draw annotation layers
    if fire_regions:
        frame = draw_fire_mask_overlay(frame, fire_mask, fire_regions)
    frame = detector.draw_detections(frame, fire_regions)
    frame = draw_water_targets(frame, fire_regions, fire_mask)

    # Optionally save annotated frame
    file_id = str(uuid.uuid4())
    output_path = os.path.join(UPLOAD_FOLDER, f"{file_id}.jpg")
    cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # Store the annotated frame for snapshot capture
    with _last_processed_frame_lock:
        _last_processed_frame = frame.copy()

    # Return compact JSON (lightweight for mobile)
    return jsonify({
        "status": "ok",
        "fire_detected": len(fire_regions) > 0,
        "region_count": len(fire_regions),
        "regions": [
            {
                "x": r.x, "y": r.y, "w": r.w, "h": r.h,
                "confidence": r.confidence,
                "centroid_x": r.centroid[0],
                "centroid_y": r.centroid[1],
            }
            for r in fire_regions
        ],
        "annotated_image_url": url_for("get_processed_image", file_id=file_id),
    })


# -- Video upload route ------------------------------------------------------

@app.route("/upload/video", methods=["POST"])
def upload_video():
    """
    Upload a video file for fire detection processing.

    Accepts multipart/form-data with field 'video'.
    Returns immediately with a file_id and processes in background.
    The processed video can be streamed via /processed_video_feed/<file_id>.
    """
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400

    if not allowed_video(file.filename):
        return jsonify({"status": "error", "message": "Invalid video format. Supported: MP4, AVI, MOV, MKV, WEBM"}), 400

    # Save the uploaded file
    file_id = str(uuid.uuid4())
    original_ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else "mp4"
    input_filename = f"{file_id}_input.{original_ext}"
    input_path = os.path.join(UPLOAD_FOLDER, input_filename)
    file.save(input_path)

    # Mark as processing
    video_processing_status[file_id] = "processing"

    # Start background processing thread
    thread = threading.Thread(
        target=process_video_background, args=(file_id, input_path), daemon=True
    )
    thread.start()

    return jsonify(
        {
            "status": "ok",
            "file_id": file_id,
            "message": "Video processing started",
        }
    )


def process_video_background(file_id: str, input_path: str):
    """
    Process a video file in a background thread.
    Reads frames, runs detection + splash, stores as JPEG buffer.

    Optimizations:
      - Frame skipping: processes every Nth frame (speeds up long videos)
      - Cached detections: skipped frames reuse the last detection result
      - Progress tracking: estimates completion time
    """
    try:
        # Reset tracking for new video sequence
        detector.reset_tracking()
        saved_temp_frames = None
        if detection_mode == "hsv":
            saved_temp_frames = detector.config.temporal_min_frames
            detector.config.temporal_min_frames = 3

        video_cap = cv2.VideoCapture(input_path)
        if not video_cap.isOpened():
            video_processing_status[file_id] = "error"
            return

        # Get video properties
        total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video_cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25
        if total_frames <= 0:
            # Can't determine frame count; read until EOF
            total_frames = None

        # ── Frame skipping ──
        # For long videos, skip frames to speed up processing.
        # Target: process no more than ~300 frames (10 sec at 30fps worth).
        # Fire doesn't flicker faster than ~10Hz, so 10fps is plenty.
        if total_frames and total_frames > 300:
            frame_step = max(1, total_frames // 300)
        else:
            frame_step = 1

        # Store metadata for frontend progress display
        video_info[file_id] = {
            "total_frames": total_frames or 0,
            "frame_step": frame_step,
        }

        # ── Process frames ──
        clf = get_classifier() if detection_mode == "ml" else None
        frame_index = 0
        last_fire_regions = []
        last_fire_mask = None

        while True:
            ret, frame = video_cap.read()
            if not ret:
                break

            # Run detection on every `frame_step`-th frame (or first frame)
            run_detection = (frame_index % frame_step == 0) or frame_index == 0

            if run_detection:
                if detection_mode == "ml":
                    last_fire_regions = clf.detect_fire_regions(
                        frame, min_confidence=ml_confidence_threshold
                    )
                    last_fire_mask = getattr(clf, '_last_refined_mask', None)
                else:
                    last_fire_regions = detector.process_frame(frame)
                    last_fire_mask = detector.get_fire_mask(frame) if last_fire_regions else None

            # Always annotate (using cached detections for skipped frames)
            fire_regions = last_fire_regions
            fire_mask = last_fire_mask

            # Draw overlay layers
            if fire_regions:
                frame = draw_fire_mask_overlay(frame, fire_mask, fire_regions)
            frame = detector.draw_detections(frame, fire_regions)
            frame = draw_water_targets(frame, fire_regions, fire_mask)
            frame = splash_engine.render(frame, fire_regions)
            frame = detector.draw_status_hud(
                frame, fire_regions, fps=fps,
                source=f"Video ({detection_mode.upper()})"
            )

            # Store JPEG
            jpeg_bytes = _frame_to_jpeg(frame)
            if jpeg_bytes:
                with video_buffers_lock:
                    if file_id not in video_buffers:
                        video_buffers[file_id] = []
                    video_buffers[file_id].append(jpeg_bytes)

            frame_index += 1

            # Safety: cap at 6000 frames (prevents infinite loop on corrupted files)
            if frame_index > 6000:
                print(f"  [Video] Capped processing at 6000 frames for {file_id}")
                break

        video_cap.release()
        video_processing_status[file_id] = "ready"

        # Log summary
        actual = len(video_buffers.get(file_id, []))
        skipped = (frame_step - 1) / frame_step * 100 if frame_step > 1 else 0
        print(f"  [Video] Processed {file_id}: {actual} output frames, "
              f"step={frame_step}, skipped {skipped:.0f}% of detections")

    except Exception as e:
        print(f"  [Video] Error processing {file_id}: {e}")
        video_processing_status[file_id] = "error"
        import traceback
        traceback.print_exc()
    finally:
        # Restore temporal config
        if detection_mode == "hsv":
            detector.config.temporal_min_frames = saved_temp_frames
        splash_engine.reset()


@app.route("/processed_video_feed/<file_id>")
def processed_video_feed(file_id):
    """
    MJPEG stream of a processed video.
    If processing is still ongoing, streams frames as they become available.
    """
    return Response(
        generate_processed_frames(file_id),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def generate_processed_frames(file_id: str):
    """Generate MJPEG frames from a processed video buffer."""
    index = 0
    stalled_count = 0

    while True:
        status = video_processing_status.get(file_id, "error")

        with video_buffers_lock:
            buffer = video_buffers.get(file_id, [])

        if index < len(buffer):
            # Send the next frame
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer[index] + b"\r\n"
            )
            index += 1
            stalled_count = 0
        elif status == "ready":
            # All frames sent
            break
        elif status == "error":
            # Error occurred
            break
        else:
            # Still processing, wait for more frames
            stalled_count += 1
            if stalled_count > 300:  # ~30 seconds timeout
                break
            time.sleep(0.1)


@app.route("/video/status/<file_id>")
def video_status(file_id):
    """Get the processing status of a video with progress details."""
    status = video_processing_status.get(file_id, "not_found")
    with video_buffers_lock:
        buffer = video_buffers.get(file_id, [])
    info = video_info.get(file_id, {})
    return jsonify(
        {
            "status": status,
            "frames_processed": len(buffer),
            "total_frames": info.get("total_frames", 0),
            "frame_step": info.get("frame_step", 1),
        }
    )


# -- Settings route ----------------------------------------------------------

@app.route("/settings/sensitivity", methods=["POST"])
def set_sensitivity():
    """Adjust detection sensitivity.
    
    In HSV mode: controls detector sensitivity (0.1-1.0).
    In ML mode: maps to confidence threshold (0.05-0.80).
    """
    global ml_confidence_threshold
    data = request.get_json()
    if data and "sensitivity" in data:
        sensitivity = max(0.1, min(1.0, float(data["sensitivity"])))
        
        # HSV mode
        detector.config.sensitivity = sensitivity
        
        # ML mode: map sensitivity (0.1→1.0) to threshold (0.80→0.05)
        # Higher sensitivity = lower threshold = more detections
        ml_confidence_threshold = 0.05 + (1.0 - sensitivity) * 0.75
        
        return jsonify({
            "status": "ok",
            "sensitivity": sensitivity,
            "ml_threshold": round(ml_confidence_threshold, 2),
        })
    return jsonify({"status": "error", "message": "Invalid sensitivity value"}), 400


@app.route("/settings/detection_mode", methods=["POST"])
def set_detection_mode():
    """Switch between HSV and ML detection modes."""
    global detection_mode
    data = request.get_json()
    if data and "mode" in data:
        mode = str(data["mode"]).lower()
        if mode not in ("hsv", "ml"):
            return jsonify({"status": "error", "message": "Mode must be 'hsv' or 'ml'"}), 400
        detection_mode = mode
        if mode == "ml":
            # Trigger lazy initialization
            get_classifier()
        return jsonify({"status": "ok", "mode": detection_mode})
    return jsonify({"status": "error", "message": "No mode specified"}), 400


@app.route("/settings/detection_mode", methods=["GET"])
def get_detection_mode():
    """Get current detection mode."""
    return jsonify({"mode": detection_mode})


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  🔥 FireSentinel v2.0 — Fire Detection Web App")
    print("  HSV + ML (PyTorch CNN) | OpenCV + NumPy")
    print("=" * 60)
    print()
    print("  Detection modes:")
    print("    HSV — Color-space fire segmentation (classic)")
    print("    ML  — MobileNetV3-Small CNN (95.4% acc, AUC: 0.992)")
    print()
    print("  Starting server...")
    print("  Open http://127.0.0.1:5000 in your browser")
    print()
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
