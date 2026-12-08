import math
import os
from typing import Any, Dict, List, Optional, Tuple

# Suppress harmless internal MediaPipe/TFLite feedback manager C++ warnings (0=INFO, 1=WARNING, 2=ERROR, 3=FATAL)
os.environ.setdefault("GLOG_minloglevel", "2")

# Optional import for video processing. If PyAV is not installed, visual analysis will be disabled.
try:
    import av
except ImportError:  # pragma: no cover
    av = None
# Optional imports for video processing. If dependencies are missing, visual analysis will be disabled.
try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None
try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import numpy as np

try:
    from app.services.expression_engine import expression_engine
except ImportError:
    try:
        from backend.app.services.expression_engine import expression_engine
    except ImportError:
        expression_engine = None


def _estimate_head_angles(landmarks, frame_width: int, frame_height: int) -> Optional[Tuple[float, float, float]]:
    """
    Estimates 3D head pose angles (pitch, yaw, roll) using perspective-n-point (solvePnP)
    and RQ decomposition of the rotation matrix.
    Coordinate conventions:
    - Pitch: Rotation around X-axis (looking up/down), degrees. Up is negative, down is positive.
    - Yaw: Rotation around Y-axis (turning left/right), degrees. Left is negative, right is positive.
    - Roll: Rotation around Z-axis (tilting head towards shoulder), degrees.
    """
    # Anthropometric 3D face model points in OpenCV camera coordinates (X right, Y down, Z forward):
    # 1: Nose tip, 152: Chin, 33: Left eye outer corner, 263: Right eye outer corner, 61: Left mouth, 291: Right mouth
    model_points = np.array(
        [
            [0.0, 0.0, 0.0],          # Nose tip (index 1)
            [0.0, 63.6, 12.5],        # Chin (index 152)
            [-43.3, -32.7, 26.0],     # Left eye outer corner (index 33)
            [43.3, -32.7, 26.0],      # Right eye outer corner (index 263)
            [-28.9, 28.9, 24.1],      # Left mouth corner (index 61)
            [28.9, 28.9, 24.1],       # Right mouth corner (index 291)
        ],
        dtype=np.float64,
    )
    landmark_indices = (1, 152, 33, 263, 61, 291)
    image_points = np.array(
        [
            (landmarks[index].x * frame_width, landmarks[index].y * frame_height)
            for index in landmark_indices
        ],
        dtype=np.float64,
    )
    focal_length = float(frame_width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, frame_width / 2],
            [0.0, focal_length, frame_height / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])
    return pitch, yaw, roll



def _extract_face_crop(frame_bgr: np.ndarray, landmarks, frame_width: int, frame_height: int) -> Optional[np.ndarray]:
    """
    Extracts a bounding-box crop around the face landmarks with 15% margin.
    """
    try:
        xs = [lm.x * frame_width for lm in landmarks]
        ys = [lm.y * frame_height for lm in landmarks]
        x_min, x_max = max(0, int(min(xs))), min(frame_width, int(max(xs)))
        y_min, y_max = max(0, int(min(ys))), min(frame_height, int(max(ys)))
        w, h = x_max - x_min, y_max - y_min
        if w <= 10 or h <= 10:
            return None

        # Add 15% margin
        margin_x = int(w * 0.15)
        margin_y = int(h * 0.15)
        x1 = max(0, x_min - margin_x)
        x2 = min(frame_width, x_max + margin_x)
        y1 = max(0, y_min - margin_y)
        y2 = min(frame_height, y_max + margin_y)

        crop = frame_bgr[y1:y2, x1:x2]
        return crop if crop.size > 0 else None
    except Exception:
        return None


def analyze_video_vision(video_path: str, answer_id: Optional[Any] = None) -> Dict[str, Any]:
    """
    Measures physical framing visibility, approximate camera gaze, head pose orientation
    (pitch, yaw, roll), and facial expression class distributions.

    Sampling Strategy:
    - Samples frames at a consistent cadence of approximately 2 frames per second (fps / 2).

    Ethical & Measurement Limitation:
    Observable surface cues (framing, head orientation, gaze, facial expressions) are
    sensitive to lighting, camera angle, and individual presentation styles.
    They do NOT measure candidate confidence, competence, honesty, or psychological state.
    """
    if av is None:
        return {
            "status": "unavailable",
            "message": "Video analysis requires the optional 'av' library, which is not installed.",
        }

    container = None
    face_mesh = None
    sampled_frames = 0
    face_visible_count = 0
    centered_head_count = 0
    gaze_proxy_count = 0
    gaze_measurement_count = 0
    multiple_faces_detected = False
    luminance_samples = []
    head_angles = []
    face_crops = []

    try:
        container = av.open(video_path)
        if not container.streams.video:
            return {
                "status": "unavailable",
                "message": "The uploaded recording contains no video stream to analyze.",
            }
        video_stream = container.streams.video[0]
        fps = float(video_stream.average_rate or 30.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        frame_interval = max(round(fps / 2), 1)

        if mp is None or cv2 is None:
            return {
                "status": "unavailable",
                "message": "Video analysis requires 'mediapipe' and 'opencv-python' libraries, which are not installed.",
            }

        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

        for frame_index, decoded_frame in enumerate(
            container.decode(video_stream), start=1
        ):
            if frame_index % frame_interval:
                continue

            sampled_frames += 1
            frame = decoded_frame.to_ndarray(format="bgr24")
            frame_height, frame_width = frame.shape[:2]

            # Track lighting
            luminance_samples.append(float(np.mean(frame)))

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if not results.multi_face_landmarks:
                continue

            face_visible_count += 1
            if len(results.multi_face_landmarks) > 1:
                multiple_faces_detected = True

            # Use primary face landmarks
            landmarks = results.multi_face_landmarks[0].landmark

            # Head orientation: symmetry check and 3D pose solvePnP
            nose_x = landmarks[1].x
            cheek_center_x = (landmarks[234].x + landmarks[454].x) / 2
            if abs(nose_x - cheek_center_x) < 0.05:
                centered_head_count += 1

            try:
                angles = _estimate_head_angles(landmarks, frame_width, frame_height)
            except cv2.error:
                angles = None
            if angles is not None:
                head_angles.append(angles)

            # Iris landmarks estimate camera-directed gaze
            left_eye_min = min(landmarks[33].x, landmarks[133].x)
            left_eye_max = max(landmarks[33].x, landmarks[133].x)
            right_eye_min = min(landmarks[362].x, landmarks[263].x)
            right_eye_max = max(landmarks[362].x, landmarks[263].x)
            left_width = left_eye_max - left_eye_min
            right_width = right_eye_max - right_eye_min
            if left_width > 0 and right_width > 0:
                gaze_measurement_count += 1
                left_iris_position = (landmarks[468].x - left_eye_min) / left_width
                right_iris_position = (landmarks[473].x - right_eye_min) / right_width
                if 0.3 <= left_iris_position <= 0.7 and 0.3 <= right_iris_position <= 0.7:
                    gaze_proxy_count += 1

            # Extract face crop for expression recognition
            crop = _extract_face_crop(frame, landmarks, frame_width, frame_height)
            if crop is not None:
                face_crops.append(crop)

    except (
        av.error.FFmpegError,
        OSError,
        cv2.error,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"Visual analysis failed ({type(error).__name__}).")
        return {
            "status": "unavailable",
            "message": (
                "Visual analysis could not process this recording "
                f"({type(error).__name__})."
            ),
        }
    finally:
        if container is not None:
            container.close()
        if face_mesh is not None:
            face_mesh.close()

    if sampled_frames == 0:
        return {
            "status": "unavailable",
            "message": "The uploaded video contained no processable frames.",
        }

    # Evaluate lighting conditions
    mean_lum = float(np.mean(luminance_samples)) if luminance_samples else 128.0
    if mean_lum < 25.0:
        lighting_condition = "underexposed"
    elif mean_lum > 235.0:
        lighting_condition = "overexposed"
    else:
        lighting_condition = "acceptable"

    # Analyze expressions across collected face crops
    expression_data = None
    if expression_engine is not None and expression_engine.available:
        expression_data = expression_engine.analyze_face_crops(face_crops, answer_id=answer_id)
    else:
        expression_data = {
            "answer_id": answer_id or "answer_1",
            "dominant_expression": None,
            "eligible_frame_count": 0,
            "analysis_status": "unavailable",
            "status": "unavailable",
            "message": (
                expression_engine.load_message
                if expression_engine is not None
                else "Facial expression engine is not installed."
            ),
        }

    # Head pose summary
    head_pose_summary = None
    if len(head_angles) >= 1:
        arr_angles = np.asarray(head_angles, dtype=np.float64)
        means = np.mean(arr_angles, axis=0)
        head_pose_summary = {
            "mean_pitch_deg": round(float(means[0]), 2),
            "mean_yaw_deg": round(float(means[1]), 2),
            "mean_roll_deg": round(float(means[2]), 2) if len(means) > 2 else 0.0,
        }

    # Determine status & quality classification
    coverage_pct = round(face_visible_count / max(sampled_frames, 1) * 100, 1)
    quality_warnings = []
    if lighting_condition != "acceptable":
        quality_warnings.append(f"Lighting quality is {lighting_condition} (mean luminance {mean_lum:.1f}).")
    if multiple_faces_detected:
        quality_warnings.append("Multiple faces detected in camera frame.")
    if coverage_pct < 70.0:
        quality_warnings.append(f"Face framing visibility ({coverage_pct}%) is below reliable threshold (70%).")

    if face_visible_count == 0:
        status = "low_visibility"
        quality_status = "unavailable"
    elif sampled_frames < 3:
        status = "insufficient_frames"
        quality_status = "experimental"
    elif quality_warnings:
        status = "analyzed"
        quality_status = "degraded"
    else:
        status = "analyzed"
        quality_status = "validated"

    return {
        "status": status,
        "quality_status": quality_status,
        "quality_warnings": quality_warnings,
        "attempted_frames": sampled_frames,
        "sampled_frames": sampled_frames,
        "valid_frames": face_visible_count,
        "rejected_frames": sampled_frames - face_visible_count,
        "measurement_coverage_pct": coverage_pct,
        "face_visibility_pct": coverage_pct,
        "forward_orientation_pct": round(
            centered_head_count / max(face_visible_count, 1) * 100, 1
        ),
        "camera_gaze_proxy_pct": round(
            gaze_proxy_count / gaze_measurement_count * 100, 1
        ) if gaze_measurement_count else None,
        "cv_head_pose_variance": round(
            float(np.var(np.asarray(head_angles, dtype=np.float64), axis=0).mean()),
            4,
        ) if len(head_angles) >= 2 else None,
        "head_pose_samples": len(head_angles),
        "head_pose_summary": head_pose_summary,
        "gaze_measurement_frames": gaze_measurement_count,
        "lighting_condition": lighting_condition,
        "multiple_faces_detected": multiple_faces_detected,
        "expression_analysis": expression_data,
        "frame_sampling_fps": 2.0,
        "message": (
            "These approximate visibility, head-orientation, iris-position, and expression cues are "
            "sensitive to camera placement, lighting, and individual variation. They do not "
            "measure confidence, emotion, competence, or psychological state."
        ),
    }