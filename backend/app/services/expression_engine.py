"""
Facial Expression Recognition Engine.
Loads the trained FER-2013 ONNX model, processes face crops, and computes
calibrated expression class distributions across video frames.

Ethical & Measurement Limitation:
Observable facial surface configurations do NOT reflect candidate confidence,
honesty, competence, cognitive engagement, personality, or internal psychological state.
Models must not be used as an evaluative hiring filter.
"""

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
MIN_EVIDENCE_FRAMES_DEFAULT = 3


def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


class FacialExpressionEngine:
    """
    Inference and aggregation service for CNN-based facial expression classification.
    """
    def __init__(self):
        current_dir = os.path.dirname(__file__)
        backend_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
        root_dir = os.path.abspath(os.path.join(backend_dir, ".."))

        candidate_dirs = [
            os.path.join(root_dir, "models"),
            os.path.join(backend_dir, "models"),
        ]

        self.model_path = None
        self.manifest_path = None
        self.session = None
        self.cv_net = None
        self.manifest = None
        self._compatible = False
        self.load_message = "Trained expression recognition model artifacts are not installed."

        for directory in candidate_dirs:
            candidate_model = os.path.join(directory, "fer2013.onnx")
            candidate_manifest = os.path.join(directory, "fer2013_manifest.json")
            if os.path.isfile(candidate_model) and os.path.isfile(candidate_manifest):
                self.model_path = candidate_model
                self.manifest_path = candidate_manifest
                break

        if self.model_path and self.manifest_path:
            self._load_and_validate_artifacts()

    def _load_and_validate_artifacts(self):
        try:
            with open(self.manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)
        except Exception as exc:
            self.load_message = f"Failed to parse expression manifest: {exc}"
            return

        if (
            not isinstance(self.manifest, dict)
            or self.manifest.get("class_names") != CLASS_NAMES
            or self.manifest.get("model_name") not in ("fer2013_simple_cnn", "fer2013_emotion_cnn")
        ):
            self.load_message = "Expression model manifest is invalid or incompatible."
            return

        # Check sha256 checksum
        expected_sha = self.manifest.get("sha256")
        if expected_sha:
            sha = hashlib.sha256()
            with open(self.model_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha.update(chunk)
            if sha.hexdigest() != expected_sha:
                self.load_message = "Expression model artifact failed sha256 checksum verification."
                return

        # Load session using onnxruntime or cv2.dnn
        if ort is not None:
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(self.model_path, sess_options=opts)
                self._compatible = True
                self.load_message = "Expression ONNX model loaded via ONNXRuntime."
                return
            except Exception:
                self.session = None

        if cv2 is not None and hasattr(cv2.dnn, "readNetFromONNX"):
            try:
                self.cv_net = cv2.dnn.readNetFromONNX(self.model_path)
                self._compatible = True
                self.load_message = "Expression ONNX model loaded via OpenCV DNN."
                return
            except Exception:
                self.cv_net = None

        self.load_message = "Could not initialize an ONNX runtime engine (onnxruntime or cv2.dnn required)."

    @property
    def available(self) -> bool:
        return self._compatible and (self.session is not None or self.cv_net is not None)

    @property
    def model_version(self) -> str:
        if self.manifest and isinstance(self.manifest, dict):
            return str(self.manifest.get("model_version", "1.1.0"))
        return "1.1.0"

    def is_eligible_face_crop(self, face_bgr: np.ndarray, min_size: int = 20) -> Tuple[bool, str]:
        """
        Validates whether a face crop satisfies reliability and quality criteria:
        1. Non-empty, valid numpy array.
        2. Minimum spatial resolution (width & height >= min_size).
        3. Luminance within acceptable range (not severely underexposed or overexposed).
        4. Sufficient image variance / contrast (not a blank/solid patch).
        """
        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0:
            return False, "invalid_or_empty"

        h, w = face_bgr.shape[:2]
        if w < min_size or h < min_size:
            return False, "too_small"

        mean_lum = float(np.mean(face_bgr))
        if mean_lum < 20.0:
            return False, "underexposed"
        if mean_lum > 240.0:
            return False, "overexposed"

        std_lum = float(np.std(face_bgr))
        if std_lum < 5.0:
            return False, "low_contrast"

        return True, "eligible"

    def preprocess_face_crop(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Converts BGR face crop to [1, 1, 48, 48] float32 tensor normalized to [0, 1].
        Standard production pipeline using direct resize (squashing).
        """
        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0:
            return None
        if cv2 is None:
            return None

        try:
            if len(face_bgr.shape) == 3:
                gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_bgr
            resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
            normalized = resized.astype(np.float32) / 255.0
            return normalized.reshape(1, 1, 48, 48)
        except Exception:
            return None

    def preprocess_face_crop_letterbox(
        self,
        face_bgr: np.ndarray,
        return_metadata: bool = False,
    ) -> Union[Optional[np.ndarray], Tuple[Optional[np.ndarray], Dict[str, Any]]]:
        """
        Experimental aspect-ratio-preserving letterbox preprocessor.
        Pads the crop symmetrically to 1:1 square with black border (value=0)
        before resizing to 48x48 via cv2.INTER_AREA, avoiding lateral facial squashing.
        Normalized to [0, 1] float32 tensor of shape [1, 1, 48, 48].

        Ethical / Regulatory Guardrail:
        Marked as experimental. Does NOT alter candidate evaluative scoring.
        """
        if face_bgr is None or not isinstance(face_bgr, np.ndarray) or face_bgr.size == 0 or cv2 is None:
            if return_metadata:
                return None, {
                    "pipeline": "experimental_letterbox",
                    "status": "invalid_input",
                    "evaluative_use": False,
                    "validation_status": "experimental",
                }
            return None

        try:
            if len(face_bgr.shape) == 3:
                gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_bgr

            h, w = gray.shape[:2]
            if h <= 0 or w <= 0:
                if return_metadata:
                    return None, {
                        "pipeline": "experimental_letterbox",
                        "status": "invalid_dimensions",
                        "evaluative_use": False,
                        "validation_status": "experimental",
                    }
                return None

            pad_top, pad_bottom, pad_left, pad_right = 0, 0, 0, 0
            if h > w:
                diff = h - w
                pad_left = diff // 2
                pad_right = diff - pad_left
            elif w > h:
                diff = w - h
                pad_top = diff // 2
                pad_bottom = diff - pad_top

            if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
                padded = cv2.copyMakeBorder(
                    gray, pad_top, pad_bottom, pad_left, pad_right,
                    cv2.BORDER_CONSTANT, value=0
                )
            else:
                padded = gray

            resized = cv2.resize(padded, (48, 48), interpolation=cv2.INTER_AREA)
            normalized = resized.astype(np.float32) / 255.0
            tensor = normalized.reshape(1, 1, 48, 48)

            metadata = {
                "pipeline": "experimental_letterbox",
                "original_shape": [int(h), int(w)],
                "padded_shape": [int(padded.shape[0]), int(padded.shape[1])],
                "aspect_ratio": round(float(w / h), 4),
                "padding": {
                    "top": int(pad_top),
                    "bottom": int(pad_bottom),
                    "left": int(pad_left),
                    "right": int(pad_right),
                },
                "target_size": [48, 48],
                "interpolation": "INTER_AREA",
                "normalization": "div_255",
                "evaluative_use": False,
                "validation_status": "experimental",
            }

            if return_metadata:
                return tensor, metadata
            return tensor
        except Exception as exc:
            if return_metadata:
                return None, {
                    "pipeline": "experimental_letterbox",
                    "status": f"error: {exc}",
                    "evaluative_use": False,
                    "validation_status": "experimental",
                }
            return None

    def predict_face_crop(
        self,
        face_bgr: np.ndarray,
        preprocessing: str = "standard",
    ) -> Optional[Dict[str, float]]:
        """
        Returns a dictionary of class probabilities for a single face crop.
        Default preprocessing is 'standard' (production-compatible squashed resize).
        Set preprocessing='letterbox' to evaluate the experimental letterbox pipeline.
        """
        if not self.available:
            return None

        if preprocessing == "letterbox":
            tensor = self.preprocess_face_crop_letterbox(face_bgr)
        else:
            tensor = self.preprocess_face_crop(face_bgr)

        if tensor is None:
            return None

        try:
            if self.session is not None:
                input_name = self.session.get_inputs()[0].name
                logits = self.session.run(None, {input_name: tensor})[0]
            elif self.cv_net is not None:
                self.cv_net.setInput(tensor)
                logits = self.cv_net.forward()
            else:
                return None

            probs = _softmax(logits[0])
            return {
                CLASS_NAMES[i]: round(float(probs[i]), 4)
                for i in range(len(CLASS_NAMES))
            }
        except Exception:
            return None

    def predict_face_crop_detailed(
        self,
        face_bgr: np.ndarray,
        preprocessing: str = "letterbox",
    ) -> Optional[Dict[str, Any]]:
        """
        Runs single-crop inference and returns probabilities along with
        preprocessing metadata and governance flags.
        """
        if not self.available:
            return None

        if preprocessing == "letterbox":
            tensor, meta = self.preprocess_face_crop_letterbox(face_bgr, return_metadata=True)
        else:
            tensor = self.preprocess_face_crop(face_bgr)
            h, w = (face_bgr.shape[:2]) if (face_bgr is not None and hasattr(face_bgr, "shape") and len(face_bgr.shape) >= 2) else (0, 0)
            meta = {
                "pipeline": "standard_squashed",
                "original_shape": [int(h), int(w)],
                "padded_shape": [int(h), int(w)],
                "aspect_ratio": round(float(w / h), 4) if h > 0 else 1.0,
                "padding": {"top": 0, "bottom": 0, "left": 0, "right": 0},
                "target_size": [48, 48],
                "interpolation": "INTER_AREA",
                "normalization": "div_255",
                "evaluative_use": False,
                "validation_status": "production" if preprocessing == "standard" else "experimental",
            }

        if tensor is None:
            return None

        try:
            if self.session is not None:
                input_name = self.session.get_inputs()[0].name
                logits = self.session.run(None, {input_name: tensor})[0]
            elif self.cv_net is not None:
                self.cv_net.setInput(tensor)
                logits = self.cv_net.forward()
            else:
                return None

            probs = _softmax(logits[0])
            prob_dict = {
                CLASS_NAMES[i]: round(float(probs[i]), 4)
                for i in range(len(CLASS_NAMES))
            }
            predicted_class = max(prob_dict, key=prob_dict.get)

            return {
                "probabilities": prob_dict,
                "predicted_class": predicted_class,
                "preprocessing": preprocessing,
                "metadata": meta,
                "evaluative_use": False,
                "validation_status": "experimental" if preprocessing == "letterbox" else "production",
            }
        except Exception:
            return None

    def analyze_face_crops(
        self,
        face_crops: List[np.ndarray],
        answer_id: Optional[Union[str, int]] = None,
        min_evidence_frames: int = MIN_EVIDENCE_FRAMES_DEFAULT,
        preprocessing: str = "standard",
    ) -> Dict[str, Any]:
        """
        Aggregates frame-level class probabilities into a single dominant expression
        for an answer video clip.

        Rules:
        - Excludes invalid, too small, or poor-quality face crops.
        - Excludes identical/frozen consecutive duplicate frames.
        - Applies the mean of eligible frame-level probability vectors as aggregation method.
        - Requires at least min_evidence_frames (default: 3) to form a dominant prediction;
          otherwise returns an insufficient-evidence status.
        - Retains mean_probabilities internally while designating exactly one dominant expression.
        - Preprocessing options: 'standard' (production default) or 'letterbox' (isolated experiment).
        """
        disclaimer = (
            "Observable facial surface configurations reflect physical presentation only. "
            "They do NOT measure candidate confidence, honesty, competence, personality, "
            "or internal emotional/psychological state. Models must not be used as an evaluative hiring filter."
        )

        formatted_answer_id = answer_id if answer_id is not None else "answer_1"
        val_status = "experimental" if preprocessing == "letterbox" else "production"

        if not self.available:
            return {
                "answer_id": formatted_answer_id,
                "dominant_expression": None,
                "eligible_frame_count": 0,
                "analysis_status": "unavailable",
                "status": "unavailable",
                "analyzed_frames": 0,
                "preprocessing": preprocessing,
                "model_version": self.model_version,
                "validation_status": val_status,
                "evaluative_use": False,
                "message": self.load_message,
                "disclaimer": disclaimer,
            }

        if not face_crops:
            return {
                "answer_id": formatted_answer_id,
                "dominant_expression": None,
                "eligible_frame_count": 0,
                "analysis_status": "insufficient_evidence",
                "status": "no_face_detected",
                "analyzed_frames": 0,
                "distribution": None,
                "mean_probabilities": None,
                "preprocessing": preprocessing,
                "model_version": self.model_version,
                "validation_status": val_status,
                "evaluative_use": False,
                "message": "No face regions were available for facial expression analysis.",
                "disclaimer": disclaimer,
            }

        # Quality filtering & consecutive duplicate detection
        eligible_crops = []
        prev_crop_thumb = None
        for crop in face_crops:
            is_valid, _ = self.is_eligible_face_crop(crop)
            if not is_valid:
                continue

            # Check for frozen duplicate frames via small thumbnail MSE
            if cv2 is not None:
                try:
                    thumb = cv2.resize(crop, (16, 16)).astype(np.float32)
                    if prev_crop_thumb is not None:
                        diff = np.mean(np.abs(thumb - prev_crop_thumb))
                        if diff < 1.0:
                            # Skip duplicate/frozen frame
                            continue
                    prev_crop_thumb = thumb
                except Exception:
                    pass

            eligible_crops.append(crop)

        eligible_count = len(eligible_crops)

        # Minimum evidence threshold check
        if eligible_count < min_evidence_frames:
            return {
                "answer_id": formatted_answer_id,
                "dominant_expression": None,
                "eligible_frame_count": eligible_count,
                "analysis_status": "insufficient_evidence",
                "status": "insufficient_evidence",
                "analyzed_frames": eligible_count,
                "distribution": None,
                "mean_probabilities": None,
                "preprocessing": preprocessing,
                "model_version": self.model_version,
                "validation_status": val_status,
                "evaluative_use": False,
                "message": (
                    f"Insufficient visual evidence ({eligible_count} eligible frames detected; "
                    f"minimum {min_evidence_frames} required for reliable analysis)."
                ),
                "disclaimer": disclaimer,
            }

        # Predict probability vector for every eligible frame
        valid_predictions = []
        for crop in eligible_crops:
            pred = self.predict_face_crop(crop, preprocessing=preprocessing)
            if pred is not None:
                valid_predictions.append(pred)

        if len(valid_predictions) < min_evidence_frames:
            return {
                "answer_id": formatted_answer_id,
                "dominant_expression": None,
                "eligible_frame_count": len(valid_predictions),
                "analysis_status": "insufficient_evidence",
                "status": "insufficient_evidence",
                "analyzed_frames": len(valid_predictions),
                "distribution": None,
                "mean_probabilities": None,
                "preprocessing": preprocessing,
                "model_version": self.model_version,
                "validation_status": val_status,
                "evaluative_use": False,
                "message": (
                    f"Insufficient visual evidence ({len(valid_predictions)} inferrable frames; "
                    f"minimum {min_evidence_frames} required)."
                ),
                "disclaimer": disclaimer,
            }

        # Calculate mean probability vector across eligible frames
        avg_probs = {}
        for name in CLASS_NAMES:
            avg_probs[name] = round(
                float(np.mean([p[name] for p in valid_predictions])), 4
            )

        dominant = max(avg_probs, key=avg_probs.get)

        return {
            "answer_id": formatted_answer_id,
            "dominant_expression": dominant,
            "eligible_frame_count": len(valid_predictions),
            "analysis_status": "available",
            "status": "analyzed",
            "analyzed_frames": len(valid_predictions),
            "mean_probabilities": avg_probs,
            "distribution": avg_probs,
            "preprocessing": preprocessing,
            "model_version": self.model_version,
            "validation_status": val_status,
            "evaluative_use": False,
            "message": f"Aggregated mean probability vector across {len(valid_predictions)} eligible frames ({preprocessing} preprocessing).",
            "disclaimer": disclaimer,
        }

    def analyze_face_crops_dual(
        self,
        face_crops: List[np.ndarray],
        answer_id: Optional[Union[str, int]] = None,
        min_evidence_frames: int = MIN_EVIDENCE_FRAMES_DEFAULT,
    ) -> Dict[str, Any]:
        """
        Runs identical face crops through both standard and letterbox preprocessing pipelines.
        Returns side-by-side outputs, divergence statistics, and strict experimental non-evaluative labeling.
        """
        standard_res = self.analyze_face_crops(
            face_crops=face_crops,
            answer_id=answer_id,
            min_evidence_frames=min_evidence_frames,
            preprocessing="standard",
        )
        letterbox_res = self.analyze_face_crops(
            face_crops=face_crops,
            answer_id=answer_id,
            min_evidence_frames=min_evidence_frames,
            preprocessing="letterbox",
        )

        std_dominant = standard_res.get("dominant_expression")
        ltb_dominant = letterbox_res.get("dominant_expression")
        agreement = (std_dominant == ltb_dominant) if (std_dominant and ltb_dominant) else None

        prob_deltas = {}
        mean_abs_delta = None
        neutral_shift = None
        std_probs = standard_res.get("mean_probabilities") or {}
        ltb_probs = letterbox_res.get("mean_probabilities") or {}

        if std_probs and ltb_probs:
            deltas = []
            for c in CLASS_NAMES:
                d = round(ltb_probs.get(c, 0.0) - std_probs.get(c, 0.0), 4)
                prob_deltas[c] = d
                deltas.append(abs(d))
            mean_abs_delta = round(float(np.mean(deltas)), 4)
            neutral_shift = prob_deltas.get("Neutral", 0.0)

        return {
            "answer_id": answer_id if answer_id is not None else "answer_1",
            "standard_analysis": standard_res,
            "letterbox_analysis": letterbox_res,
            "comparison": {
                "dominant_expression_standard": std_dominant,
                "dominant_expression_letterbox": ltb_dominant,
                "dominant_agrees": agreement,
                "probability_deltas_letterbox_minus_standard": prob_deltas,
                "mean_absolute_probability_delta": mean_abs_delta,
                "neutral_probability_shift": neutral_shift,
            },
            "evaluative_use": False,
            "validation_status": "experimental",
            "disclaimer": (
                "Dual pipeline comparison is for scientific calibration and audit purposes only. "
                "Letterbox preprocessing is experimental and must NOT be used for evaluative scoring, "
                "hiring recommendations, or assessment of candidate emotional state."
            ),
        }

    def compute_overall_expression(self, answer_expressions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregates answer-level probability vectors into exactly one overall interview dominant expression.

        Rules:
        1. Collects the aggregated seven-class probability vector for every eligible answer.
        2. Gives each eligible answer equal weight, regardless of video duration.
        3. Calculates the mean probability vector across eligible answers.
        4. Selects the highest-scoring expression class.
        5. If no answer has sufficient visual evidence, returns an insufficient-evidence status.
        """
        disclaimer = (
            "Observable facial surface configurations reflect physical presentation only. "
            "They do NOT measure candidate confidence, honesty, competence, personality, "
            "or internal emotional/psychological state. Models must not be used as an evaluative hiring filter."
        )

        eligible_answers = [
            ans for ans in answer_expressions
            if isinstance(ans, dict)
            and ans.get("analysis_status") == "available"
            and ans.get("dominant_expression") is not None
            and (isinstance(ans.get("mean_probabilities"), dict) or isinstance(ans.get("distribution"), dict))
        ]

        if not eligible_answers:
            return {
                "overall_dominant_expression": None,
                "analyzed_answer_count": 0,
                "analysis_status": "insufficient_evidence",
                "mean_probabilities": None,
                "model_version": self.model_version,
                "validation_status": "experimental",
                "message": "No answer clips had sufficient visual evidence for overall interview expression analysis.",
                "disclaimer": disclaimer,
            }

        # Calculate mean probability vector across eligible answers (equal weighting per answer)
        num_answers = len(eligible_answers)
        mean_vector = {}
        for c in CLASS_NAMES:
            class_probs = []
            for ans in eligible_answers:
                p_dict = ans.get("mean_probabilities") or ans.get("distribution") or {}
                class_probs.append(float(p_dict.get(c, 0.0)))
            mean_vector[c] = round(float(np.mean(class_probs)), 4)

        overall_dominant = max(mean_vector, key=mean_vector.get)

        return {
            "overall_dominant_expression": overall_dominant,
            "analyzed_answer_count": num_answers,
            "analysis_status": "available",
            "mean_probabilities": mean_vector,
            "model_version": self.model_version,
            "validation_status": "experimental",
            "message": f"Calculated as equal-weight mean probability vector across {num_answers} eligible answer clips.",
            "disclaimer": disclaimer,
        }


expression_engine = FacialExpressionEngine()
