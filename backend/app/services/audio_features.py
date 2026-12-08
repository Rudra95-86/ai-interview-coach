from pathlib import Path
from typing import Any

import numpy as np

AUDIO_SAMPLE_RATE = 16_000
FRAME_LENGTH_MS = 25
FRAME_HOP_MS = 10
MIN_PAUSE_SECONDS = 0.5
MIN_PITCH_HZ = 70.0
MAX_PITCH_HZ = 400.0


def calculate_speech_features(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Calculate pause fraction, F0 standard deviation, and RMS-energy variance."""
    if sample_rate <= 0:
        raise ValueError("Audio sample rate must be positive.")

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Audio contains no finite samples.")

    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak

    frame_length = max(1, round(sample_rate * FRAME_LENGTH_MS / 1000))
    hop_length = max(1, round(sample_rate * FRAME_HOP_MS / 1000))
    if audio.size < frame_length:
        raise ValueError("Audio is too short to calculate speech features.")

    frame_count = 1 + (audio.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_length)[
        ::hop_length
    ][:frame_count]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    silence_threshold = max(float(rms.max()) * 0.02, 1e-4)
    silent_frames = rms <= silence_threshold

    pause_frame_count = 0
    run_start = None
    for frame_index, is_silent in enumerate(silent_frames):
        if is_silent and run_start is None:
            run_start = frame_index
        elif not is_silent and run_start is not None:
            run_length = frame_index - run_start
            if run_length * hop_length / sample_rate >= MIN_PAUSE_SECONDS:
                pause_frame_count += run_length
            run_start = None
    if run_start is not None:
        run_length = len(silent_frames) - run_start
        if run_length * hop_length / sample_rate >= MIN_PAUSE_SECONDS:
            pause_frame_count += run_length

    voiced_pitch_hz = []
    minimum_lag = max(1, int(sample_rate / MAX_PITCH_HZ))
    maximum_lag = min(frame_length - 1, int(sample_rate / MIN_PITCH_HZ))
    for frame, frame_rms in zip(frames, rms):
        if frame_rms <= silence_threshold or maximum_lag <= minimum_lag:
            continue
        centered = frame - np.mean(frame)
        correlation = np.correlate(centered, centered, mode="full")[frame_length - 1 :]
        if correlation[0] <= 0:
            continue
        normalized = correlation / correlation[0]
        lag = minimum_lag + int(
            np.argmax(normalized[minimum_lag : maximum_lag + 1])
        )
        if normalized[lag] >= 0.3:
            voiced_pitch_hz.append(sample_rate / lag)

    return {
        "speech_pause_ratio": pause_frame_count / len(silent_frames),
        "speech_pitch_variance": (
            float(np.std(voiced_pitch_hz, ddof=0))
            if len(voiced_pitch_hz) >= 2
            else None
        ),
        "speech_energy_variance": float(np.var(rms, ddof=0)),
        "sample_rate_hz": sample_rate,
        "sample_count": int(audio.size),
        "voiced_frame_count": len(voiced_pitch_hz),
    }


def analyze_audio_speech(audio_path: str) -> dict[str, Any]:
    """Decode a browser recording and report measured speech features when possible."""
    result: dict[str, Any] = {
        "status": "unavailable",
        "speech_pause_ratio": None,
        "speech_pitch_variance": None,
        "speech_energy_variance": None,
        "message": None,
    }
    try:
        import av
    except ImportError:
        # Fallback using wave for simple WAV files
        try:
            import wave
            with wave.open(str(Path(audio_path)), "rb") as wav_file:
                if wav_file.getnchannels() != 1:
                    result["message"] = "Only mono audio is supported."
                    return result
                raw_bytes = wav_file.readframes(wav_file.getnframes())
                sampwidth = wav_file.getsampwidth()
                dtype = np.int16 if sampwidth == 2 else np.int8
                audio = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32)
                if dtype == np.int16:
                    audio = audio / 32768.0
                samples = audio
        except Exception as e:
            result["message"] = f"Failed to decode audio: {e}"
            return result
        # Compute features after fallback decoding
        features = calculate_speech_features(samples, AUDIO_SAMPLE_RATE)
        result.update(features)
        result["status"] = "analyzed"
        if features["speech_pitch_variance"] is None:
            result["message"] = (
                "Audio was decoded, but it did not contain enough voiced frames "
                "to measure pitch variation."
            )
        else:
            result["message"] = (
                "Pause, pitch, and energy features were measured from decoded audio."
            )
        return result

    container = None
    try:
        container = av.open(str(Path(audio_path)))
        if not container.streams.audio:
            result["message"] = "The recording contains no decodable audio track."
            return result

        resampler = av.AudioResampler(
            format="fltp",
            layout="mono",
            rate=AUDIO_SAMPLE_RATE,
        )
        decoded_frames = []
        for frame in container.decode(container.streams.audio[0]):
            decoded_frames.extend(resampler.resample(frame))
        decoded_frames.extend(resampler.resample(None))
        if not decoded_frames:
            result["message"] = "The recording contains no decodable audio samples."
            return result

        samples = np.concatenate(
            [frame.to_ndarray().reshape(-1) for frame in decoded_frames]
        )
        features = calculate_speech_features(samples, AUDIO_SAMPLE_RATE)
        result.update(features)
        result["status"] = "analyzed"
        if features["speech_pitch_variance"] is None:
            result["message"] = (
                "Audio was decoded, but it did not contain enough voiced frames "
                "to measure pitch variation."
            )
        else:
            result["message"] = (
                "Pause, pitch, and energy features were measured from decoded audio."
            )
        return result
    except (OSError, ValueError, av.error.FFmpegError):
        result["message"] = "The recording audio could not be decoded for speech analysis."
        return result
    finally:
        if container is not None:
            container.close()
