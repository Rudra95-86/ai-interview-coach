from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import mediapipe as mp

from app.services import vision_engine


def test_mediapipe_resolves_to_installed_site_packages():
    resolved = Path(mp.__file__).resolve()
    assert "site-packages" in str(resolved).lower(), f"Unexpected mediapipe path: {resolved}"
    assert hasattr(mp, "solutions")
    assert hasattr(mp.solutions.face_mesh, "FaceMesh")


def test_mediapipe_resolves_to_site_packages_from_repo_root_and_backend():
    backend_dir = Path(__file__).resolve().parents[2]
    repo_root = backend_dir.parent
    for cwd in (repo_root, backend_dir):
        proc = subprocess.run(
            [sys.executable, "-c", "import mediapipe as mp; print(mp.__file__)"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "site-packages" in proc.stdout.lower(), f"Unexpected mediapipe path from {cwd}: {proc.stdout}"


def test_vision_engine_uses_real_mediapipe_when_installed():
    assert vision_engine.mp is not None
    assert Path(vision_engine.mp.__file__).resolve() == Path(mp.__file__).resolve()


def test_vision_engine_degrades_gracefully_when_mediapipe_unavailable(monkeypatch):
    monkeypatch.setattr(vision_engine, "mp", None)

    class _DummyContainer:
        streams = SimpleNamespace(video=[SimpleNamespace(average_rate=30)])

        def close(self):
            pass

    if vision_engine.av is not None:
        monkeypatch.setattr(vision_engine.av, "open", lambda _path: _DummyContainer())

    result = vision_engine.analyze_video_vision("dummy_video_file.webm")
    assert isinstance(result, dict)
    assert result.get("status") == "unavailable"
    assert "mediapipe" in result.get("message", "").lower() or "av" in result.get("message", "").lower()

