# Enable the top-level 'app' package to resolve to the backend implementation.
import os
import sys

# Resolve the path to the backend app directory (sibling 'backend/app')
_backend_app_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend", "app"))

if not os.path.isdir(_backend_app_dir):
    raise ImportError(f"Cannot locate backend app directory at {_backend_app_dir}")

# Add repository root to sys.path for absolute imports like 'ml', 'data', etc.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Expose the backend app package as this top-level package.
__path__ = [os.path.dirname(__file__), _backend_app_dir]
if _backend_app_dir not in sys.path:
    sys.path.insert(0, _backend_app_dir)
