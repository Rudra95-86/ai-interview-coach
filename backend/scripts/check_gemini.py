import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google.genai.errors import APIError

from app.services.gemini_client import generate_content_with_retries, get_gemini_model

try:
    model = get_gemini_model()
    response = generate_content_with_retries(
        model=model,
        contents="Reply with exactly: GEMINI_API_OK",
    )

    text = (response.text or "").strip()
    if text:
        print(f"Gemini request succeeded using {model}.")
        print("Response:", text[:300])
    else:
        print(f"Gemini responded using {model}, but returned no text.")

except APIError as error:
    print(f"Gemini request failed. HTTP status: {getattr(error, 'code', 'unknown')}")
except TimeoutError:
    print("Gemini request timed out. Try again later.")
except RuntimeError:
    print("Gemini client could not start. Check that GOOGLE_API_KEY or GEMINI_API_KEY is configured in the backend .env.")

