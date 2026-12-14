"""Runtime settings for the triage service, read from the environment."""
import os

# The inference server's OpenAI-compatible API. Every model call goes here.
INFERENCE_BASE_URL = os.environ.get("INFERENCE_BASE_URL", "http://127.0.0.1:8000/v1")

# This triage service's own HTTP API (used by helper scripts).
TRIAGE_URL = os.environ.get("TRIAGE_URL", "http://127.0.0.1:8001")
