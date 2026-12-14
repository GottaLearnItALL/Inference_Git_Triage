"""Start the triage service: uv run python -m triage

HOST and PORT come from the environment (defaults 127.0.0.1:8001).
"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "triage.app:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8001")),
    )
