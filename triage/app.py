"""Standalone triage service.

Owns SQLite and the triage routes. Talks to the inference server only
through its OpenAI-compatible API at INFERENCE_BASE_URL.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from triage.db import DB_PATH, init_db
from triage.jobs_api import job_api, resume_jobs


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Creates tables and resets interrupted 'running' items to 'pending'.
    init_db(DB_PATH)
    # Pick interrupted jobs back up. RESUME_JOBS=0 turns this off.
    if os.environ.get("RESUME_JOBS", "1") == "1":
        await resume_jobs()
    yield


app = FastAPI(title="Inference Git Triage", lifespan=lifespan)
app.include_router(job_api)
