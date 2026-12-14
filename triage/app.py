"""Standalone triage service.

Owns SQLite and the triage routes. Talks to the inference server only
through its OpenAI-compatible API at INFERENCE_BASE_URL.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from triage.db import DB_PATH, init_db
from triage.jobs_api import job_api


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Creates tables and resets interrupted 'running' items to 'pending'.
    init_db(DB_PATH)
    yield


app = FastAPI(title="Inference Git Triage", lifespan=lifespan)
app.include_router(job_api)
