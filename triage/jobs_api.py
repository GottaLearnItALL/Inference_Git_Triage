from fastapi import APIRouter,HTTPException
from pydantic import BaseModel,create_model
from uuid import uuid4
from typing import Literal
import sqlite3
from triage.config import generate_config
from triage.db import DB_PATH
from datetime import datetime,timezone
import asyncio
from triage.git_triage import build_text
from openai import AsyncOpenAI
from triage.settings import INFERENCE_BASE_URL
import json
from typing import Literal
from urllib.parse import urlsplit
from triage.fetch import fetch_all
import re


_SHORT_FORM = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
MAX_ATTEMPTS = 3


client = AsyncOpenAI(base_url=INFERENCE_BASE_URL, api_key='x')

job_api = APIRouter()

class RepoRequeust(BaseModel):
    url: str

class JobRequest(BaseModel):
    issue_numbers: list[int] | None = None
    repo: str
    config: str | None = None

def build_system_prompt(config,repo):
    
    sys_prompt =  f"""  You are triaging Github issues for the {repo} repository.
                
                Return ONLY in JSON object with these exact field:
                
                "type":      one of {json.dumps(list(config['types']))}
                "component": one of {json.dumps(list(config["display_names"].values()) + ["other"])}
                "severity":  one of ["low", "medium", "high"]
                "summary":   one sentence describing the issue

                No markdown, no code fences, no explanation. JSON only.

                Choose the component from the package in the import paths and file paths,
    not from words that appear in error messages.

    Here are more details about each components:

    {"\n".join(f"- {config['display_names'][name]}: {desc}" for name,desc in config["components"].items())}"""

    return sys_prompt


def parse_repo_url(raw: str) -> str:
    raw = raw.strip()

    # Already canonical: "owner/name"
    if _SHORT_FORM.match(raw):
        return raw.removesuffix(".git").lower()

    if "://" not in raw:
        raw = "https://" + raw
    url = urlsplit(raw)
    if url.netloc.lower() not in ("github.com", "www.github.com"):
        raise ValueError(f"not a GitHub URL: {raw}")

    parts = url.path.strip("/").split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"not a repo URL: {raw}")

    owner, name = parts[0], parts[1].removesuffix(".git")
    return f"{owner}/{name}".lower()

@job_api.get("/v1/repos/{owner}/{name}")
async def get_repo(owner: str, name: str):
    repo = f"{owner}/{name}".lower()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT status, issue_count, fetched_at, error FROM repos WHERE repo=?",
            (repo,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"repo {repo} not found")
    status, issue_count, fetched_at, error = row
    return {
        "repo": repo,
        "status": status,
        "issue_count": issue_count,
        "fetched_at": fetched_at,
        "error": error,
    }
@job_api.post("/v1/repos")
async def fetch_repo(body:RepoRequeust):
    #parse the url
    try:
        repo = parse_repo_url(body.url)
    except Exception as e:
        raise HTTPException(status_code=422,detail=str(e))

    with sqlite3.connect(DB_PATH) as conn:
        # Upsert into ROWS anbd set status = fetching
        repo_upsert = """INSERT INTO repos (repo, status) VALUES (:r, 'fetching') 
        ON CONFLICT(repo) DO UPDATE SET status='fetching',error=NULL"""
        conn.execute(repo_upsert,{"r":repo})
        # Delete Old Fetched Issues Before Re Fetching
        conn.execute("DELETE FROM issues WHERE repo=?",(repo,))
        
    # Starts the Async Fetch, So it does not hold up the execution
    asyncio.create_task(run_fetch(repo))

    return {"repo":repo, "status":"fetching"}

async def run_fetch(repo):
    conn = sqlite3.connect(DB_PATH)
    try:
        await asyncio.to_thread(fetch_all, repo)
        issue_count = conn.execute("SELECT COUNT(*) FROM issues WHERE repo=?",(repo,)).fetchone()
        conn.execute("UPDATE repos SET status='ready',issue_count=?,fetched_at=? WHERE repo=?",(issue_count[0],datetime.now(timezone.utc).isoformat(),repo))
        conn.commit()
        await asyncio.to_thread(generate_config, repo)
    except Exception as e:
        conn.execute("UPDATE repos SET status='failed',error=? WHERE repo=?",(str(e),repo,))
        conn.commit()
    conn.close()


@job_api.get("/v1/jobs/{job_id}")
async def get_job(job_id:str):
    
    with sqlite3.connect(DB_PATH) as conn:
        fetch_job = "SELECT total FROM jobs WHERE id = ?"
        row = conn.execute(fetch_job,(job_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Job Does Not Exist")
        fetch_items = """SELECT status, COUNT(*) FROM items 
        WHERE job_id=? GROUP BY status"""
        total = row[0]
        count = conn.execute(fetch_items, (job_id,)).fetchall()
        conn.commit()
        count = dict(count)
    return {
        "job_id": job_id,
        "total": total,
        "counts": 
            {s: count.get(s,0) for s in ("pending", "running", "done","failed")}
    }


@job_api.get("/v1/jobs/{job_id}/results")
# Fetched the results of the issues using job_id
async def job_results(job_id:str):
    with sqlite3.connect(DB_PATH) as conn:
        fetch_job = "SELECT 1 FROM jobs WHERE id=?"
        row = conn.execute(fetch_job, (job_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Job Does Not Exist")
        fetch_result = "SELECT issue_number,result FROM items WHERE job_id=? and status='done'"
        rows = conn.execute(fetch_result, (job_id,)).fetchall()
    return [{"issue_number":n, **json.loads(result)} for n,result in rows]

async def run_job(job_id,repo,n_workers=10):
    await asyncio.gather(*[worker(job_id,repo) for _ in range(n_workers)])

_background = set()

async def resume_jobs():
    """Restart workers for every job that still has pending items.

    Called on startup, after init_db() has turned interrupted 'running'
    items back into 'pending'. Skipped if the inference server is not
    reachable, so items are not burned through their retry attempts.
    """
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT DISTINCT j.id, j.repo FROM jobs j "
            "JOIN items i ON i.job_id = j.id WHERE i.status = 'pending'"
        ).fetchall()
    if not rows:
        return []
    try:
        await client.models.list()
    except Exception as e:
        print(f"[resume] inference server unreachable at {INFERENCE_BASE_URL} ({e}); "
              f"{len(rows)} job(s) left pending", flush=True)
        return []
    for job_id, repo in rows:
        print(f"[resume] restarting {job_id} ({repo})", flush=True)
        task = asyncio.create_task(run_job(job_id, repo))
        _background.add(task)
        task.add_done_callback(_background.discard)
    return [job_id for job_id, _ in rows]

@job_api.post("/v1/jobs")
async def queue_jobs(data: JobRequest):
    job_id = "job_" + uuid4().hex[:12]
    repo = parse_repo_url(data.repo)
    with sqlite3.connect(DB_PATH) as conn:
        repo_check = conn.execute("SELECT repo,status FROM repos WHERE repo=?",(repo,)).fetchone()
        
        if not repo_check:
            raise HTTPException(status_code=404,detail="repo not found — POST /v1/repos first")
        if repo_check[1] != "ready":
            raise HTTPException(status_code=409,detail=f"repo is {repo_check[1]}, not ready")
        if not data.issue_numbers:
            numbers_query = "SELECT number FROM issues WHERE repo=?"
            numbers = [r[0] for r in conn.execute(numbers_query,(repo,)).fetchall()]
            if not numbers:
                raise HTTPException(422, "no issues table in database run uv run python -m triage.fetch")
        else:
            numbers = data.issue_numbers
            known = {r[0] for r in conn.execute("SELECT number FROM issues WHERE repo=?",(repo,))}
            missing = [n for n in numbers if n not in known]
            if missing:
                raise HTTPException(status_code=422, detail=f"unknown issues: {missing[:10]}")
        insert_query = "INSERT INTO jobs (id,repo,created_at, total, config) VALUES (?,?,?,?,?)"
        created_at = datetime.now(timezone.utc).isoformat()
        total = len(numbers)
        config = data.config
        conn.execute(insert_query, (job_id,repo,created_at, total, config))

        items_insert_query = "INSERT INTO items (job_id, issue_number) VALUES (?,?)"
        conn.executemany(items_insert_query, [(job_id,n) for n in numbers])        
        conn.commit()
    asyncio.create_task(run_job(job_id,repo))
    return {"job_id":job_id, "status":"queued","total":total}


async def worker(job_id,repo):

    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT label_config FROM repos WHERE repo=?",(repo,)).fetchone()
    if row is None or row[0] is None:
        raise RuntimeError(f"no label config for {repo}; generate it first")
    config = json.loads(row[0])
    types = tuple(config["types"].keys())
    components = tuple(config["components"].keys()) + ("other",)
    
    TriageModel = create_model("TriageModel", type=Literal[types],
    component=Literal[components], severity=Literal["low","medium","high"], summary=str)
    sys_prompt = build_system_prompt(config, repo)

    while True:
        # 1. CLAIM: find one pending issue_number for this job    
        fetch_issue_number = "SELECT issue_number FROM items WHERE status='pending' AND job_id=? LIMIT 1"
        row = conn.execute(fetch_issue_number, (job_id,)).fetchone()
        if row is None:
            break
        issue_number = row[0]

        conn.execute(
        "UPDATE items SET status='running', started_at=:t WHERE job_id=:j AND issue_number=:n",
        {"t": datetime.now(timezone.utc).isoformat(), "j": job_id, "n": issue_number},
)
        conn.commit()
    
        # 2. LOOK UP: title, body FROM issues WHERE number=?
        fetch_issue_query = "SELECT title, body FROM issues WHERE number=? AND repo=?"
        issue = conn.execute(fetch_issue_query, (issue_number,repo)).fetchone()
        if issue is None:
            conn.execute(
                "UPDATE items SET status='failed', error=:e, finished_at=:t "
                "WHERE job_id=:j AND issue_number=:n",
                {
                    "e": f"issue {issue_number} not found in issues table — run: uv run python -m triage.fetch",
                    "t": datetime.now(timezone.utc).isoformat(),
                    "j": job_id,
                    "n": issue_number,
                },
            )
            conn.commit()
            continue

        title, body = issue
        raw = None
        try:
            # 3. PROMPT: text = build_text(title, body)
            text = build_text(title, body)

            # 4. CALL: r = await client.chat.completions.create(...)
            r = await client.chat.completions.create(
                model="Qwen",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": text},
                ],
                max_tokens=200,
            )
            raw = r.choices[0].message.content
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

            parsed = json.loads(raw)



            back = {v:k for k,v in config["display_names"].items()}

            parsed["component"] = back.get(parsed["component"], parsed["component"])

    


            if parsed.get("component") not in components:
                parsed["component"] = "other"
            

            TriageModel.model_validate(parsed)
            # 5. WRITE BACK: UPDATE items SET status='done', result=?, finished_at=?
            conn.execute(
                "UPDATE items SET status='done', result=:r, finished_at=:t "
                "WHERE job_id=:j AND issue_number=:n",
                {
                    "r": json.dumps(parsed),
                    "t": datetime.now(timezone.utc).isoformat(),
                    "j": job_id,
                    "n": issue_number,
                },
            )
            conn.commit()
        except Exception as e:
            print(e)
            fetch_attempts = "SELECT attempts FROM items WHERE issue_number=? AND job_id=?"
            attempts = int(conn.execute(fetch_attempts, (issue_number,job_id)).fetchone()[0]) 
            attempts+=1
            if attempts < MAX_ATTEMPTS:
                conn.execute(
                    "UPDATE items SET status='pending',attempts=:a, error=:e "
                    "WHERE job_id=:j AND issue_number=:n",
                    {"a": attempts, "e": str(e), "j": job_id, "n": issue_number},
                )
            else:
                conn.execute("UPDATE items SET status='failed', result=:r, attempts=:a, error=:e "
                    "WHERE job_id=:j AND issue_number=:n",
                    {"r": raw, "a": attempts, "e": str(e), "j": job_id, "n": issue_number},)
            conn.commit()
    conn.close()

