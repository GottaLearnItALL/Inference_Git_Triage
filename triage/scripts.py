import sqlite3
from triage.db import DB_PATH
from triage.settings import TRIAGE_URL
import requests

REPO = "langchain-ai/langchain"
OLD_DB = "data/git_triage_old.db"           # your renamed old database
OLD_JOB = "job_45e8391a6b0d"          # October hand-tuned run
TERSE_JOB = "job_4d5e3742aec5"   

QUERY = """ 

    WITH o AS (
            SELECT issue_number,
                CASE json_extract(result, '$.component')
                    WHEN 'langchain-core' THEN 'core'
                    ELSE json_extract(result,'$.component')
                END as comp
            FROM old.items WHERE job_id = :old AND status = 'done'

    ),

    n AS (
        SELECT issue_number, json_extract(result,'$.component') AS comp
        FROM items WHERE job_id= :terse AND status='done'
    )

    SELECT o.issue_number
    FROM o JOIN n ON o.issue_number = n.issue_number
    WHERE o.comp='langchain' AND n.comp='core'

"""

with sqlite3.connect(DB_PATH) as conn:
    conn.execute("ATTACH ? AS old",(OLD_DB,))
    numbers = [r[0] for r in conn.execute(QUERY, {"old":OLD_JOB, "terse":TERSE_JOB})]
    current = {r[0] for r in conn.execute(
        "SELECT number FROM issues WHERE repo=?",(REPO,))}
    

still_open = [n for n in numbers if n in current]
print(still_open[0])
print(f"broken set: {len(numbers)}, still open: {len(still_open)}")

if not still_open:
    raise SystemExit("nothing to submit")


r = requests.post(f"{TRIAGE_URL}/v1/jobs", json={
    "repo": REPO,
    "issue_numbers": still_open,
    "config": "added display_names for config_final.",
})
r.raise_for_status()
print(r.json())

