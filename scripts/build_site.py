"""Build the static report site: docs/index.html.

    uv run python scripts/build_site.py <job_id>

Reads the triage SQLite DB (read-only), eval_results.json (written by
`python -m triage.eval <job_id>`) and engine_benchmarks.json, renders
templates/site.html.j2 and writes docs/index.html. No network calls at
build time or in the page.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from triage.db import DB_PATH  # noqa: E402  (no side effects on import)

TEMPLATE_DIR = ROOT / "templates"
OUT_PATH = ROOT / "docs" / "index.html"
EVAL_PATH = ROOT / "eval_results.json"
BENCH_PATH = ROOT / "engine_benchmarks.json"

MODEL = "Qwen3-4B-Instruct-2507, 4-bit, MLX"
HARDWARE = "Mac Mini M4"
SERVER_REPO_URL = "https://github.com/GottaLearnItALL/Qwen-Inference-Server"
TRIAGE_REPO_URL = "https://github.com/GottaLearnItALL/Inference_Git_Triage"
README_URL = TRIAGE_REPO_URL + "#readme"

SEVERITY_ORDER = ["high", "medium", "low"]

# Never allowed anywhere in the page: credentials.
SECRETS = [r"gh[opsu]_[A-Za-z0-9]{20,}", r"github_pat_", r"GIT_TOKEN"]
# Never allowed in the parts this script writes itself (issue titles and
# summaries come from public GitHub and may legitimately quote paths).
LOCAL = [r"/Users/", r"/home/", r"/private/", r"git_triage[^ ]*\.db"]


def connect_ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"database not found: {path.name}")
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def load_run(conn: sqlite3.Connection, job_id: str) -> dict:
    job = conn.execute(
        "SELECT id, repo, created_at, total FROM jobs WHERE id = ?", (job_id,)
    ).fetchone()
    if job is None:
        raise SystemExit(f"job {job_id} not found")
    _, repo, created_at, total = job

    repo_row = conn.execute(
        "SELECT fetched_at, issue_count, label_config FROM repos WHERE repo = ?", (repo,)
    ).fetchone()
    if repo_row is None or repo_row[2] is None:
        raise SystemExit(f"no repo row / label config for {repo}")
    fetched_at, issue_count, label_config = repo_row
    config = json.loads(label_config)

    counts = dict(conn.execute(
        "SELECT status, COUNT(*) FROM items WHERE job_id = ? GROUP BY status", (job_id,)
    ).fetchall())
    started, finished = conn.execute(
        "SELECT MIN(started_at), MAX(finished_at) FROM items WHERE job_id = ?", (job_id,)
    ).fetchone()
    wall_s = (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()

    rows = conn.execute(
        """SELECT i.issue_number, s.title, i.result
           FROM items AS i JOIN issues AS s
             ON s.number = i.issue_number AND s.repo = ?
           WHERE i.job_id = ? AND i.status = 'done'
           ORDER BY i.issue_number DESC""",
        (repo, job_id),
    ).fetchall()

    return {
        "job_id": job_id,
        "repo": repo,
        "created_at": created_at,
        "total": total,
        "snapshot_date": (fetched_at or "")[:10],
        "issue_count": issue_count,
        "config": config,
        "done": counts.get("done", 0),
        "failed": counts.get("failed", 0),
        "other_status": sum(v for k, v in counts.items() if k not in ("done", "failed")),
        "wall_s": wall_s,
        "rows": rows,
    }


def display(config: dict, component: str) -> str:
    return config.get("display_names", {}).get(component, component)


def build_issues(run: dict) -> list[dict]:
    issues = []
    for number, title, result in run["rows"]:
        r = json.loads(result)
        issues.append({
            "n": number,
            "t": title,
            "type": r.get("type"),
            "comp": display(run["config"], r.get("component")),
            "sev": r.get("severity"),
            "sum": r.get("summary", ""),
        })
    return issues


def fmt_duration(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if h else f"{m} min {s} s"


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def throughput_bars(bench: dict) -> list[dict]:
    t = bench["throughput"]
    values = [v for v in t["naive"] + t["batched"] if v is not None]
    top = max(values) if values else 1
    bars = []
    for c, naive, batched in zip(t["concurrency"], t["naive"], t["batched"]):
        bars.append({
            "c": c,
            "naive": naive,
            "batched": batched,
            "naive_w": 0 if naive is None else round(100 * naive / top, 1),
            "batched_w": 0 if batched is None else round(100 * batched / top, 1),
        })
    return bars


def ratio(a: float | None, b: float | None) -> str:
    if not a or not b:
        return "—"
    return f"{b / a:.1f}×"


def build_accuracy(evals: dict, config: dict) -> tuple[list[dict], str]:
    table = []
    for field in ("type", "component"):
        f = evals["fields"][field]
        table.append({
            "field": field,
            "n": f["llm"]["n"],
            "majority_label": display(config, f["majority"]["label"]) if field == "component" else f["majority"]["label"],
            "majority": pct(f["majority"]["accuracy"]),
            "tfidf": pct(f["tfidf"]["accuracy"]),
            "llm": pct(f["llm"]["accuracy"]),
            "llm_correct": f["llm"]["correct"],
            "misses": f["misses"],
        })

    comp = evals["fields"]["component"]
    top = comp["top_confusions"][:3]
    pairs = ", ".join(
        f"{display(config, c['truth'])} → {display(config, c['pred'])} ({c['count']})" for c in top
    )
    error_line = (
        f"Most misses are component mix-ups between neighbouring packages "
        f"({comp['misses']} component misses vs {evals['fields']['type']['misses']} type misses). "
        f"Top confusions, true → predicted: {pairs}."
    )
    return table, error_line


def check_clean(html: str) -> None:
    own = re.sub(r'<script type="application/json" id="issues-data">.*?</script>', "", html, flags=re.S)
    checks = [(p, html) for p in SECRETS] + [(p, own) for p in LOCAL]
    for pattern, text in checks:
        m = re.search(pattern, text)
        if m:
            raise SystemExit(f"refusing to write: output matches {pattern!r} near "
                             f"{text[max(0, m.start() - 40):m.end() + 40]!r}")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/build_site.py <job_id>")
    job_id = sys.argv[1]

    evals = json.loads(EVAL_PATH.read_text())
    if evals.get("job_id") != job_id:
        raise SystemExit(f"eval_results.json is for {evals.get('job_id')}, not {job_id}; "
                         f"run: uv run python -m triage.eval {job_id}")
    bench = json.loads(BENCH_PATH.read_text())

    with connect_ro(DB_PATH) as conn:
        run = load_run(conn, job_id)

    issues = build_issues(run)
    accuracy, error_line = build_accuracy(evals, run["config"])

    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    html = env.get_template("site.html.j2").render(
        repo=run["repo"],
        repo_url=f"https://github.com/{run['repo']}",
        server_repo_url=SERVER_REPO_URL,
        triage_repo_url=TRIAGE_REPO_URL,
        readme_url=README_URL,
        model=MODEL,
        hardware=HARDWARE,
        run=run,
        wall=fmt_duration(run["wall_s"]),
        per_min=f"{run['done'] / (run['wall_s'] / 60):.1f}" if run["wall_s"] else "—",
        bench=bench,
        bars=throughput_bars(bench),
        peak_ratio=ratio(max(v for v in bench["throughput"]["naive"] if v is not None),
                         max(v for v in bench["throughput"]["batched"] if v is not None)),
        prefix_ratio=ratio(bench["prefix_caching"]["before"], bench["prefix_caching"]["after"]),
        ttft_ratio=ratio(bench["ttft"]["streaming"], bench["ttft"]["non_streaming"]),
        accuracy=accuracy,
        error_line=error_line,
        issues=issues,
        types=sorted({i["type"] for i in issues if i["type"]}),
        components=sorted({i["comp"] for i in issues if i["comp"]}),
        severities=[s for s in SEVERITY_ORDER if any(i["sev"] == s for i in issues)],
    )

    check_clean(html)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html)
    print(f"wrote docs/index.html: {len(issues)} issues, {len(html) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
