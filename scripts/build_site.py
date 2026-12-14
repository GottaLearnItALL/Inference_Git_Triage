"""Build the static report site: docs/index.html.

    uv run python scripts/build_site.py <job_id>

Reads the triage SQLite DB (read-only), eval_results.json (written by
`python -m triage.eval <job_id>`) and engine_benchmarks.json, renders
templates/site.html.j2 and writes docs/index.html. No network calls at
build time or in the page. Chart geometry is computed here, so the page
renders as plain SVG/HTML; JavaScript only adds tooltips and the explorer.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from collections import Counter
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

AUTHOR = "Aryan Bhat"
MODEL = "Qwen3-4B-Instruct-2507, 4-bit, MLX"
HARDWARE = "Mac Mini M4"
SERVER_REPO_URL = "https://github.com/GottaLearnItALL/Qwen-Inference-Server"
TRIAGE_REPO_URL = "https://github.com/GottaLearnItALL/Inference_Git_Triage"
README_URL = TRIAGE_REPO_URL + "#readme"
N_WORKERS = 10

SEVERITY_ORDER = ["high", "medium", "low"]

# Never allowed anywhere in the page: credentials.
SECRETS = [r"gh[opsu]_[A-Za-z0-9]{20,}", r"github_pat_", r"GIT_TOKEN"]
# Never allowed in the parts this script writes itself (issue titles and
# summaries come from public GitHub and may legitimately quote paths).
LOCAL = [r"/Users/", r"/home/", r"/private/", r"git_triage[^ ]*\.db"]


# ---------------------------------------------------------------- data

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
    t0 = datetime.fromisoformat(started)
    wall_s = (datetime.fromisoformat(finished) - t0).total_seconds()

    finish_times = [
        (datetime.fromisoformat(r[0]) - t0).total_seconds()
        for r in conn.execute(
            "SELECT finished_at FROM items WHERE job_id = ? AND status = 'done' "
            "AND finished_at IS NOT NULL ORDER BY finished_at", (job_id,))
    ]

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
        "finish_times": finish_times,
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


# ---------------------------------------------------------------- formatting

def fmt_duration(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if h else f"{m} min {s} s"


def fmt_num(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:g}" if x == int(x) else f"{x:.1f}" if x >= 10 else f"{x:.2f}".rstrip("0")


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def ratio(a: float | None, b: float | None) -> str:
    if not a or not b:
        return "—"
    return f"{b / a:.1f}×"


def nice_max(v: float, steps: int = 4) -> tuple[float, list[float]]:
    """Smallest clean axis maximum >= v, using 3 to `steps` + 1 even ticks."""
    best = None
    for k in range(3, steps + 2):
        raw = v / k
        mag = 10 ** math.floor(math.log10(raw))
        step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
        if best is None or step * k < best[0] * best[1]:
            best = (step, k)
    step, k = best
    return step * k, [round(step * i, 6) for i in range(k + 1)]


def bar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Vertical bar with a rounded top (data end) and square baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


# ---------------------------------------------------------------- charts

def throughput_chart(bench: dict) -> dict:
    """Grouped columns: naive (baseline) vs batched, per concurrency."""
    t = bench["throughput"]
    W, H = 640, 300
    ml, mr, mt, mb = 48, 12, 20, 44
    pw, ph = W - ml - mr, H - mt - mb
    values = [v for v in t["naive"] + t["batched"] if v is not None]
    top, ticks = nice_max(max(values))
    band = pw / len(t["concurrency"])
    bw, gap = 24, 2
    peak = max(values)
    plateau = max(v for v in t["naive"] if v is not None)

    groups = []
    for i, (c, nv, bv) in enumerate(zip(t["concurrency"], t["naive"], t["batched"])):
        cx = ml + band * i + band / 2
        bars = []
        for j, (key, v) in enumerate((("naive", nv), ("batched", bv))):
            x = cx - bw - gap / 2 if j == 0 else cx + gap / 2
            if v is None:
                bars.append({"key": key, "missing": True, "x": x + bw / 2, "y": mt + ph - 6})
                continue
            h = ph * v / top
            y = mt + ph - h
            label = v == peak or (key == "naive" and v == plateau and c == max(
                cc for cc, vv in zip(t["concurrency"], t["naive"]) if vv == plateau))
            bars.append({"key": key, "missing": False, "d": bar_path(x, y, bw, h),
                         "v": fmt_num(v), "lx": x + bw / 2, "ly": y - 6, "label": label})
        tip = (f"{c} concurrent user{'s' if c != 1 else ''}|Naive: "
               f"{fmt_num(nv) + ' tok/s' if nv is not None else 'not measured'}|Batched: "
               f"{fmt_num(bv)} tok/s" + (f"|{bv / nv:.1f}× naive" if nv and bv else ""))
        groups.append({"c": c, "cx": cx, "bars": bars, "hx": ml + band * i, "hw": band, "tip": tip})

    return {
        "W": W, "H": H, "ml": ml, "mr": mr, "mt": mt, "pw": pw, "ph": ph,
        "ticks": [{"v": fmt_num(v), "y": mt + ph - ph * v / top} for v in ticks],
        "groups": groups,
        "rows": [{"c": c, "naive": fmt_num(n), "batched": fmt_num(b),
                  "x": f"{b / n:.1f}×" if n and b else "—"}
                 for c, n, b in zip(t["concurrency"], t["naive"], t["batched"])],
    }


def progress_chart(run: dict) -> dict:
    """Cumulative issues done over the wall-clock of the job."""
    times = run["finish_times"]
    W, H = 640, 260
    ml, mr, mt, mb = 48, 24, 16, 40
    pw, ph = W - ml - mr, H - mt - mb
    total_min = max(run["wall_s"], times[-1] if times else 1) / 60
    xmax, xticks = nice_max(total_min, 5)
    ymax, yticks = nice_max(len(times) or 1, 4)

    def X(m): return ml + pw * m / xmax
    def Y(n): return mt + ph - ph * n / ymax

    pts = [(0.0, 0)] + [(s / 60, i + 1) for i, s in enumerate(times)]
    line = "M" + " L".join(f"{X(m):.1f},{Y(n):.1f}" for m, n in pts)
    area = line + f" L{X(pts[-1][0]):.1f},{Y(0):.1f} L{X(0):.1f},{Y(0):.1f} Z"

    # Per-minute table and hover samples.
    per_min = []
    for minute in range(0, math.ceil(total_min) + 1):
        done = sum(1 for s in times if s / 60 <= minute)
        per_min.append({"m": minute, "done": done})
    end_m, end_n = pts[-1]
    rate = len(times) / total_min if total_min else 0
    return {
        "W": W, "H": H, "ml": ml, "mt": mt, "pw": pw, "ph": ph,
        "line": line, "area": area,
        "xticks": [{"v": fmt_num(v), "x": X(v)} for v in xticks],
        "yticks": [{"v": fmt_num(v), "y": Y(v)} for v in yticks],
        "end": {"x": X(end_m), "y": Y(end_n), "n": end_n, "m": end_m},
        "avg": {"y1": Y(0), "x1": X(0), "x2": X(end_m), "y2": Y(rate * end_m), "rate": f"{rate:.1f}"},
        "samples": {"x0": ml, "pw": pw, "xmax": xmax, "mt": mt, "ph": ph, "ymax": ymax,
                    "pts": [[round(m, 3), n] for m, n in pts]},
        "per_min": per_min,
    }


def accuracy_chart(evals: dict, config: dict) -> tuple[list[dict], str, list[dict]]:
    fields = []
    for field in ("type", "component"):
        f = evals["fields"][field]
        maj_label = display(config, f["majority"]["label"]) if field == "component" else f["majority"]["label"]
        fields.append({
            "field": field,
            "n": f["llm"]["n"],
            "misses": f["misses"],
            "llm_correct": f["llm"]["correct"],
            "bars": [
                {"key": "majority", "name": f"Always guess “{maj_label}”",
                 "v": f["majority"]["accuracy"], "label": pct(f["majority"]["accuracy"]),
                 "detail": f"{f['majority']['correct']}/{f['majority']['n']}"},
                {"key": "tfidf", "name": "TF-IDF + logistic regression",
                 "v": f["tfidf"]["accuracy"], "label": pct(f["tfidf"]["accuracy"]),
                 "detail": f"{f['tfidf']['correct']}/{f['tfidf']['n']}"},
                {"key": "llm", "name": "Qwen3-4B (this system)",
                 "v": f["llm"]["accuracy"], "label": pct(f["llm"]["accuracy"]),
                 "detail": f"{f['llm']['correct']}/{f['llm']['n']}"},
            ],
            "majority_label": maj_label,
            "majority": pct(f["majority"]["accuracy"]),
            "tfidf": pct(f["tfidf"]["accuracy"]),
            "llm": pct(f["llm"]["accuracy"]),
        })

    comp = evals["fields"]["component"]
    confusions = [
        {"truth": display(config, c["truth"]), "pred": display(config, c["pred"]), "count": c["count"]}
        for c in comp["top_confusions"]
    ]
    top = confusions[:3]
    pairs = ", ".join(f"{c['truth']} → {c['pred']} ({c['count']})" for c in top)
    error_line = (
        f"Most misses are component mix-ups between neighbouring packages "
        f"({comp['misses']} component misses vs {evals['fields']['type']['misses']} type misses). "
        f"Top confusions, true → predicted: {pairs}."
    )
    return fields, error_line, confusions


def distribution(issues: list[dict], key: str, order: list[str] | None = None) -> list[dict]:
    counts = Counter(i[key] for i in issues if i[key])
    names = order if order else [k for k, _ in counts.most_common()]
    total = sum(counts.values()) or 1
    top = max(counts.values()) if counts else 1
    return [{"name": n, "count": counts[n], "w": round(100 * counts[n] / top, 1),
             "share": f"{counts[n] / total:.0%}"} for n in names if counts.get(n)]


def compare(before: float | None, after: float | None, higher_is_better: bool) -> dict:
    vals = [v for v in (before, after) if v is not None]
    top = max(vals) if vals else 1
    return {
        "before": fmt_num(before), "after": fmt_num(after),
        "bw": 0 if before is None else round(100 * before / top, 1),
        "aw": 0 if after is None else round(100 * after / top, 1),
        "ratio": ratio(before, after) if higher_is_better else ratio(after, before),
    }


# ---------------------------------------------------------------- output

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
    acc_fields, error_line, confusions = accuracy_chart(evals, run["config"])
    t = bench["throughput"]
    peak_naive = max(v for v in t["naive"] if v is not None)
    peak_batched = max(v for v in t["batched"] if v is not None)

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
        author=AUTHOR,
        model=MODEL,
        hardware=HARDWARE,
        n_workers=N_WORKERS,
        run=run,
        wall=fmt_duration(run["wall_s"]),
        per_min=f"{run['done'] / (run['wall_s'] / 60):.1f}" if run["wall_s"] else "—",
        bench=bench,
        peak_naive=fmt_num(peak_naive),
        peak_batched=fmt_num(peak_batched),
        peak_ratio=ratio(peak_naive, peak_batched),
        throughput=throughput_chart(bench),
        progress=progress_chart(run),
        prefix=compare(bench["prefix_caching"]["before"], bench["prefix_caching"]["after"], True),
        ttft=compare(bench["ttft"]["non_streaming"], bench["ttft"]["streaming"], False),
        accuracy=acc_fields,
        error_line=error_line,
        confusions=confusions,
        dist_type=distribution(issues, "type"),
        dist_comp=distribution(issues, "comp"),
        dist_sev=distribution(issues, "sev", SEVERITY_ORDER),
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
