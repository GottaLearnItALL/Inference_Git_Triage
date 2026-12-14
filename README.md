Inference Git Triage

A batch triage service that sorts the open-issue backlog of a real open-source project, using a local LLM.

The model is served by my own inference server (Qwen-Inference-Server repo: Qwen3-4B on MLX, hand-written continuous batching). This service talks to it only through its OpenAI-compatible API. No imports from the server code, and it does not need MLX installed.

Workload: langchain-ai/langchain, 594 open issues

What it does  
Triages GitHub issues in bulk. You submit a job, background workers send every issue through the model, and each one comes back with a type, component, severity, and one-line summary, validated against a schema.  

Run  
Start the inference server first (default http://127.0.0.1:8000/v1).  
uv sync  
uv run python -m triage          (http://127.0.0.1:8001, override with HOST / PORT)  
INFERENCE_BASE_URL               where the model lives, default http://127.0.0.1:8000/v1  
GIT_TOKEN in .env                GitHub token for fetching issues and labels  

How it works  
POST /v1/jobs ──► SQLite (jobs + items) ──► 10 async workers  
                                                │  
                                   OpenAI-compatible API (INFERENCE_BASE_URL)  
                                                │  
                                     inference server  

Job layer. Jobs and their items live in SQLite, so a crash mid-job loses nothing: on restart, interrupted items go back to pending and the job picks up where it left off.  

Triage on a real backlog

issues processed	181 (first full job run)
workers	10
wall clock	10 min 42 s, about 15 issues/min
first pass	161 done, 20 failed
why they failed	all 20 named a package outside the allowed list
after fix	181 / 181 done

Every item ends either done or explicitly failed with a stored reason. Nothing is silently dropped.

Early accuracy, 10 issues, not a proper held-out test:

field	model	always-guess-the-most-common
component	8/9	6/9
type	9/10	9/10

The type number means nothing yet. Almost every issue in the sample was a bug, and the model predicted “bug” every time. A balanced, held-out evaluation is still to do.

Where it broke, and what I changed

The model’s input leaked the answer.
LangChain’s issue template has checkboxes where the reporter ticks the issue type and package. Feeding raw issue text would have let the model read the answer instead of working it out. I parse the template into sections and keep only the description and error output. That also cut a typical issue from ~5,200 characters to ~1,500.

Smaller bugs, each found by testing a failure path on purpose:

A database update silently matched zero rows because its parameters were in the wrong order, leaving items stuck at running forever. Switched to named parameters, and added a check that each update hits exactly one row.
Retries couldn’t help: greedy decoding gives the same answer every time, so retrying the same prompt repeats the same mistake. Fixed by mapping out-of-list components to other before validation.
Known gaps
Severity is predicted but can’t be graded, because the repo has no severity labels.
Accuracy so far comes from a small, non-held-out sample.

End to end, 10 issues with caching on vs off: all 30 classification fields identical; 8/10 results byte-identical; 2 differed only in summary wording due to bf16 near-ties.
