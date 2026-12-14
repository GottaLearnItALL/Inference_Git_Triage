from openai import OpenAI
import json
from triage.db import DB_PATH
from triage.settings import INFERENCE_BASE_URL
import sqlite3
from statistics import median

client = OpenAI(base_url=INFERENCE_BASE_URL, api_key='x')

MAX_CHARS = 6000

def parse_sections(body):
    
    header_split = body.split('### ')[1:]

    parsed_dict = {}

    for section in header_split:
        header,_,content = section.partition("\n")
        parsed_dict[header.strip()] = content.strip()

    return parsed_dict

WANTED = ["Description", "Error Message and Stack Trace (if applicable)", "Feature Description", "Use Case","Proposed Solution"]
def build_text(title,body):

    parts = [title]
    sections = parse_sections(body)
    
    for name in WANTED:
        content = sections.get(name)
        if content and content != '_No response_':
            parts.append(content)
    if len(parts) == 1:
        parts.append(body[:2000])
    
    output = "\n\n".join(parts)
    return output[:MAX_CHARS]




TYPES = ["bug", "feature request", "documentation"]
COMPONENTS = ["core", "langchain", "openai", "anthropic",
              "text-splitters", "mcp"]


def true_value(labels,vocab):
    hits = [l for l in labels if l in vocab]
    if len(hits) == 1:
        return hits[0]
    return None


# GIT TRIAGE V1

if __name__ == "__main__":
    # Dev-only token analysis: needs mlx-lm installed, which this repo does not depend on.
    from mlx_lm import load
    model,tokenizer = load('mlx-community/Qwen3-4B-Instruct-2507-4bit')

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT number, title, body, labels FROM issues").fetchall()

    SYS_PROMPT = """  You are triaging Github issues for the langchainai/langchain repository.
                
                Return ONLY in JSON object with these exact field:
                
                "type":      one of ["bug", "feature request", "documentation"]
                "component": one of ["langchain-core", "langchain", "langchain-openai",
                        "langchain-anthropic", "langchain-text-splitters",
                        "mcp", "other"]
                "severity":  one of ["low", "medium", "high"]
                "summary":   one sentence describing the issue

                No markdown, no code fences, no explanation. JSON only.

                Choose the component from the package in the import paths and file paths,
    not from words that appear in error messages.

    Here are more details about each components:

    langchain-core: base abstractions — Runnable, messages, prompts, callbacks, tracers
    langchain: agents, middleware, chains, high-level APIs built on core
    langchain-openai / langchain-anthropic: provider chat model integrations
    langchain-text-splitters: document splitting utilities
    """

    # results = []
    # COMPONENT_MAP = {
    #     "langchain-core": "core",
    #     "langchain": "langchain",
    #     "langchain-openai": "openai",
    #     "langchain-anthropic": "anthropic",
    #     "langchain-text-splitters": "text-splitters",
    #     "mcp": "mcp",
    #     "other": "other",
    # }
    # for number, title, body, labels_json in rows[:10]:
    #     labels = json.loads(labels_json)
    #     text = build_text(title, body)
    #     r = client.chat.completions.create(
    #         model="qwen",
    #         messages=[
    #             {"role":"system","content":SYS_PROMPT},
    #             {"role":"user","content":text}], max_tokens=200)

    #     pred = json.loads(r.choices[0].message.content)
    #     results.append({
    #         "number": number,
    #         "pred_type": pred["type"],
    #         "true_type": true_value(labels, TYPES),
    #         "pred_comp": COMPONENT_MAP.get(pred["component"],"other"),
    #         "true_comp": true_value(labels, COMPONENTS),
    #     })

    sys_prompt = len(tokenizer.apply_chat_template([
        {"role":"system", "content":SYS_PROMPT}
    ]))

    sys_token = tokenizer.apply_chat_template([
        {"role":"system", "content":SYS_PROMPT}
    ])  
     
    rows = conn.execute("SELECT title, body FROM issues").fetchall()
    texts = [build_text(title,body) for title,body in rows]
    full_tokens = tokenizer.apply_chat_template(
        [
            {"role":"system", "content":SYS_PROMPT},
            {"role":"user", "content":texts[0]}
        ]
    )

    print(f"System Tokens: {sys_token}")
    print(f"Full Tokens: {full_tokens}")
    print(f"Aligned: {full_tokens[:len(sys_token)] == sys_token}")

    tokenized_results = []
    for res in texts:
        token_result = len(tokenizer.encode(res))
        tokenized_results.append(token_result)
    print(f"MAX SYSTEM PROMPT TOKENS SIZE: {sys_prompt}")
    print(f"MAX ISSUE TOKENS SIZE: {max(tokenized_results)}")
    print(f"MIN ISSUE TOKENs SIZE: {min(tokenized_results)}")
    print(f"MEDIAN ISSUE TOKENs SIZE: {median(tokenized_results)}")
    print(f"SYSTEM PERCENT: {(sys_prompt)/(sys_prompt+median(tokenized_results))}")

    

