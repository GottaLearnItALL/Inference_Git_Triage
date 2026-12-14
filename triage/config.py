from decimal import DivisionByZero
from typing import Literal
import requests
import sqlite3
from dotenv import load_dotenv
from triage.db import DB_PATH
from triage.settings import INFERENCE_BASE_URL
import os
from triage.labels import map_types
from openai import OpenAI
from pydantic import BaseModel
from collections import Counter
from openai import OpenAI
import regex as re

client = OpenAI(base_url=INFERENCE_BASE_URL, api_key='x')


import json
MIN_COUNT = 5
MAX_COVERAGE = 0.8
TOP_COMPONENTS = 6
load_dotenv()

class LabelEntry(BaseModel):
    name:str
    category: Literal["component","process","ignore"]
    description: str


class LabelSort(BaseModel):
    labels: list[LabelEntry]


SCHEME = {"labels":[
        {"name": "<label name>", "category": "<component|process|ignore>", "description": "<one line>"},
    ]}

LABEL_SORT_PROMPT = f""" You are categorizing the labels of a GitHub repository.
Each line below gives a label's name, how many open issues use it, and its description.

Assign every label exactly one category:
- component: a part of the codebase (package, module, integration)
- process: workflow or status (who filed it, triage stage, help needed)
- ignore: anything else

Return every label exactly once, using its exact name.
For description, write one line saying what the label means.

Return ONLY a JSON object in this exact shape. No markdown, no code fences:
{json.dumps(SCHEME,indent=2)}
    """

def build_repo_label(repo:str):
    labels = {}
    page = 1
    while page:
        data = requests.get(url=f"https://api.github.com/repos/{repo}/labels"
        ,params={
            "per_page":100,
            "page":page
        },
        headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {os.environ.get('GIT_TOKEN')}"
                } )
        
        data.raise_for_status()

        batch = data.json()

        if not batch:
            break
        for label in batch:
            labels[label["name"]] = label["description"] or ""
            
        page+=1
        if page>50:
            raise RuntimeError(f'{repo}: more than 5000 labels?')
    return labels

def count_label_usage(repo:str):
    with sqlite3.connect(DB_PATH) as conn:
        query = """ SELECT j.value, COUNT(*)
                    FROM issues, json_each(issues.labels) AS j
                    WHERE issues.repo = ?
                    GROUP BY j.value
                    """

        usage = conn.execute(query, (repo,)).fetchall()
        return dict(usage)

def label_report(repo:str):
    labels = build_repo_label(repo)
    counts = count_label_usage(repo)

    rows = [
        (name,counts.get(name,0),desc) for name,desc in labels.items()
    ]

    sorted_rows = sorted(rows, key=lambda x: x[1], reverse=True)

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT issue_count FROM repos WHERE repo=?",(repo,)).fetchone()
        total_issues = row[0] or 0

    kept, dropped = {},{}
    if not sorted_rows:
        raise ValueError(f"no labels found for {repo}")

    # Constraints
    for name,count,desc in sorted_rows:
        if total_issues ==0:
            raise DivisionByZero(f'Division By Zero')
        coverage = count/total_issues
        if count < MIN_COUNT:
            dropped[name] = ("too rare",count)
        elif coverage > MAX_COVERAGE:
            dropped[name] = ("too common",count)
        else:
            kept[name] = (count,desc)

    type_map, remaining = map_types(kept)
    # print("TYPES:", type_map)
    # print("DROPPED:")
    # for name, (reason, count) in sorted(dropped.items(), key=lambda x: -x[1][1]):
    #     print(f"  {count:>4}  {name}  ({reason})")
    
    return remaining, type_map, dropped
    
def format_labels(labels: dict) -> str:
    """Turn {name: (count, description)} into one line per label for the prompt."""
    return "\n".join(
        f"- {name} (used on {count} issues): {desc or 'no description'}"
        for name, (count, desc) in labels.items()
    )

def check_labels(raw, sent):
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)
    if isinstance(data, list):          # model skipped the wrapper
        data = {"labels": data}
    result = LabelSort.model_validate(data)

    returned = [label.name for label in result.labels]
    invented = set(returned) - sent
    skipped = sent - set(returned)
    dupes = {name for name, n in Counter(returned).items() if n > 1}

    problems = []
    if invented: problems.append(f"invented labels not in the list: {sorted(invented)}")
    if skipped:  problems.append(f"missing labels: {sorted(skipped)}")
    if dupes:    problems.append(f"labels listed more than once: {sorted(dupes)}")
    if problems:
        raise ValueError("; ".join(problems))
    return result

def build_config(left, types, dropped, parsed, source):
    model_desc = {e.name: e.description for e in parsed.labels}

    components = [e.name for e in parsed.labels if e.category == "component"]
    components.sort(key=lambda n: left[n][0], reverse=True)   # by usage count

    top, rest = components[:TOP_COMPONENTS], components[TOP_COMPONENTS:]

    return {
        "types": types,
        "components": {
            name: (left[name][1] or model_desc[name])   # GitHub desc first
            for name in top
        },
        "other_components": rest,
        "non_components": [e.name for e in parsed.labels if e.category != "component"],
        "dropped": {name: reason for name, (reason, _) in dropped.items()},
        "source": source,
    }

def save_config(repo, config):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "UPDATE repos SET label_config = :c WHERE repo = :r",
            {"c": json.dumps(config, indent=2), "r": repo},
        )
        assert cur.rowcount == 1, f"no repos row for {repo}"

def sample_titles(repo: str, label: str, n: int=10)-> list[str]:
    with sqlite3.connect(DB_PATH) as conn:
        label_query = """ SELECT i.title
                    FROM issues AS i, json_each(i.labels) As j
                    WHERE i.repo = :repo
                        AND j.value = :label
                        AND i.number % 5 != 0
                    ORDER BY i.number
                    LIMIT :n
                    """
        match = conn.execute(label_query,{"repo":repo,"label":label,"n":n}).fetchall()
    return [r[0] for r in match]

def describe_components(repo:str, components:list) -> dict[str,str]:
    sys_prompt = """Each label below has example issue titles. 
    For each label, write one line on what it covers, 
    distinct from the others. Return JSON {label: description} Describe the area of the codebase, 
    the APIs and concepts it owns, not individual bugs. 
    Ignore titles that don't fit the majority. Don't expand acronyms. """
    
    lines = []
    for names in components:
        title = sample_titles(repo, names)
        lines.append(f"{names}:")
        for t in title:
            lines.append(f'-{t}')
        lines.append("")
    
    user_msg = "\n".join(lines)

    response = client.chat.completions.create(
        model="Qwen",
        messages=[
            {"role":"system","content":sys_prompt},
            {"role":"user","content":user_msg}
        ],
        max_tokens=600
    )

    sent = set(components)
    raw = response.choices[0].message.content
    descriptions = validate_descriptions(raw,sent)
    return descriptions

def validate_descriptions(raw: str, sent: set[str]) -> dict[str, str]:
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON: {e}")

    if not isinstance(data, dict):
        raise ValueError("expected a JSON object of {label: description}")

    problems = []
    invented = set(data) - sent
    missing = sent - set(data)
    if invented:
        problems.append(f"labels not in the list: {sorted(invented)}")
    if missing:
        problems.append(f"missing labels: {sorted(missing)}")

    bad = [k for k, v in data.items() if k in sent and (not isinstance(v, str) or not v.strip())]
    if bad:
        problems.append(f"empty or non-text descriptions: {sorted(bad)}")

    if problems:
        raise ValueError("; ".join(problems))

    return {k: data[k].strip() for k in sent}

def sort_labels(remaining:dict):
    text = format_labels(remaining)
    sent = set(remaining)
    raw = client.chat.completions.create(
    model="Qwen",
    messages = [
        {"role":"system","content":LABEL_SORT_PROMPT},    
        {"role":"user", "content": text}
    ],
    max_tokens=1500)
    response = raw.choices[0].message.content
    result = check_labels(response, sent)
    return result,"model"


def generate_config(repo):
    print(f"[config] generating for {repo}", flush=True)
    remaining, type_map, dropped = label_report(repo)
    parsed, source = sort_labels(remaining)
    config = build_config(remaining, type_map, dropped,parsed,source)

    try:
        config["components"] = describe_components(repo, list(config["components"]))
        config["display_names"] = {name:display_name(name,remaining[name][1]) for name in config["components"]}
        config["source"] = "generated"
    except Exception as e:
        config["source"] = f"github (generation failed: {e})"

    print(f"[config] descriptions: {config.get('source')}", flush=True)
    
    save_config(repo, config)
    return config


def display_name(name:str , github_desc:str) -> str:
    m = re.search(r"`([^`]+)`", github_desc or "")
    return m.group(1) if m else name


    
# MODEL SORT



if __name__ =="__main__":
    repo = "langchain-ai/langchain"
    config  = generate_config(repo)

