import sqlite3
from triage.db import DB_PATH
import json
import sys
from collections import Counter
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


REPO = "langchain-ai/langchain"
JOB_ID =  sys.argv[1]
print(JOB_ID)
RESULTS_PATH = Path(__file__).resolve().parent.parent / "eval_results.json"


def llm_summary(n, correct, misses):
    confusions = Counter((truth, pred) for _, _, truth, pred in misses)
    return {
        "llm": {"correct": correct, "n": n, "accuracy": correct / n},
        "misses": len(misses),
        "top_confusions": [
            {"truth": t, "pred": p, "count": k} for (t, p), k in confusions.most_common(5)
        ],
    }


def is_holdout(number: int) -> bool:
    return number % 5 == 0


def load_config(repo:str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        config_query = "SELECT label_config FROM repos WHERE repo=?"
        config = json.loads(conn.execute(config_query,(repo,)).fetchone()[0])
        issue_query = "SELECT number,title,labels FROM issues WHERE repo=?"
        rows = conn.execute(issue_query, (repo,)).fetchall()

        issues = [(n,t,json.loads(l)) for n,t,l in rows]

        test  = [i for i in issues if is_holdout(i[0])]   
        train = [i for i in issues if not is_holdout(i[0])]

        results_query = "SELECT issue_number, result FROM items WHERE job_id =? AND status = 'done'"
        results = {n: json.loads(r) for n,r in conn.execute(results_query, (JOB_ID,))}

        print("Total Issues:",len(issues))
        print("Total Train set:",len(train))
        print("Total Test set:",len(test))
       
    return train,test,results, config


def true_type(labels: list[str], config: dict)->str | None:
    matches = {
        utype
        for utype, repo_labels in config["types"].items()
        if any(l in labels for l in repo_labels)
    }
    return matches.pop() if len(matches) == 1 else None

def true_component(labels: list[str], config: dict)->str | None:
    comp = [l for l in labels if l in config["components"]]
    if len(comp) == 1:
        return comp[0]
    if len(comp) > 1:
        return None
    
    if any(l in config["other_components"] for l in labels):
        return "other"

    return None


def grade(holdout, predict, truth_fn, config,results):
    n = correct = missing = 0
    misses = []

    for number,title,labels in holdout:
        truth = truth_fn(labels,config)
        if truth is None:
            continue
        if number not in results:
            missing += 1              
            continue
        
        pred = predict(number,title)
        n+=1
        if pred == truth:
            correct+=1
        else:
            misses.append((number,title,truth,pred))
        
    if missing:
        # Gradable holdout issues with no 'done' result in this job (failed or never run).
        print(f"warning: {missing} gradable holdout issues have no result in {JOB_ID}; not counted in n")
    return n,correct,misses


def majority_baseline(train, test, truth_fn, config):
    # most common true value among the training issues.
    train_truths = [truth_fn(labels,config) for _,_,labels in train]
    train_truths = [t for t in train_truths if t is not None]
    if not train_truths:
        return None,0,0
    
    majority = Counter(train_truths).most_common(1)[0][0]

    n = correct = 0
    for _,_,labels in test:
        truth = truth_fn(labels,config)
        if truth is None:
            continue
        n+=1
        correct += (truth == majority)

    return majority,correct, n

def classifier_baseline(issues, config, truth_fn):
    """
    issues:   list of (number, title, labels_list) for the whole repo
    truth_fn: true_type or true_component
    returns:  (correct, n) on the holdout
    """
    train_x, train_y, test = [], [], []
    for number, title, labels in issues:
        truth = truth_fn(labels, config)
        if truth is None:
            continue                       # ungradable, skip everywhere
        if is_holdout(number):
            test.append((title, truth))
        else:
            train_x.append(title)
            train_y.append(truth)

    if len(set(train_y)) < 2:
        return 0, len(test)                # nothing to learn from

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(train_x, train_y)

    preds = model.predict([t for t, _ in test])
    correct = sum(p == truth for p, (_, truth) in zip(preds, test))
    return correct, len(test)



if __name__ == "__main__":
   
    train,test,results,config = load_config(REPO) 
    llm_type = lambda number,title: results.get(number,{}).get("type")
    llm_comp = lambda number,title: results.get(number,{}).get("component")
    
    summary = {"job_id": JOB_ID, "repo": REPO, "fields": {}}

    n, correct, misses = grade(test, llm_type, true_type, config,results)
    print(f"type       n={n}  LLM={correct / n:.0%}")
    print("Misses", len(misses))
    summary["fields"]["type"] = llm_summary(n, correct, misses)

    n, correct, misses = grade(test, llm_comp,true_component, config,results)
    print(f"component  n={n}  LLM={correct / n:.0%}")
    print(misses)
    print("Misses",len(misses))
    summary["fields"]["component"] = llm_summary(n, correct, misses)

    for field, fn in [("type", true_type), ("component", true_component)]:
        label, correct, n = majority_baseline(train, test, fn, config)
        print(f"{field:10} majority={label!r:20} {correct}/{n} = {correct/n:.0%}")
        summary["fields"][field]["majority"] = {"label": label, "correct": correct, "n": n, "accuracy": correct / n}
    
    conn = sqlite3.connect(DB_PATH)
    issues = [(n, t, json.loads(l)) for n, t, l in conn.execute(
    "SELECT number, title, labels FROM issues WHERE repo = ?", (REPO,))]
    for field, fn in [("type", true_type), ("component", true_component)]:
        c, n = classifier_baseline(issues, config, fn)
        print(f"{field:10} tfidf+logreg: {c}/{n} = {c/n:.0%}" if n else f"{field}: no data")
        summary["fields"][field]["tfidf"] = {"correct": c, "n": n, "accuracy": c / n if n else None}

    conn.close()

    # Read by scripts/build_site.py. Only records what was computed above.
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)