"""Score search and refusals. `python -m evals.run` uses the test questions, `--dev` the others.

Add --mlflow to record the run in MLflow.
"""
import json
import sys
from pathlib import Path

from rag.answer import ask, model_from_env
from rag.chunk import load
from rag.retrieve import Retriever


def questions(split: str) -> list[dict]:
    data = json.loads((Path(__file__).parent / "questions.json").read_text())
    return [q for q in data if q["split"] == split]


def rank(retriever: Retriever, q: dict, mode: str) -> int | None:
    """Position of the first passage from a correct section, looking at the top 5."""
    for i, p in enumerate(retriever.search(q["question"], 5, mode), 1):
        if p.id.rsplit("/", 1)[0] in q["expected"]:
            return i
    return None


def score(split: str, retriever: Retriever, model=None) -> dict:
    rows = questions(split)
    real = [q for q in rows if q["expected"]]
    fake = [q for q in rows if not q["expected"]]
    out = {"questions": len(real), "off_topic": len(fake)}
    for mode in ("bm25", "vector", "hybrid"):
        ranks = [rank(retriever, q, mode) for q in real]
        out[f"{mode}_top1"] = sum(r == 1 for r in ranks)
        out[f"{mode}_top5"] = sum(r is not None for r in ranks)
    out["wrongly_refused"] = sum(ask(q["question"], retriever, model).status == "refused" for q in real)
    out["off_topic_refused"] = sum(ask(q["question"], retriever, model).status == "refused" for q in fake)
    return out


if __name__ == "__main__":
    split = "dev" if "--dev" in sys.argv else "test"
    retriever, model = Retriever(load()), model_from_env()
    result = score(split, retriever, model)
    for name, value in result.items():
        print(f"{name:20} {value}")
    if "--misses" in sys.argv:
        for q in questions(split):
            if q["expected"] and rank(retriever, q, "bm25") is None:
                print("missed:", q["question"])
    if "--mlflow" in sys.argv:
        import mlflow
        mlflow.set_experiment("delta-docs-rag")
        with mlflow.start_run():
            mlflow.log_params({"split": split, "model": getattr(model, "model_id", "none"),
                               "passages": len(retriever.passages)})
            mlflow.log_metrics(result)
