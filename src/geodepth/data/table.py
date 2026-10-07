"""The object table every method/evaluator consumes: objects.jsonl joined with type_probs.jsonl."""
from __future__ import annotations

from geodepth.io import read_jsonl, run_path


def join_type_probs(objects: list[dict], type_probs: list[dict]) -> list[dict]:
    by_id = {t["object_id"]: t for t in type_probs}
    for o in objects:
        t = by_id.get(o["object_id"])
        o["head"] = t["head"] if t else None
        o["type_probs"] = t["probs"] if t else None
    return objects


def load_table(type_probs_key: str = "type_probs_run") -> list[dict]:
    objects = read_jsonl(run_path("objects_run") / "objects.jsonl")
    try:
        probs = read_jsonl(run_path(type_probs_key) / "type_probs.jsonl")
    except KeyError:
        probs = []
    return join_type_probs(objects, probs)
