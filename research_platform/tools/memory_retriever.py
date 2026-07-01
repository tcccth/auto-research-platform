#!/usr/bin/env python3
"""
memory_retriever.py

Retrieve relevant records from workspace/experiment_memory/memory_index.jsonl.

This is intentionally lightweight: no external database, no embeddings, and no
heavy dependencies. It uses BM25-style lexical scoring plus small metadata
boosts for tags, memory type, failure mode, and recommendation matches.
"""

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


INDEX_REL = Path("experiment_memory") / "memory_index.jsonl"
RETRIEVAL_LOG_REL = Path("experiment_memory") / "retrieval_logs.jsonl"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "if", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "with", "without", "we", "will", "can",
    "should", "using", "use", "uses", "used",
}


def resolve_workspace(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def tokenize(text: Any) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]+", str(text).lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def compact_text(text: Any, limit: int = 900) -> str:
    compact = " ".join(redact_sensitive(str(text)).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def redact_sensitive(text: str) -> str:
    key_value_patterns = [
        r"(?i)(api[_-]?key|token|secret|password|authorization|bearer)\s*[:=]\s*['\"]?[^'\"\s,;}]+",
        r"(?i)(dashscope[_-]?api[_-]?key\s*[:=]\s*)[^'\"\s,;}]+",
        r"(?i)(openrouter[_-]?api[_-]?key\s*[:=]\s*)[^'\"\s,;}]+",
        r"(?i)(openai[_-]?compatible[_-]?api[_-]?key\s*[:=]\s*)[^'\"\s,;}]+",
    ]
    redacted = text
    for pattern in key_value_patterns:
        redacted = re.sub(pattern, lambda m: m.group(1) + "=<REDACTED>", redacted)
    redacted = re.sub(r"(?i)sk-or-v1-[a-z0-9_-]{12,}", "<REDACTED_OPENROUTER_KEY>", redacted)
    redacted = re.sub(r"(?i)sk-[a-z0-9_-]{12,}", "<REDACTED_API_KEY>", redacted)
    return redacted


def read_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def read_json_or_jsonl(path: Path) -> Dict[str, Any]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
                except Exception:
                    continue
        return rows[-1] if rows else {}
    return read_json(path)


def iter_text_values(value: Any) -> Iterable[str]:
    if value is None:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, (int, float, bool)):
        yield str(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from iter_text_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_text_values(item)


def record_text(record: Dict[str, Any]) -> str:
    parts = [
        record.get("memory_type", ""),
        record.get("source_path", ""),
        record.get("summary", ""),
        " ".join(record.get("tags") or []),
        record.get("failure_mode", ""),
        record.get("recommendation", ""),
    ]
    evidence = record.get("evidence")
    if evidence:
        parts.extend(iter_text_values(evidence))
    return "\n".join(str(p) for p in parts if p)


def load_index(workspace: Path) -> List[Dict[str, Any]]:
    index_path = workspace / INDEX_REL
    records: List[Dict[str, Any]] = []
    if not index_path.exists():
        return records
    with index_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                row["_index_line"] = line_no
                records.append(row)
    return records


def build_query_from_idea(path: Path) -> str:
    data = read_json_or_jsonl(path)
    idea = data.get("idea", data)
    fields = [
        idea.get("Title", ""),
        idea.get("Name", ""),
        idea.get("Short Hypothesis", ""),
        idea.get("Abstract", ""),
        idea.get("Experiments", ""),
        idea.get("Risk Factors and Limitations", ""),
    ]
    return compact_text(" ".join(" ".join(iter_text_values(f)) for f in fields), 3000)


def build_query_from_plan(path: Path) -> str:
    data = read_json(path)
    plan = data.get("plan", data)
    source_idea = data.get("source_idea", {})
    fields = [
        data.get("source_idea_title", ""),
        source_idea.get("Title", ""),
        source_idea.get("Abstract", ""),
        plan.get("hypothesis", ""),
        plan.get("minimal_task", ""),
        plan.get("dataset", ""),
        plan.get("model", ""),
        plan.get("baseline", ""),
        plan.get("intervention", ""),
        plan.get("intervention_primitives", ""),
        plan.get("evaluation_protocol", ""),
        plan.get("selection_protocol", ""),
        plan.get("metric", ""),
        plan.get("success_criterion", ""),
        plan.get("failure_condition", ""),
        data.get("verdict", ""),
    ]
    return compact_text(" ".join(" ".join(iter_text_values(f)) for f in fields), 4000)


def bm25_search(records: List[Dict[str, Any]], query: str, top_k: int) -> List[Tuple[float, Dict[str, Any]]]:
    query_terms = tokenize(query)
    if not records or not query_terms:
        return []

    docs = []
    df: Counter = Counter()
    for record in records:
        text = record_text(record)
        terms = tokenize(text)
        tf = Counter(terms)
        docs.append((record, terms, tf))
        for term in tf:
            df[term] += 1

    n_docs = len(docs)
    avgdl = sum(len(terms) for _, terms, _ in docs) / max(n_docs, 1)
    query_tf = Counter(query_terms)
    k1 = 1.5
    b = 0.75

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for record, terms, tf in docs:
        dl = len(terms) or 1
        score = 0.0
        for term, q_count in query_tf.items():
            if term not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += idf * ((tf[term] * (k1 + 1.0)) / denom) * (1.0 + math.log(q_count))

        score += metadata_boost(record, set(query_terms))
        if score > 0:
            scored.append((score, record))

    scored.sort(
        key=lambda item: (
            item[0],
            str(item[1].get("created_at", "")),
            str(item[1].get("memory_id", "")),
        ),
        reverse=True,
    )
    return scored[:top_k]


def metadata_boost(record: Dict[str, Any], query_terms: set) -> float:
    boost = 0.0
    metadata_values = [
        record.get("memory_type", ""),
        record.get("failure_mode", ""),
        record.get("recommendation", ""),
        " ".join(record.get("tags") or []),
    ]
    for value in metadata_values:
        overlap = query_terms.intersection(tokenize(value))
        boost += 0.3 * len(overlap)
    return boost


def format_record(rank: int, score: float, record: Dict[str, Any]) -> str:
    tags = ", ".join(record.get("tags") or [])
    evidence = record.get("evidence") or {}
    evidence_bits = []
    for key in [
        "plan_id", "run_id", "run_dir", "status", "result", "success",
        "computed_delta", "runtime_seconds", "next_action",
    ]:
        if key in evidence and evidence[key] is not None:
            evidence_bits.append(f"{key}={evidence[key]}")

    lines = [
        f"### Memory {rank} score={score:.3f}",
        f"- id: {record.get('memory_id', '')}",
        f"- type: {record.get('memory_type', '')}",
        f"- source: {record.get('source_path', '')}",
    ]
    if record.get("created_at"):
        lines.append(f"- created_at: {record.get('created_at')}")
    if tags:
        lines.append(f"- tags: {tags}")
    if record.get("failure_mode"):
        lines.append(f"- failure_mode: {record.get('failure_mode')}")
    if record.get("recommendation"):
        lines.append(f"- recommendation: {record.get('recommendation')}")
    if evidence_bits:
        lines.append(f"- evidence: {'; '.join(evidence_bits)}")
    lines.append(f"- summary: {compact_text(record.get('summary', ''), 900)}")
    return "\n".join(lines)


def format_context(query: str, scored: List[Tuple[float, Dict[str, Any]]], top_k: int) -> str:
    lines = [
        "## Retrieved Research Memory Context",
        f"Query: {compact_text(query, 500)}",
        f"Requested top_k: {top_k}",
        f"Returned records: {len(scored)}",
        "",
    ]
    if not scored:
        lines.append("No relevant memory records found.")
        return "\n".join(lines)

    for rank, (score, record) in enumerate(scored, 1):
        lines.append(format_record(rank, score, record))
        lines.append("")
    return "\n".join(lines).rstrip()


def run_search(workspace: Path, query: str, top_k: int) -> str:
    records = load_index(workspace)
    scored = bm25_search(records, query, top_k)
    return format_context(query, scored, top_k)


def retrieve_context(workspace: Path, query: str, top_k: int) -> Tuple[str, List[Tuple[float, Dict[str, Any]]]]:
    records = load_index(workspace)
    scored = bm25_search(records, query, top_k)
    return format_context(query, scored, top_k), scored


def log_retrieval(
    workspace: Path,
    caller: str,
    query: str,
    top_k: int,
    scored: List[Tuple[float, Dict[str, Any]]],
    source_path: str = "",
) -> None:
    log_path = workspace / RETRIEVAL_LOG_REL
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "retrieved_at": datetime.now().isoformat(timespec="seconds"),
        "caller": caller,
        "source_path": source_path,
        "top_k": top_k,
        "query": compact_text(query, 1200),
        "returned": [
            {
                "rank": idx,
                "score": round(score, 6),
                "memory_id": record.get("memory_id"),
                "memory_type": record.get("memory_type"),
                "source_path": record.get("source_path"),
            }
            for idx, (score, record) in enumerate(scored, 1)
        ],
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve prompt-ready research memory context.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Search memory_index.jsonl with a free-text query")
    p_search.add_argument("--workspace", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--top-k", type=int, default=5)

    p_planner = sub.add_parser("planner-context", help="Build planner context from an idea JSON/JSONL file")
    p_planner.add_argument("--workspace", required=True)
    p_planner.add_argument("--idea-file", required=True)
    p_planner.add_argument("--top-k", type=int, default=5)

    p_codegen = sub.add_parser("codegen-context", help="Build codegen context from a plan JSON file")
    p_codegen.add_argument("--workspace", required=True)
    p_codegen.add_argument("--plan-file", required=True)
    p_codegen.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    workspace = resolve_workspace(args.workspace)
    top_k = max(1, int(args.top_k))

    if args.command == "search":
        query = args.query
    elif args.command == "planner-context":
        idea_file = Path(args.idea_file).expanduser()
        query = build_query_from_idea(idea_file)
    elif args.command == "codegen-context":
        plan_file = Path(args.plan_file).expanduser()
        query = build_query_from_plan(plan_file)
    else:
        parser.error(f"Unknown command: {args.command}")

    print(run_search(workspace, query, top_k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
