#!/usr/bin/env python3
"""
research_memory.py

Build and inspect a lightweight research memory index.

The index is derived from existing experiment outputs and memory files. It does
not change worker behavior and only writes:

  workspace/experiment_memory/memory_index.jsonl
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


INDEX_NAME = "memory_index.jsonl"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def resolve_workspace(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    row["_line_no"] = line_no
                    rows.append(row)
            except Exception:
                continue
    return rows


def file_created_at(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except Exception:
        return now()


def rel_source(path: Path, workspace: Path, suffix: str = "") -> str:
    try:
        rel = path.resolve().relative_to(workspace.resolve())
        text = str(rel)
    except Exception:
        text = str(path)
    return f"{text}{suffix}"


def stable_id(memory_type: str, source_path: str, evidence: Any) -> str:
    payload = json.dumps(
        {"memory_type": memory_type, "source_path": source_path, "evidence": evidence},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"mem_{digest}"


def make_record(
    workspace: Path,
    source_file: Path,
    memory_type: str,
    summary: str,
    tags: Optional[List[str]] = None,
    failure_mode: str = "",
    recommendation: str = "",
    evidence: Optional[Dict[str, Any]] = None,
    created_at: str = "",
    source_suffix: str = "",
) -> Dict[str, Any]:
    evidence = evidence or {}
    source_path = rel_source(source_file, workspace, source_suffix)
    return {
        "memory_id": stable_id(memory_type, source_path, evidence or summary),
        "memory_type": memory_type,
        "source_path": source_path,
        "summary": summary,
        "tags": tags or [],
        "failure_mode": failure_mode,
        "recommendation": recommendation,
        "evidence": evidence,
        "created_at": created_at or file_created_at(source_file),
    }


def compact_text(text: str, limit: int = 500) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def tags_from_text(*values: Any) -> List[str]:
    text = " ".join(str(v).lower() for v in values if v is not None)
    tags = []
    patterns = {
        "success": ["success", "positive", "outperformed", "completed"],
        "failure": ["failed", "failure", "negative", "underperformed", "invalid", "error"],
        "codegen": ["codegen", "repair", "smoke", "syntax", "config"],
        "runtime": ["runtime", "timeout", "timed out", "run_status"],
        "metrics": ["metric", "delta", "baseline", "intervention"],
        "provider": ["provider", "api", "rate limit", "auth", "quota"],
        "audit": ["audit", "verdict"],
    }
    for tag, needles in patterns.items():
        if any(n in text for n in needles):
            tags.append(tag)
    return tags


def failure_from_text(*values: Any) -> str:
    text = " ".join(str(v).lower() for v in values if v is not None)
    if "rate limit" in text or "quota" in text or "api" in text or "auth" in text:
        return "provider_error"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "smoke" in text:
        return "smoke_test_failure"
    if "codegen" in text or "syntax" in text or "config" in text:
        return "codegen_failure"
    if "delta mismatch" in text or "relative delta mismatch" in text:
        return "metrics_inconsistency"
    if "negative" in text or "underperformed" in text:
        return "negative_result"
    if "failed" in text or "error" in text or "invalid" in text:
        return "execution_failure"
    return ""


def record_result_audit(path: Path, workspace: Path) -> Optional[Dict[str, Any]]:
    data = read_json(path)
    if not data:
        return None
    verdict = str(data.get("verdict") or "")
    result = str(data.get("result") or "")
    plan_id = data.get("plan_id")
    rel = data.get("computed_relative_percent")
    summary = compact_text(
        f"Result audit for {plan_id or path.parent.name}: "
        f"{verdict or result or 'no verdict'}"
    )
    evidence = {
        "plan_id": plan_id,
        "audit_passed": data.get("audit_passed"),
        "experiment_valid": data.get("experiment_valid"),
        "result": result,
        "computed_delta": data.get("computed_delta"),
        "computed_relative_percent": rel,
        "claimed_success": data.get("claimed_success"),
        "recomputed_success": data.get("recomputed_success"),
        "next_action": data.get("next_action"),
    }
    return make_record(
        workspace,
        path,
        "result_audit",
        summary,
        tags=tags_from_text(verdict, result, evidence),
        failure_mode=failure_from_text(verdict, result, evidence),
        recommendation=str(data.get("next_action") or ""),
        evidence=evidence,
        created_at=str(data.get("audited_at") or ""),
    )


def record_run_status(path: Path, workspace: Path) -> Optional[Dict[str, Any]]:
    data = read_json(path)
    if not data:
        return None
    status = str(data.get("status") or "unknown")
    summary = compact_text(
        f"Run {path.parent.name} status={status}; "
        f"runtime={data.get('runtime_seconds', data.get('runtime_s', 'unknown'))}s."
    )
    evidence = {
        "run_dir": path.parent.name,
        "status": data.get("status"),
        "runtime_seconds": data.get("runtime_seconds", data.get("runtime_s")),
        "return_code": data.get("return_code"),
        "error": data.get("error"),
    }
    run_succeeded = status in {"completed", "success"}
    return make_record(
        workspace,
        path,
        "run_status",
        summary,
        tags=tags_from_text(status, "" if run_succeeded else evidence),
        failure_mode="" if run_succeeded else failure_from_text(status, evidence),
        recommendation="audit_results" if run_succeeded else "inspect_run_logs",
        evidence=evidence,
        created_at=str(data.get("finished_at") or data.get("updated_at") or data.get("created_at") or ""),
    )


def record_metrics(path: Path, workspace: Path) -> Optional[Dict[str, Any]]:
    data = read_json(path)
    if not data:
        return None
    baseline = (data.get("baseline") or {}).get("value")
    intervention = (data.get("intervention") or {}).get("value")
    delta = (data.get("delta") or {}).get("absolute")
    status = str(data.get("status") or "unknown")
    success = data.get("success")
    summary = compact_text(
        f"Metrics for {path.parents[1].name}: status={status}, success={success}, "
        f"baseline={baseline}, intervention={intervention}, delta={delta}."
    )
    evidence = {
        "run_dir": path.parents[1].name if len(path.parents) > 1 else path.parent.name,
        "run_id": data.get("run_id"),
        "status": data.get("status"),
        "success": success,
        "baseline": data.get("baseline"),
        "intervention": data.get("intervention"),
        "delta": data.get("delta"),
        "runtime_seconds": data.get("runtime_seconds"),
        "notes": data.get("notes", []),
    }
    return make_record(
        workspace,
        path,
        "metrics",
        summary,
        tags=tags_from_text(status, success, evidence),
        failure_mode=failure_from_text(status, success, evidence),
        recommendation="promote_or_audit_success" if success else "archive_failure_pattern",
        evidence=evidence,
        created_at=str(data.get("created_at") or data.get("finished_at") or ""),
    )


def record_loop_status(path: Path, workspace: Path) -> Optional[Dict[str, Any]]:
    data = read_json(path)
    if not data:
        return None
    status = str(data.get("status") or "unknown")
    reason = str(data.get("reason") or "")
    summary = compact_text(
        f"Experiment loop {data.get('loop_id') or path.parent.name} ended with "
        f"status={status}: {reason or data.get('next_action', '')}"
    )
    evidence = {
        "loop_id": data.get("loop_id"),
        "plan_id": data.get("plan_id"),
        "status": data.get("status"),
        "reason": data.get("reason"),
        "next_action": data.get("next_action"),
        "repair_attempts_used_by_loop": data.get("repair_attempts_used_by_loop"),
        "audit_passed": data.get("audit_passed"),
        "experiment_valid": data.get("experiment_valid"),
        "steps": data.get("steps", [])[-5:],
    }
    loop_succeeded = status in {"completed", "completed_after_repair", "already_completed"}
    return make_record(
        workspace,
        path,
        "loop_status",
        summary,
        tags=tags_from_text(status, reason, "" if loop_succeeded else evidence),
        failure_mode="" if loop_succeeded else failure_from_text(status, reason, evidence),
        recommendation=str(data.get("next_action") or ""),
        evidence=evidence,
        created_at=str(data.get("finished_at") or data.get("updated_at") or data.get("started_at") or ""),
    )


def split_markdown_sections(text: str) -> List[str]:
    sections = []
    current = []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s and not s.startswith("# ")]


def records_from_markdown(path: Path, workspace: Path, memory_type: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections = split_markdown_sections(text)
    if not sections and text.strip():
        sections = [text.strip()]
    records = []
    for idx, section in enumerate(sections, 1):
        first = section.splitlines()[0].lstrip("# ").strip() if section.splitlines() else path.stem
        summary = compact_text(section, 700)
        failure_mode = failure_from_text(memory_type, section)
        evidence = {
            "title": first,
            "text": compact_text(section, 1500),
        }
        records.append(
            make_record(
                workspace,
                path,
                memory_type,
                summary,
                tags=tags_from_text(memory_type, section),
                failure_mode=failure_mode,
                recommendation="avoid_repeating_pattern" if failure_mode else "review_pattern",
                evidence=evidence,
                created_at=file_created_at(path),
                source_suffix=f"#section-{idx}",
            )
        )
    return records


def records_from_runtime_observations(path: Path, workspace: Path) -> List[Dict[str, Any]]:
    records = []
    for row in read_jsonl(path):
        line_no = row.pop("_line_no", None)
        success = bool(row.get("success", False))
        summary = compact_text(
            f"Runtime observation for plan {row.get('plan_id')}: "
            f"runtime={row.get('runtime_seconds')}s, delta={row.get('delta')}, success={success}."
        )
        records.append(
            make_record(
                workspace,
                path,
                "runtime_observation",
                summary,
                tags=tags_from_text("runtime", row, success),
                failure_mode="" if success else "negative_result",
                recommendation="reuse_runtime_estimate" if success else "avoid_or_refine_intervention",
                evidence=row,
                created_at=str(row.get("created_at") or row.get("observed_at") or file_created_at(path)),
                source_suffix=f":{line_no}" if line_no else "",
            )
        )
    return records


def collect_records(workspace: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    runs_dir = workspace / "experiment_runs"
    memory_dir = workspace / "experiment_memory"

    for path in sorted(runs_dir.glob("**/result_audit.json")):
        rec = record_result_audit(path, workspace)
        if rec:
            records.append(rec)
    for path in sorted(runs_dir.glob("**/run_status.json")):
        rec = record_run_status(path, workspace)
        if rec:
            records.append(rec)
    for path in sorted(runs_dir.glob("**/metrics.json")):
        rec = record_metrics(path, workspace)
        if rec:
            records.append(rec)
    for path in sorted(runs_dir.glob("**/loop_status.json")):
        rec = record_loop_status(path, workspace)
        if rec:
            records.append(rec)

    records.extend(records_from_markdown(memory_dir / "failure_patterns.md", workspace, "failure_pattern"))
    records.extend(records_from_markdown(memory_dir / "codegen_failure_patterns.md", workspace, "codegen_failure_pattern"))
    records.extend(records_from_runtime_observations(memory_dir / "runtime_observations.jsonl", workspace))

    records.sort(key=lambda r: str(r.get("created_at") or ""))
    return records


def write_index(workspace: Path, records: List[Dict[str, Any]]) -> Path:
    memory_dir = workspace / "experiment_memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    index_path = memory_dir / INDEX_NAME
    tmp_path = index_path.with_suffix(index_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    tmp_path.replace(index_path)
    return index_path


def load_index(workspace: Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(workspace / "experiment_memory" / INDEX_NAME))


def cmd_build(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    records = collect_records(workspace)
    index_path = write_index(workspace, records)
    print(f"Built memory index: {index_path}")
    print(f"Records: {len(records)}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    index_path = workspace / "experiment_memory" / INDEX_NAME
    records = load_index(workspace)
    limit = max(0, int(args.limit))
    for record in list(reversed(records))[:limit]:
        print(
            f"{record.get('created_at', '')} "
            f"{record.get('memory_type', '')} "
            f"{record.get('memory_id', '')}"
        )
        print(f"  source: {record.get('source_path', '')}")
        print(f"  summary: {record.get('summary', '')}")
        if record.get("failure_mode"):
            print(f"  failure_mode: {record.get('failure_mode')}")
        if record.get("recommendation"):
            print(f"  recommendation: {record.get('recommendation')}")
    if not records:
        if index_path.exists():
            print("Memory index is empty.")
        else:
            print("No memory index found. Run build first.")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    workspace = resolve_workspace(args.workspace)
    records = load_index(workspace)
    by_type = Counter(str(r.get("memory_type") or "unknown") for r in records)
    by_failure = Counter(str(r.get("failure_mode") or "none") for r in records)
    tag_counts = Counter(tag for r in records for tag in r.get("tags", []))
    print(f"Index: {workspace / 'experiment_memory' / INDEX_NAME}")
    print(f"Total records: {len(records)}")
    print("\nBy memory_type:")
    for key, count in sorted(by_type.items()):
        print(f"  {key}: {count}")
    print("\nBy failure_mode:")
    for key, count in sorted(by_failure.items()):
        print(f"  {key}: {count}")
    print("\nTop tags:")
    for key, count in tag_counts.most_common(10):
        print(f"  {key}: {count}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and inspect research memory index.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build memory_index.jsonl")
    p_build.add_argument("--workspace", default="workspace")
    p_build.set_defaults(func=cmd_build)

    p_list = sub.add_parser("list", help="List recent memory records")
    p_list.add_argument("--workspace", default="workspace")
    p_list.add_argument("--limit", type=int, default=10)
    p_list.set_defaults(func=cmd_list)

    p_stats = sub.add_parser("stats", help="Show memory index statistics")
    p_stats.add_argument("--workspace", default="workspace")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
