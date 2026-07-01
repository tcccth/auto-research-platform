#!/usr/bin/env python3
"""
rag_eval.py

Evaluate whether memory retrieval (RAG) improves experiment loop outcomes.

This script is intentionally offline and artifact-only. It reads existing
workspace outputs:

  workspace/experiment_runs/run_*/loop_status.json
  workspace/experiment_runs/run_*/result_audit.json
  workspace/experiment_runs/run_*/codegen/codegen_report.json
  workspace/experiment_runs/run_*/code/metrics.json
  workspace/experiment_memory/retrieval_logs.jsonl

It writes:

  workspace/experiment_memory/rag_eval_report.json
  workspace/experiment_memory/rag_eval_report.md
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


RUNS_REL = Path("experiment_runs")
MEMORY_REL = Path("experiment_memory")
RETRIEVAL_LOG_NAME = "retrieval_logs.jsonl"
JSON_REPORT_NAME = "rag_eval_report.json"
MD_REPORT_NAME = "rag_eval_report.md"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def resolve_workspace(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                row["_line_no"] = line_no
                rows.append(row)
    return rows


def rate(numer: int, denom: int) -> Optional[float]:
    if denom <= 0:
        return None
    return round(numer / denom, 6)


def mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def compact_text(value: Any, limit: int = 300) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def normalize_failure(text: str) -> str:
    text = text.lower()
    text = re.sub(r"/[^\s]+", "<path>", text)
    text = re.sub(r"line \d+", "line <n>", text)
    text = re.sub(r"\d+\.\d+", "<num>", text)
    text = re.sub(r"\d+", "<num>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return compact_text(text, 220)


def infer_plan_id(run_dir: Path, loop_status: Optional[Dict[str, Any]], audit: Optional[Dict[str, Any]]) -> str:
    if loop_status and loop_status.get("plan_id"):
        return str(loop_status["plan_id"])
    if audit and audit.get("plan_id"):
        return str(audit["plan_id"])
    name = run_dir.name
    return name.replace("run_", "", 1) if name.startswith("run_") else name


def retrieval_hits_by_plan(workspace: Path) -> Dict[str, List[Dict[str, Any]]]:
    rows = read_jsonl(workspace / MEMORY_REL / RETRIEVAL_LOG_NAME)
    by_plan: Dict[str, List[Dict[str, Any]]] = {}
    plan_re = re.compile(r"(plan_\d{8}_\d{6}_[A-Za-z0-9_]+)")
    for row in rows:
        haystack = " ".join(str(row.get(k, "")) for k in ["source_path", "query", "caller"])
        matches = plan_re.findall(haystack)
        for plan_id in set(matches):
            by_plan.setdefault(plan_id, []).append(row)
    return by_plan


def is_memory_enabled(plan_id: str, codegen: Optional[Dict[str, Any]], retrieval_by_plan: Dict[str, List[Dict[str, Any]]]) -> bool:
    memory_cfg = (codegen or {}).get("memory") or {}
    if memory_cfg.get("enabled") is True:
        return True
    return bool(retrieval_by_plan.get(plan_id))


def memory_has_hit(plan_id: str, codegen: Optional[Dict[str, Any]], retrieval_by_plan: Dict[str, List[Dict[str, Any]]]) -> bool:
    memory_cfg = (codegen or {}).get("memory") or {}
    if memory_cfg.get("enabled") is True and memory_cfg.get("retrieved_records", 0):
        return True
    for row in retrieval_by_plan.get(plan_id, []):
        if row.get("returned"):
            return True
    return False


def e2e_success(loop_status: Optional[Dict[str, Any]], audit: Optional[Dict[str, Any]], metrics: Optional[Dict[str, Any]]) -> bool:
    audit_ok = bool(audit and audit.get("audit_passed") and audit.get("experiment_valid"))
    loop_ok = bool(loop_status and str(loop_status.get("status")) in {"completed", "completed_after_repair", "already_completed"})
    metrics_ok = bool(metrics and metrics.get("status") == "completed")
    return audit_ok and loop_ok and metrics_ok


def codegen_first_pass(codegen: Optional[Dict[str, Any]]) -> bool:
    if not codegen:
        return False
    smoke = codegen.get("smoke_test_run") or {}
    repairs = int(codegen.get("repair_attempts") or 0)
    if not (codegen.get("all_pass") and smoke.get("passed")):
        return False
    if repairs == 0:
        return True

    # Repairs after audit/runtime can update codegen_report, but they should not
    # retroactively turn a first-pass codegen+smoke success into a codegen miss.
    reason = str(codegen.get("last_repair_reason") or "").lower()
    if not reason:
        return False
    codegen_repair_terms = ["code check", "smoke", "codegen", "syntax", "config"]
    return not any(term in reason for term in codegen_repair_terms)


def repair_attempts(codegen: Optional[Dict[str, Any]], loop_status: Optional[Dict[str, Any]]) -> int:
    candidates = []
    if codegen and codegen.get("repair_attempts") is not None:
        candidates.append(int(codegen.get("repair_attempts") or 0))
    if loop_status and loop_status.get("repair_attempts_used_by_loop") is not None:
        candidates.append(int(loop_status.get("repair_attempts_used_by_loop") or 0))
    return max(candidates) if candidates else 0


def failure_signature(run: Dict[str, Any]) -> str:
    loop_status = run.get("loop_status") or {}
    audit = run.get("result_audit") or {}
    codegen = run.get("codegen_report") or {}
    smoke = codegen.get("smoke_test_run") or {}

    modes = []
    loop_state = str(loop_status.get("status") or "")
    if loop_state and loop_state not in {"completed", "completed_after_repair", "already_completed"}:
        modes.append(loop_state)
    if audit and not audit.get("audit_passed"):
        modes.append("audit_not_passed")
    if codegen and not codegen.get("all_pass"):
        modes.append("codegen_not_passed")
    if smoke and not smoke.get("passed", True):
        modes.append("smoke_test_failed")
    if codegen.get("last_repair_reason"):
        modes.append("repair_triggered")

    if modes:
        return "|".join(sorted(set(modes)))

    fallback = " ".join(str(v) for v in [
        loop_status.get("reason"),
        audit.get("verdict"),
        smoke.get("error"),
    ] if v)
    return normalize_failure(fallback)


def collect_runs(workspace: Path) -> List[Dict[str, Any]]:
    retrieval_by_plan = retrieval_hits_by_plan(workspace)
    runs_dir = workspace / RUNS_REL
    runs: List[Dict[str, Any]] = []
    if not runs_dir.exists():
        return runs

    for run_dir in sorted(runs_dir.glob("run_*")):
        if not run_dir.is_dir():
            continue
        loop_status = read_json(run_dir / "loop_status.json")
        audit = read_json(run_dir / "result_audit.json")
        codegen = read_json(run_dir / "codegen" / "codegen_report.json")
        metrics = read_json(run_dir / "code" / "metrics.json")
        plan_id = infer_plan_id(run_dir, loop_status, audit)
        attempts = repair_attempts(codegen, loop_status)
        success = e2e_success(loop_status, audit, metrics)
        memory_enabled = is_memory_enabled(plan_id, codegen, retrieval_by_plan)
        memory_hit = memory_has_hit(plan_id, codegen, retrieval_by_plan)

        run = {
            "run_dir": str(run_dir.relative_to(workspace)),
            "plan_id": plan_id,
            "memory_enabled": memory_enabled,
            "memory_hit": memory_hit,
            "e2e_success": success,
            "codegen_first_pass": codegen_first_pass(codegen),
            "repair_attempts": attempts,
            "repair_success": attempts > 0 and bool((codegen or {}).get("all_pass") or success),
            "loop_status": loop_status,
            "result_audit": audit,
            "codegen_report": codegen,
            "metrics": metrics,
            "failure_signature": "",
        }
        if not success or attempts > 0:
            run["failure_signature"] = failure_signature(run)
        runs.append(run)
    return runs


def summarize_group(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(runs)
    repaired = [r for r in runs if r["repair_attempts"] > 0]
    repair_successes = [r for r in repaired if r["repair_success"]]
    memory_runs = [r for r in runs if r["memory_enabled"]]
    memory_hits = [r for r in memory_runs if r["memory_hit"]]
    return {
        "run_count": total,
        "memory_hit_rate": rate(len(memory_hits), len(memory_runs)),
        "e2e_success_rate": rate(sum(1 for r in runs if r["e2e_success"]), total),
        "codegen_first_pass_rate": rate(sum(1 for r in runs if r["codegen_first_pass"]), total),
        "repair_success_rate": rate(len(repair_successes), len(repaired)),
        "average_repair_attempts": mean([float(r["repair_attempts"]) for r in repaired]),
        "repaired_run_count": len(repaired),
        "memory_enabled_run_count": len(memory_runs),
        "memory_hit_count": len(memory_hits),
    }


def repeated_failure_count(runs: List[Dict[str, Any]]) -> Tuple[int, List[Dict[str, Any]]]:
    signatures = [r["failure_signature"] for r in runs if r.get("failure_signature")]
    counts = Counter(signatures)
    repeated = [
        {"signature": sig, "count": count}
        for sig, count in counts.most_common()
        if sig and count > 1
    ]
    return sum(item["count"] - 1 for item in repeated), repeated


def build_report(workspace: Path) -> Dict[str, Any]:
    runs = collect_runs(workspace)
    with_memory = [r for r in runs if r["memory_enabled"]]
    without_memory = [r for r in runs if not r["memory_enabled"]]

    overall = summarize_group(runs)
    memory_summary = summarize_group(with_memory)
    no_memory_summary = summarize_group(without_memory)

    memory_e2e = memory_summary["e2e_success_rate"]
    no_memory_e2e = no_memory_summary["e2e_success_rate"]
    rag_gain = None
    if memory_e2e is not None and no_memory_e2e is not None:
        rag_gain = round(memory_e2e - no_memory_e2e, 6)

    repeated_count, repeated = repeated_failure_count(runs)

    public_runs = []
    for run in runs:
        public_runs.append({
            "run_dir": run["run_dir"],
            "plan_id": run["plan_id"],
            "memory_enabled": run["memory_enabled"],
            "memory_hit": run["memory_hit"],
            "e2e_success": run["e2e_success"],
            "codegen_first_pass": run["codegen_first_pass"],
            "repair_attempts": run["repair_attempts"],
            "repair_success": run["repair_success"],
            "failure_signature": run["failure_signature"],
        })

    return {
        "generated_at": now(),
        "workspace": str(workspace),
        "inputs": {
            "experiment_runs": str(workspace / RUNS_REL),
            "retrieval_logs": str(workspace / MEMORY_REL / RETRIEVAL_LOG_NAME),
        },
        "metrics": {
            "memory_hit_rate": overall["memory_hit_rate"],
            "e2e_success_rate": overall["e2e_success_rate"],
            "codegen_first_pass_rate": overall["codegen_first_pass_rate"],
            "repair_success_rate": overall["repair_success_rate"],
            "average_repair_attempts": overall["average_repair_attempts"],
            "repeated_failure_count": repeated_count,
            "rag_gain_on_e2e_success": rag_gain,
        },
        "groups": {
            "with_memory": memory_summary,
            "without_memory": no_memory_summary,
            "overall": overall,
        },
        "repeated_failures": repeated,
        "runs": public_runs,
        "notes": build_notes(with_memory, without_memory, rag_gain),
    }


def build_notes(with_memory: List[Dict[str, Any]], without_memory: List[Dict[str, Any]], rag_gain: Optional[float]) -> List[str]:
    notes = []
    if not with_memory:
        notes.append("No memory-enabled runs were found; RAG gain cannot be estimated from current artifacts.")
    if not without_memory:
        notes.append("No non-memory baseline runs were found; RAG gain cannot be estimated from current artifacts.")
    if rag_gain is None:
        notes.append("rag_gain_on_e2e_success is null until both memory and no-memory groups contain at least one run.")
    return notes


def write_json_report(path: Path, report: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def fmt_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_markdown_report(path: Path, report: Dict[str, Any]) -> None:
    metrics = report["metrics"]
    groups = report["groups"]
    lines = [
        "# RAG Evaluation Report",
        "",
        f"Generated at: `{report['generated_at']}`",
        f"Workspace: `{report['workspace']}`",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in [
        "memory_hit_rate",
        "e2e_success_rate",
        "codegen_first_pass_rate",
        "repair_success_rate",
        "average_repair_attempts",
        "repeated_failure_count",
        "rag_gain_on_e2e_success",
    ]:
        lines.append(f"| {key} | {fmt_metric(metrics.get(key))} |")

    lines.extend([
        "",
        "## Groups",
        "",
        "| Group | Runs | E2E Success | First Pass Codegen | Repair Success | Avg Repairs | Memory Hit |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for group_name in ["with_memory", "without_memory", "overall"]:
        group = groups[group_name]
        lines.append(
            f"| {group_name} | {group['run_count']} | "
            f"{fmt_metric(group['e2e_success_rate'])} | "
            f"{fmt_metric(group['codegen_first_pass_rate'])} | "
            f"{fmt_metric(group['repair_success_rate'])} | "
            f"{fmt_metric(group['average_repair_attempts'])} | "
            f"{fmt_metric(group['memory_hit_rate'])} |"
        )

    lines.extend(["", "## Runs", ""])
    if not report["runs"]:
        lines.append("No run artifacts found.")
    else:
        lines.extend([
            "| Run | Memory | Hit | E2E | First Pass | Repairs | Repair Success |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for run in report["runs"]:
            lines.append(
                f"| `{run['run_dir']}` | {run['memory_enabled']} | {run['memory_hit']} | "
                f"{run['e2e_success']} | {run['codegen_first_pass']} | "
                f"{run['repair_attempts']} | {run['repair_success']} |"
            )

    lines.extend(["", "## Repeated Failures", ""])
    if not report["repeated_failures"]:
        lines.append("No repeated failure signatures found.")
    else:
        for item in report["repeated_failures"]:
            lines.append(f"- `{item['signature']}`: {item['count']} occurrences")

    if report.get("notes"):
        lines.extend(["", "## Notes", ""])
        for note in report["notes"]:
            lines.append(f"- {note}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate memory retrieval impact from existing run artifacts.")
    parser.add_argument("--workspace", default="workspace", help="Workspace path, default: workspace")
    args = parser.parse_args()

    workspace = resolve_workspace(args.workspace)
    report = build_report(workspace)
    memory_dir = workspace / MEMORY_REL
    json_path = memory_dir / JSON_REPORT_NAME
    md_path = memory_dir / MD_REPORT_NAME
    write_json_report(json_path, report)
    write_markdown_report(md_path, report)

    print(f"Wrote JSON report: {json_path}")
    print(f"Wrote Markdown report: {md_path}")
    print(f"Runs evaluated: {len(report['runs'])}")
    print(f"rag_gain_on_e2e_success: {fmt_metric(report['metrics']['rag_gain_on_e2e_success'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
