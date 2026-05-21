#!/usr/bin/env python3
"""
result_audit.py
实验结果审计与记忆沉淀

职责：
1. 校验 run_status.json 和 metrics.json 的合法性和一致性。
2. 重算 delta，防止指标作弊或计算错误。
3. 评估成功与否，生成最终的 result_audit.json。
4. 将观测结果写入 workspace/experiment_memory/。
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

WORKSPACE = Path.home() / "research_platform" / "workspace"
RUNS_DIR = WORKSPACE / "experiment_runs"
MEMORY_DIR = WORKSPACE / "experiment_memory"

def _append_jsonl(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")

def _append_md(path: Path, title: str, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if need_header:
            f.write(f"# {path.stem.replace('_', ' ').title()}\n\n")
        f.write(f"## {title}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"{content}\n\n")

def run_audit(run_dir_path: Path) -> Optional[Dict]:
    if not run_dir_path.exists():
        print(f"❌ Run dir not found: {run_dir_path}")
        return None

    print(f"\n🔬 Auditing experiment results for: {run_dir_path.name}")

    # 1. 加载所有相关文件
    files_to_load = {
        "status": run_dir_path / "run_status.json",
        "manifest": run_dir_path / "run_manifest.json",
        "codegen": run_dir_path / "codegen" / "codegen_report.json"
    }
    
    data = {}
    for name, path in files_to_load.items():
        if not path.exists():
            print(f"❌ Missing required file: {path.name}")
            return None
        data[name] = json.loads(path.read_text(encoding="utf-8"))

    metrics_path = run_dir_path / "code" / "metrics.json"
    if not metrics_path.exists():
        print("❌ Missing metrics.json in code directory.")
        return None
    data["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))

    # 2. 状态检查
    audit_passed = True
    reasons = []

    if data["status"].get("status") != "completed":
        audit_passed = False
        reasons.append("run_status is not 'completed'.")

    # 3. 度量数据合法性与重算
        # 3. 度量数据合法性与重算
    m = data["metrics"]

    if m.get("status") != "completed":
        audit_passed = False
        reasons.append(f"metrics.status is not 'completed': {m.get('status')}")

    baseline_obj = m.get("baseline") or {}
    intervention_obj = m.get("intervention") or {}
    delta_obj = m.get("delta") or {}

    baseline = baseline_obj.get("value")
    intervention = intervention_obj.get("value")
    claimed_delta = delta_obj.get("absolute")
    claimed_relative = delta_obj.get("relative_percent")
    claimed_success = bool(m.get("success", False))

    computed_delta = None
    computed_relative = None

    if baseline is None or intervention is None or claimed_delta is None:
        audit_passed = False
        reasons.append("Missing baseline.value, intervention.value, or delta.absolute in metrics.json.")
    else:
        computed_delta = intervention - baseline
        computed_relative = (computed_delta / baseline * 100.0) if baseline != 0 else 0.0

        if not math.isclose(computed_delta, claimed_delta, abs_tol=1e-5):
            audit_passed = False
            reasons.append(f"Delta mismatch: claimed {claimed_delta}, computed {computed_delta}")

        if claimed_relative is not None and not math.isclose(computed_relative, claimed_relative, abs_tol=1e-3):
            audit_passed = False
            reasons.append(
                f"Relative delta mismatch: claimed {claimed_relative}, computed {computed_relative}"
            )

    # MVP success rule:
    # For now use relative improvement >= 1.0%.
    # Later parse retention_ratio from structured secondary_metrics.
    recomputed_success = (
        computed_relative is not None and
        computed_relative >= 1.0
    )

    result_type = "positive" if recomputed_success else "negative"

    # 验证 declared success 是否与 computed success 一致
    if claimed_success != recomputed_success and audit_passed:
        reasons.append(f"Success mismatch: claimed {claimed_success}, recomputed {recomputed_success}")
        # 如果宣称和重算不一致，但数据没算错，我们以重算为准，实验仍然 valid。

    experiment_valid = audit_passed

    verdict = (
        f"Valid {result_type} result: intervention "
        f"{'outperformed' if recomputed_success else 'underperformed'} "
        f"baseline by {abs(computed_delta):.4f}."
    ) if experiment_valid else f"Invalid experiment. Issues: {'; '.join(reasons)}"

    next_action = "archive_result_and_write_failure_pattern" if not recomputed_success else "promote_to_successful_interventions"
    if not experiment_valid:
        next_action = "flag_for_human_review"

    # 4. 构建 Audit JSON
    audit_report = {
        "audit_id": f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "run_id": run_dir_path.name,
        "plan_id": data["manifest"].get("plan_id"),
        "audited_at": datetime.now().isoformat(timespec="seconds"),
        "audit_passed": audit_passed,
        "experiment_valid": experiment_valid,
        "claimed_success": claimed_success,
        "recomputed_success": recomputed_success,
        "computed_delta": round(computed_delta, 6) if computed_delta is not None else None,
        "computed_relative_percent": round(computed_relative, 4) if computed_relative is not None else None,
        "result": result_type,
        "verdict": verdict,
        "next_action": next_action
    }

    audit_file = run_dir_path / "result_audit.json"
    audit_file.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n📊 Audit Verdict: {verdict}")
    print(f"   Audit status: {'✅ PASSED' if audit_passed else '❌ FAILED'}")

    # 5. 写入实验记忆 (Experiment Memory)
    if experiment_valid:
        # Runtime Observations
        _append_jsonl(MEMORY_DIR / "runtime_observations.jsonl", {
            "plan_id": audit_report["plan_id"],
            "run_id": audit_report["run_id"],
            "runtime_seconds": data["status"].get("runtime_seconds"),
            "baseline_metric": baseline,
            "intervention_metric": intervention,
            "delta": round(computed_delta, 6),
            "success": recomputed_success
        })
        print(f"   💾 Saved to runtime_observations.jsonl")

        # Failure Patterns
        if not recomputed_success:
            content = (
                f"**Intervention:** {data['manifest'].get('intervention')}\n"
                f"**Hypothesis:** {data['manifest'].get('hypothesis')}\n"
                f"**Observation:** Baseline ({baseline:.4f}) -> Intervention ({intervention:.4f}). "
                f"Delta: {computed_delta:.4f}. The hypothesis did not yield empirical improvements on the target task."
            )
            _append_md(MEMORY_DIR / "failure_patterns.md", f"Failed Plan: {audit_report['plan_id']}", content)
            print(f"   💾 Saved to failure_patterns.md")

    # 记录 Codegen Failure Patterns (如果 codegen_report 存在警告或修复)
    if data["codegen"].get("repair_attempts", 0) > 0 or not data["codegen"].get("all_pass"):
        content = (
            f"**Plan ID:** {audit_report['plan_id']}\n"
            f"**Issues encountered during codegen:**\n"
            f"```json\n{json.dumps(data['codegen'].get('validation_issues', []), indent=2)}\n```\n"
            f"*Requires strict schema enforcement in config.json and execution paths in experiment.py.*"
        )
        _append_md(MEMORY_DIR / "codegen_failure_patterns.md", f"Codegen Issues in {audit_report['plan_id']}", content)
        print(f"   💾 Logged codegen issues to codegen_failure_patterns.md")

    return audit_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment Result Auditor")
    parser.add_argument("--run-dir", type=str, help="Absolute path to the run directory")
    parser.add_argument("--plan-id", type=str, help="Fuzzy plan ID to locate run directory")
    args = parser.parse_args()

    run_path = None
    if getattr(args, "run_dir", None):
        run_path = Path(args.run_dir)
    elif getattr(args, "plan_id", None):
        candidates = list(RUNS_DIR.glob(f"run_*{args.plan_id}*"))
        if candidates:
            run_path = candidates[0]
        else:
            print(f"❌ Could not locate run directory for plan ID: {args.plan_id}")
            sys.exit(1)
    else:
        print("❌ You must provide either --run-dir or --plan-id")
        sys.exit(1)

    run_audit(run_path)