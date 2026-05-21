#!/usr/bin/env python3
"""
experiment_worker.py
实验 Worker - 分两个阶段工作：

  Phase 1 (dry-run):  accepted plan → run_manifest.json
                      解析并验证 plan 字段，估算 forward passes 和 runtime 风险。
                      不写实验代码，不执行实验。

  Phase 2 (run):      接收 code_worker 生成的 experiment.py → 执行 → 收集结果
                      要求 codegen_report 必须 all_pass 为 true，且通过 smoke_test

目录结构：
  workspace/experiment_runs/
  ├── dryrun_<plan_id>/
  └── run_<plan_id>/
      ├── run_manifest.json
      ├── codegen/
      │   └── codegen_report.json
      ├── code/
      │   ├── experiment.py
      │   ├── config.json
      │   └── metrics.json
      ├── run_status.json
      ├── stdout.log
      └── stderr.log
"""

import json
import re
import sys
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE = Path.home() / "research_platform" / "workspace"
ACCEPTED_DIR = WORKSPACE / "experiment_plans" / "accepted"
RUNS_DIR = WORKSPACE / "experiment_runs"

RISK_LOW = 1000
RISK_MEDIUM = 5000
RISK_HIGH = 20000

MODEL_PARAMS_M = {
    "qwen2.5-0.5b": 500, "distilbert-base": 66, "bert-base": 110,
    "gpt2": 117, "gpt2-medium": 345, "t5-small": 60, "t5-base": 220,
    "llama-3.2-1b": 1000, "qwen2.5-1.5b": 1500, "phi-2": 2700,
    "mistral-7b": 7000, "llama-3-8b": 8000, "qwen2.5-7b": 7000,
    "llama-3-70b": 70000,
}


def _lookup_model_size(model_str: str) -> Optional[int]:
    s = model_str.lower()
    for key, size in MODEL_PARAMS_M.items():
        if key in s:
            return size
    m = re.search(r"(\d+(?:\.\d+)?)\s*b", s)
    if m:
        return int(float(m.group(1)) * 1000)
    return None


def _estimate_forward_passes(plan: Dict) -> Dict[str, Any]:
    proto = plan.get("evaluation_protocol", {})
    n_conditions = len(proto.get("conditions", ["original"]))
    n_examples = proto.get("num_examples_per_condition", 100)
    intervention = plan.get("intervention", "")
    primitives = plan.get("intervention_primitives", [])
    selection = plan.get("selection_protocol") or {}
    candidate_sequences = selection.get("candidate_sequences") or []

    n_candidates = 1

    if candidate_sequences:
        n_candidates = len(candidate_sequences)
    elif "candidate" in intervention.lower() or "pool" in intervention.lower():
        m = re.search(r"(\d+)\s*(?:candidate|2-step|sequence)", intervention.lower())
        if m:
            n_candidates = int(m.group(1))
        elif len(primitives) > 2:
            n_candidates = max(1, len(primitives) // 2)

    primitive_names = [p.get("name", "").lower() for p in primitives]
    verification_multiplier = 2 if any("verification" in n or "verify" in n for n in primitive_names) else 1

    baseline_passes = n_examples * n_conditions
    candidate_passes = n_candidates * n_conditions * n_examples * verification_multiplier
    total_passes = baseline_passes + candidate_passes

    model_size_m = _lookup_model_size(plan.get("model", ""))
    if model_size_m is None:
        ms_per_pass = 50
    elif model_size_m < 200:
        ms_per_pass = 10
    elif model_size_m < 1000:
        ms_per_pass = 30
    elif model_size_m < 8000:
        ms_per_pass = 200
    else:
        ms_per_pass = 1000

    est_gpu = (total_passes * ms_per_pass) / 1000 / 60
    est_cpu = est_gpu * 8
    risk = (
        "low" if total_passes <= RISK_LOW else
        "medium" if total_passes <= RISK_MEDIUM else
        "high" if total_passes <= RISK_HIGH else
        "very_high"
    )

    return {
        "n_candidates": n_candidates,
        "n_conditions": n_conditions,
        "n_examples_per_cond": n_examples,
        "verification_multiplier": verification_multiplier,
        "baseline_passes": baseline_passes,
        "candidate_passes": candidate_passes,
        "total_forward_passes": total_passes,
        "model_size_m_params": model_size_m,
        "estimated_minutes_gpu": round(est_gpu, 1),
        "estimated_minutes_cpu": round(est_cpu, 1),
        "runtime_risk": risk,
    }


REQUIRED_PLAN_FIELDS = [
    "hypothesis", "minimal_task", "dataset", "model", "baseline",
    "intervention", "metric", "success_criterion", "failure_condition",
    "estimated_runtime_minutes", "sandbox_readiness",
]
REQUIRED_PRIMITIVE_FIELDS = ["name", "input", "output", "behavior"]
REQUIRED_PROTOCOL_FIELDS = ["conditions", "num_examples_per_condition", "aggregation"]


def _validate_plan(plan: Dict) -> Tuple[bool, List[str]]:
    issues = []
    for field in REQUIRED_PLAN_FIELDS:
        if not plan.get(field):
            issues.append(f"MISSING: plan.{field}")

    primitives = plan.get("intervention_primitives", [])
    intervention = plan.get("intervention", "")
    named = any(kw in intervention.lower()
                for kw in ["primitive", "operator", "controller", "sequence", "module", "policy"])
    if named and not primitives:
        issues.append("MISSING: intervention names components but intervention_primitives is empty")
    for i, p in enumerate(primitives):
        for f in REQUIRED_PRIMITIVE_FIELDS:
            if not p.get(f):
                issues.append(f"MISSING: intervention_primitives[{i}].{f}")

    selection_terms = ["select", "retain", "rank", "filter", "candidate", "non-retained"]
    if any(t in intervention.lower() for t in selection_terms):
        if not plan.get("selection_protocol"):
            issues.append("WARNING: intervention implies selection/retention but selection_protocol is absent")

    proto = plan.get("evaluation_protocol", {})
    if proto:
        for f in REQUIRED_PROTOCOL_FIELDS:
            if not proto.get(f):
                issues.append(f"MISSING: evaluation_protocol.{f}")
    else:
        issues.append("WARNING: evaluation_protocol absent (will use top-level fields)")

    readiness = plan.get("sandbox_readiness", "")
    if readiness not in ("ready", "needs_refinement", "not_ready"):
        issues.append(f"INVALID: sandbox_readiness='{readiness}'")

    blockers = [i for i in issues if i.startswith(("MISSING", "INVALID"))]
    return len(blockers) == 0, issues


def _build_run_manifest(plan_doc: Dict, passes_info: Dict, issues: List[str]) -> Dict:
    plan = plan_doc["plan"]
    proto = plan.get("evaluation_protocol", {})
    model_s = plan.get("model", "").lower()

    deps = ["transformers", "torch", "datasets", "numpy"]
    if "sentence" in model_s or "embedding" in plan.get("intervention", "").lower():
        deps.append("sentence-transformers")
    if "gsm8k" in plan.get("dataset", "").lower():
        deps.append("datasets")

    blockers = [i for i in issues if i.startswith(("MISSING", "INVALID"))]

    return {
        "manifest_version": "0.1",
        "plan_id": plan_doc["plan_id"],
        "source_idea_title": plan_doc.get("source_idea_title", ""),
        "hypothesis": (
            plan.get("hypothesis")
            or plan_doc.get("source_idea", {}).get("Short Hypothesis")
            or plan_doc.get("source_idea", {}).get("Abstract")
            or ""
        ),
        "minimal_task": plan.get("minimal_task", ""),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": plan.get("model", ""),
        "dataset": plan.get("dataset", ""),
        "baseline": plan.get("baseline", ""),
        "intervention": plan.get("intervention", ""),
        "metric": plan.get("metric", ""),
        "intervention_primitives": plan.get("intervention_primitives", []),
        "selection_protocol": plan.get("selection_protocol"),
        "evaluation_protocol": proto if proto else {
            "conditions": ["original"],
            "num_examples_per_condition": 100,
            "aggregation": "mean accuracy delta vs baseline",
        },
        "success_criterion": plan.get("success_criterion", ""),
        "failure_condition": plan.get("failure_condition", ""),
        "compute": {
            **passes_info,
            "plan_estimated_minutes": plan.get("estimated_runtime_minutes", "?"),
            "sandbox_readiness": plan.get("sandbox_readiness", "?"),
        },
        "dependencies": list(set(deps)),
        "validation_issues": issues,
        "blocking_issues": blockers,
        "ready_for_codegen": (
                not blockers and
                plan.get("sandbox_readiness") == "ready" and
                passes_info["runtime_risk"] in ("low", "medium")
        ),
    }


def _build_dryrun_report(plan_doc, manifest, valid, issues, passes_info):
    risk = passes_info["runtime_risk"]
    ready = manifest["ready_for_codegen"]
    verdict = (
        "Ready for code generation" if ready else
        "Needs review before codegen" if valid else
        "Plan has blocking issues"
    )
    return {
        "plan_id": plan_doc["plan_id"],
        "dryrun_at": datetime.now().isoformat(timespec="seconds"),
        "plan_valid": valid,
        "issues": issues,
        "forward_passes": passes_info["total_forward_passes"],
        "runtime_risk": risk,
        "estimated_gpu_minutes": passes_info["estimated_minutes_gpu"],
        "estimated_cpu_minutes": passes_info["estimated_minutes_cpu"],
        "ready_for_codegen": ready,
        "verdict": verdict,
        "next_step": (
            "Run code_worker to generate experiment.py" if ready else
            "Review validation issues before proceeding"
        ),
    }


# ==========================================
# Phase 1: Dry Run
# ==========================================

def run_dryrun(plan_doc: Dict, force: bool = False) -> Dict:
    plan_id = plan_doc["plan_id"]
    title = plan_doc.get("source_idea_title", "?")[:60]
    run_dir = RUNS_DIR / f"dryrun_{plan_id}"

    if run_dir.exists() and not force:
        print(f"  ⏭️  Already exists: {run_dir.name}")
        return json.loads((run_dir / "dryrun_report.json").read_text())

    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n🔍 Dry-run: {title}...")

    plan = plan_doc["plan"]
    valid, issues = _validate_plan(plan)

    blockers = [i for i in issues if i.startswith(("MISSING", "INVALID"))]
    warnings = [i for i in issues if i.startswith("WARNING")]

    print(f"   Validation: {'✅ OK' if valid else '❌ HAS ISSUES'}")
    for iss in issues:
        icon = "  ❌" if not iss.startswith("WARNING") else "  ⚠️ "
        print(f"{icon} {iss}")

    passes_info = _estimate_forward_passes(plan)
    print(
        f"   Forward passes: {passes_info['total_forward_passes']:,}  "
        f"risk={passes_info['runtime_risk']}  "
        f"~{passes_info['estimated_minutes_gpu']}min GPU / "
        f"~{passes_info['estimated_minutes_cpu']}min CPU"
    )

    manifest = _build_run_manifest(plan_doc, passes_info, issues)
    report = _build_dryrun_report(plan_doc, manifest, valid, issues, passes_info)

    (run_dir / "source_plan.json").write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "dryrun_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    icon = "✅" if report["ready_for_codegen"] else "⚠️ "
    print(f"   {icon} {report['verdict']}")
    print(f"   📁 {run_dir}")
    return report


def run_dryrun_for_accepted(top_n: int = 1, force: bool = False) -> List[Dict]:
    if not ACCEPTED_DIR.exists():
        print("⚠️  No accepted plans dir found.")
        return []

    plans = []
    # 【补丁 4】: 修改为按文件修改时间倒序排列，优先处理最新生成的 Plan
    for f in sorted(ACCEPTED_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            plans.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass

    if not plans:
        print("⚠️  No accepted plans. Run experiment_planner first.")
        return []

    print(f"📋 ExperimentWorker (dry-run): {len(plans)} accepted plans, processing top {top_n} newest.")
    reports = [run_dryrun(p, force=force) for p in plans[:top_n]]

    print(f"\n{'=' * 60}")
    ready = sum(1 for r in reports if r.get("ready_for_codegen"))
    print(f"Dry-run summary: {len(reports)} plans — {ready} ready for codegen")
    return reports


# ==========================================
# Phase 2: Run Experiment Code
# ==========================================

def run_experiment(run_dir_path: Path) -> Optional[Dict]:
    if not run_dir_path.exists():
        print(f"❌ Run dir not found: {run_dir_path}")
        return None

    print(f"\n🚀 Phase 2: Running experiment in: {run_dir_path.name}")

    # 1. 拦截检查: 必须存在无缺陷的 codegen 报告
    codegen_report_file = run_dir_path / "codegen" / "codegen_report.json"
    if not codegen_report_file.exists():
        print("❌ `codegen/codegen_report.json` not found. Please run code_worker first.")
        return None

    try:
        codegen_report = json.loads(codegen_report_file.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"❌ Failed to parse codegen_report.json: {e}")
        return None

    if not codegen_report.get("all_pass"):
        print("❌ codegen_report indicates `all_pass=false`. Fix generated code issues before executing.")
        return None

    # 【补丁 3】: Smoke Test 门控检查
    smoke = codegen_report.get("smoke_test_run")
    if smoke and not smoke.get("passed"):
        print("❌ smoke_test_run exists but failed. Refusing to run full experiment to prevent waste of compute.")
        return None
    if not smoke:
        print("⚠️  No smoke_test_run found in codegen_report. Consider running code_worker check --run-smoke first.")

    # 2. 核心文件检查
    code_dir = run_dir_path / "code"
    exp_script = code_dir / "experiment.py"
    config_file = code_dir / "config.json"

    if not exp_script.exists():
        print("❌ code/experiment.py not found.")
        return None
    if not config_file.exists():
        print("❌ code/config.json not found.")
        return None

    # 3. 准备执行上下文
    start_time = time.time()
    started_at = datetime.now().isoformat(timespec="seconds")

    stdout_path = run_dir_path / "stdout.log"
    stderr_path = run_dir_path / "stderr.log"
    metrics_path = code_dir / "metrics.json"

    # 清理老的 metrics 以免干扰
    if metrics_path.exists():
        metrics_path.unlink()

    # 【补丁 2】: 使用 sys.executable 代替系统 "python"
    print(f"   Executing: `{sys.executable} experiment.py --config config.json`")
    print(f"   Working directory: {code_dir}")

    timeout_sec = 90 * 60  # 【补丁 1】: 90分钟超时，防止进程卡死
    timed_out = False

    with stdout_path.open("w", encoding="utf-8") as out_f, \
            stderr_path.open("w", encoding="utf-8") as err_f:
        try:
            proc = subprocess.run(
                [sys.executable, "experiment.py", "--config", "config.json"],
                cwd=str(code_dir),
                stdout=out_f,
                stderr=err_f,
                text=True,
                timeout=timeout_sec
            )
            exit_code = proc.returncode
            status = "completed" if exit_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = None
            status = "timeout"

    end_time = time.time()
    finished_at = datetime.now().isoformat(timespec="seconds")
    runtime_sec = round(end_time - start_time, 2)

    # 4. 组装 Run Status
    run_status = {
        "run_id": run_dir_path.name,
        "started_at": started_at,
        "finished_at": finished_at,
        "exit_code": exit_code,
        "status": status,
        "runtime_seconds": runtime_sec,
        "metrics_path": "code/metrics.json" if metrics_path.exists() else None,
        "stdout_log": "stdout.log",
        "stderr_log": "stderr.log"
    }

    status_file = run_dir_path / "run_status.json"
    status_file.write_text(json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. 终端反馈
    if timed_out:
        print(f"   ⏳ Process TIMED OUT after {timeout_sec / 60} minutes!")
    else:
        icon = "✅" if exit_code == 0 else "❌"
        print(f"   {icon} Process exited with code {exit_code} in {runtime_sec}s.")

    print(f"   Status saved to {status_file.name}")

    if metrics_path.exists():
        print(f"   📊 Metrics generated: {metrics_path.name}")
    else:
        print(f"   ⚠️  Warning: No metrics.json found in code/")

    if status != "completed":
        print(f"   Check stderr.log for traceback details.")

    return run_status


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ExperimentWorker: dryrun and run execution")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_dry = subparsers.add_parser("dryrun", help="Validate plan → run_manifest")
    p_dry.add_argument("--top-n", type=int, default=1)
    p_dry.add_argument("--plan-id", type=str, default=None)
    p_dry.add_argument("--force", action="store_true")

    p_list = subparsers.add_parser("list", help="List dry-run results")

    p_run = subparsers.add_parser("run", help="Run generated experiment code")
    p_run.add_argument("--run-dir", type=str, help="Absolute path to the run directory")
    p_run.add_argument("--plan-id", type=str, help="Fuzzy plan ID to locate run directory")

    args = parser.parse_args()
    cmd = args.command

    if cmd == "dryrun":
        pid = getattr(args, "plan_id", None)
        if pid:
            # Fuzzy matching support
            f = ACCEPTED_DIR / f"{pid}.json"
            if not f.exists():
                candidates = list(ACCEPTED_DIR.glob(f"*{pid}*.json"))
                if candidates:
                    f = candidates[0]
                    print(f"🔍 Matched plan: {f.name}")
                else:
                    print(f"❌ Plan not found matching: {pid}")
                    sys.exit(1)

            run_dryrun(json.loads(f.read_text()), force=getattr(args, "force", False))
        else:
            run_dryrun_for_accepted(getattr(args, "top_n", 1), getattr(args, "force", False))

    elif cmd == "list":
        if not RUNS_DIR.exists():
            print("No dry-run results yet.")
        else:
            dirs = sorted(RUNS_DIR.glob("dryrun_*"))
            print(f"Dry-run results ({len(dirs)}):")
            for d in dirs:
                rf = d / "dryrun_report.json"
                if rf.exists():
                    r = json.loads(rf.read_text())
                    icon = "✅" if r.get("ready_for_codegen") else "⚠️ "
                    print(f"  {icon} {d.name}")
                    print(f"     passes={r.get('forward_passes', '?'):,}  "
                          f"risk={r.get('runtime_risk', '?')}  "
                          f"{r.get('verdict', '?')}")

    elif cmd == "run":
        run_dir = getattr(args, "run_dir", None)
        plan_id = getattr(args, "plan_id", None)

        if run_dir:
            run_path = Path(run_dir)
        elif plan_id:
            candidates = list(RUNS_DIR.glob(f"run_*{plan_id}*"))
            if candidates:
                run_path = candidates[0]
            else:
                print(f"❌ Could not locate run directory for plan ID: {plan_id}")
                sys.exit(1)
        else:
            print("❌ You must provide either --run-dir or --plan-id")
            sys.exit(1)

        run_experiment(run_path)