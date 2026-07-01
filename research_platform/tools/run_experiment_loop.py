#!/usr/bin/env python3
"""
tools/run_experiment_loop.py

MVP-2 experiment loop orchestrator.

Features:
- Workspace-aware resume by default.
- Optional --clean-run to delete current dryrun/run outputs and start fresh.
- Bounded repair loop.
- Stops on provider/API failures such as rate limit/auth errors.
- Skips reusable stages:
  dryrun -> codegen/check -> run -> audit
- Writes loop_status.json for Hermes or a higher-level orchestrator.

Expected project layout:
  research_platform/
    tools/run_experiment_loop.py
    workers/experiment_worker.py
    workers/code_worker.py
    workers/result_audit.py
    workspace/
"""

import argparse
import json
import selectors
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
WORKERS_DIR = ROOT / "workers"
WORKSPACE = ROOT / "workspace"
RUNS_DIR = WORKSPACE / "experiment_runs"

EXPERIMENT_WORKER = WORKERS_DIR / "experiment_worker.py"
CODE_WORKER = WORKERS_DIR / "code_worker.py"
RESULT_AUDIT = WORKERS_DIR / "result_audit.py"


PROVIDER_ERROR_PATTERNS = [
    "rate limit exceeded",
    "accessdenied",
    "failed to authenticate",
    "authentication",
    "invalid api key",
    "api error: 401",
    "api error: 403",
    "unauthorized",
    "forbidden",
    "quota",
    "insufficient balance",
    "billing",
    "too many requests",
    "timeout",
    "timed out",
    "connection error",
    "network error",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def find_existing_dir(prefix: str, plan_id: str) -> Optional[Path]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    exact = RUNS_DIR / f"{prefix}{plan_id}"
    if exact.exists():
        return exact
    matches = sorted(RUNS_DIR.glob(f"{prefix}*{plan_id}*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def expected_dirs(plan_id: str) -> Tuple[Path, Path]:
    dry = find_existing_dir("dryrun_", plan_id)
    run = find_existing_dir("run_", plan_id)
    if dry and run:
        return dry, run
    if dry and not run:
        full = dry.name.replace("dryrun_", "")
        return dry, RUNS_DIR / f"run_{full}"
    if run and not dry:
        full = run.name.replace("run_", "")
        return RUNS_DIR / f"dryrun_{full}", run
    full = plan_id if plan_id.startswith("plan_") else f"plan_{plan_id}"
    return RUNS_DIR / f"dryrun_{full}", RUNS_DIR / f"run_{full}"


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def tail_text(path: Path, max_chars: int = 5000) -> str:
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    return text[-max_chars:]


def classify_provider_error(text: str) -> bool:
    s = (text or "").lower()
    return any(p in s for p in PROVIDER_ERROR_PATTERNS)


def command_text(cmd: List[str]) -> str:
    return " ".join(cmd)


def run_cmd(label: str, cmd: List[str], cwd: Path = ROOT, timeout: Optional[int] = None) -> Dict[str, Any]:
    print(f"\n▶️  {label}")
    print(f"   {command_text(cmd)}")
    t0 = time.time()
    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        sel = selectors.DefaultSelector()
        if proc.stdout:
            sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
        if proc.stderr:
            sel.register(proc.stderr, selectors.EVENT_READ, "stderr")

        deadline = time.time() + timeout if timeout is not None else None
        while sel.get_map():
            if deadline is not None and time.time() > deadline:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(cmd, timeout)

            for key, _ in sel.select(timeout=0.2):
                line = key.fileobj.readline()
                if not line:
                    sel.unregister(key.fileobj)
                    continue

                if key.data == "stdout":
                    stdout_chunks.append(line)
                    print(line, end="", flush=True)
                else:
                    stderr_chunks.append(line)
                    print(line, end="", file=sys.stderr, flush=True)

        return_code = proc.wait()
        elapsed = round(time.time() - t0, 2)
        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)
        ok = return_code == 0
        print(f"   {'✅' if ok else '❌'} {label} exit={return_code} runtime={elapsed}s")
        return {
            "label": label,
            "cmd": cmd,
            "exit_code": return_code,
            "ok": ok,
            "runtime_seconds": elapsed,
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
            "provider_error": (not ok) and classify_provider_error(stdout + "\n" + stderr),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as e:
        elapsed = round(time.time() - t0, 2)
        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)
        print(f"   ❌ {label} timed out after {elapsed}s")
        return {
            "label": label,
            "cmd": cmd,
            "exit_code": None,
            "ok": False,
            "runtime_seconds": elapsed,
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
            "provider_error": True,
            "timed_out": True,
        }


def dryrun_ready(dryrun_dir: Path) -> bool:
    report = read_json(dryrun_dir / "dryrun_report.json")
    manifest = read_json(dryrun_dir / "run_manifest.json")
    return bool(report and manifest and report.get("ready_for_codegen"))


def code_files_exist(run_dir: Path) -> bool:
    code_dir = run_dir / "code"
    required = ["experiment.py", "config.json", "requirements.txt", "README.md", "smoke_test.py"]
    return all((code_dir / f).exists() for f in required)


def codegen_report(run_dir: Path) -> Optional[Dict[str, Any]]:
    return read_json(run_dir / "codegen" / "codegen_report.json")


def smoke_passed(run_dir: Path) -> bool:
    report = codegen_report(run_dir)
    if not report:
        return False
    smoke = report.get("smoke_test_run") or {}
    return bool(report.get("all_pass") and smoke.get("passed"))


def run_completed(run_dir: Path) -> bool:
    status = read_json(run_dir / "run_status.json")
    metrics = read_json(run_dir / "code" / "metrics.json")
    return bool(status and metrics and status.get("status") == "completed" and metrics.get("status") == "completed")


def audit_completed(run_dir: Path) -> bool:
    audit = read_json(run_dir / "result_audit.json")
    return bool(audit and audit.get("audit_passed") and audit.get("experiment_valid"))


def repair_attempts_used(run_dir: Path) -> int:
    report = codegen_report(run_dir) or {}
    return int(report.get("repair_attempts", 0) or 0)


def extract_run_status(run_dir: Path) -> str:
    status = read_json(run_dir / "run_status.json")
    return str(status.get("status", "unknown")) if status else "unknown"


def extract_metrics_status(run_dir: Path) -> str:
    metrics = read_json(run_dir / "code" / "metrics.json")
    return str(metrics.get("status", "unknown")) if metrics else "unknown"


def summarize_failure(run_dir: Path) -> str:
    status = read_json(run_dir / "run_status.json") or {}
    metrics = read_json(run_dir / "code" / "metrics.json") or {}
    stderr_tail = tail_text(run_dir / "stderr.log", 2500)
    smoke_error = ""
    report = codegen_report(run_dir) or {}
    if report.get("smoke_test_run"):
        smoke_error = str(report["smoke_test_run"].get("error") or "")

    parts = [
        f"run_status={status.get('status', 'unknown')}",
        f"metrics_status={metrics.get('status', 'unknown')}",
    ]
    if metrics.get("notes"):
        parts.append("metrics_notes=" + "; ".join(map(str, metrics.get("notes", [])[-3:])))
    if smoke_error:
        parts.append("smoke_error=" + smoke_error[:500])
    if stderr_tail:
        parts.append("stderr_tail=" + stderr_tail[-1200:])
    return "\n".join(parts)


def append_step(loop_status: Dict[str, Any], step: str, action: str, reason: str = "", result: Optional[Dict[str, Any]] = None) -> None:
    item = {"step": step, "action": action, "reason": reason, "at": now()}
    if result is not None:
        item.update({
            "exit_code": result.get("exit_code"),
            "runtime_seconds": result.get("runtime_seconds"),
            "provider_error": result.get("provider_error"),
            "timed_out": result.get("timed_out"),
        })
    loop_status.setdefault("steps", []).append(item)


def save_loop_status(run_dir: Path, loop_status: Dict[str, Any]) -> None:
    loop_status["updated_at"] = now()
    write_json(run_dir / "loop_status.json", loop_status)
    print(f"\n💾 loop_status saved: {run_dir / 'loop_status.json'}")


def stop_with_status(run_dir: Path, loop_status: Dict[str, Any], status: str, reason: str, next_action: str, exit_code: int) -> int:
    loop_status["status"] = status
    loop_status["reason"] = reason
    loop_status["next_action"] = next_action
    loop_status["finished_at"] = now()
    save_loop_status(run_dir, loop_status)
    print(f"\n{status}: {reason}")
    print(f"next_action: {next_action}")
    return exit_code


def ensure_result_audit_exists() -> Optional[Path]:
    if RESULT_AUDIT.exists():
        return RESULT_AUDIT
    alt = ROOT / "tools" / "result_audit.py"
    if alt.exists():
        return alt
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="MVP-2 resumable experiment loop with bounded repair.")
    parser.add_argument("--plan-id", required=True, help="Fuzzy plan ID, e.g. 145852 or full plan_...")
    parser.add_argument("--max-repairs", type=int, default=2, help="Maximum successful repair attempts.")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing workspace state. Default true.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume decisions, but do not delete files.")
    parser.add_argument("--clean-run", action="store_true", help="Delete existing dryrun/run dirs for this plan before starting.")
    parser.add_argument("--force-dryrun", action="store_true")
    parser.add_argument("--force-codegen", action="store_true")
    parser.add_argument("--force-check", action="store_true")
    parser.add_argument("--force-run", action="store_true")
    parser.add_argument("--force-audit", action="store_true")
    parser.add_argument("--codegen-timeout", type=int, default=900, help="Seconds to allow code_worker prepare.")
    parser.add_argument("--repair-timeout", type=int, default=900, help="Seconds to allow code_worker repair.")
    args = parser.parse_args()

    plan_id = args.plan_id.strip()
    resume = not args.no_resume
    dryrun_dir, run_dir = expected_dirs(plan_id)

    if args.clean_run:
        existing_dry = find_existing_dir("dryrun_", plan_id)
        existing_run = find_existing_dir("run_", plan_id)
        if existing_dry:
            print(f"🧹 Removing {existing_dry}")
            shutil.rmtree(existing_dry)
        if existing_run:
            print(f"🧹 Removing {existing_run}")
            shutil.rmtree(existing_run)
        dryrun_dir, run_dir = expected_dirs(plan_id)

    loop_status: Dict[str, Any] = {
        "loop_id": f"loop_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "plan_id": plan_id,
        "root": str(ROOT),
        "dryrun_dir": str(dryrun_dir),
        "run_dir": str(run_dir),
        "resume_mode": resume,
        "max_repairs": args.max_repairs,
        "started_at": now(),
        "steps": [],
    }

    current_run = find_existing_dir("run_", plan_id)
    if current_run:
        run_dir = current_run
        loop_status["run_dir"] = str(run_dir)
        if resume and audit_completed(run_dir) and not args.force_audit:
            append_step(loop_status, "audit", "skipped", "existing result_audit.json is valid")
            return stop_with_status(run_dir, loop_status, "already_completed", "existing result_audit.json is valid", "nothing_to_do", 0)

    # Dryrun.
    dryrun_dir = find_existing_dir("dryrun_", plan_id) or dryrun_dir
    if resume and dryrun_ready(dryrun_dir) and not args.force_dryrun:
        append_step(loop_status, "dryrun", "skipped", "existing dryrun ready")
    else:
        result = run_cmd(
            "experiment_worker dryrun",
            [sys.executable, str(EXPERIMENT_WORKER), "dryrun", "--plan-id", plan_id, "--force"],
            cwd=ROOT,
        )
        append_step(loop_status, "dryrun", "executed", result=result)
        if not result["ok"]:
            run_dir.mkdir(parents=True, exist_ok=True)
            return stop_with_status(run_dir, loop_status, "dryrun_failed", "experiment_worker dryrun failed", "inspect accepted plan", 2)

        dryrun_dir = find_existing_dir("dryrun_", plan_id) or dryrun_dir
        if not dryrun_ready(dryrun_dir):
            run_dir.mkdir(parents=True, exist_ok=True)
            return stop_with_status(run_dir, loop_status, "dryrun_not_ready", "dryrun did not produce ready_for_codegen=true", "inspect dryrun_report.json", 2)

    loop_status["dryrun_dir"] = str(dryrun_dir)
    full_plan = dryrun_dir.name.replace("dryrun_", "")
    run_dir = find_existing_dir("run_", full_plan) or RUNS_DIR / f"run_{full_plan}"
    loop_status["run_dir"] = str(run_dir)

    # Codegen/check.
    if resume and smoke_passed(run_dir) and not args.force_codegen and not args.force_check:
        append_step(loop_status, "codegen_check", "skipped", "existing codegen_report all_pass and smoke passed")
    else:
        if not (resume and code_files_exist(run_dir) and not args.force_codegen):
            result = run_cmd(
                "code_worker prepare/codegen",
                [sys.executable, str(CODE_WORKER), "prepare", "--dryrun-dir", str(dryrun_dir), "--invoke-claude"],
                cwd=ROOT,
                timeout=args.codegen_timeout,
            )
            append_step(loop_status, "codegen", "executed", result=result)
            if result["provider_error"]:
                return stop_with_status(run_dir, loop_status, "provider_error", "Claude Code/API provider failed during codegen", "retry_later", 75)
            if not result["ok"]:
                return stop_with_status(run_dir, loop_status, "codegen_failed", "code_worker prepare failed", "inspect codegen logs", 3)

        check_result = run_cmd(
            "code_worker check/smoke",
            [sys.executable, str(CODE_WORKER), "check", "--run-dir", str(run_dir), "--run-smoke"],
            cwd=ROOT,
        )
        append_step(loop_status, "check_smoke", "executed", result=check_result)
        if check_result["provider_error"]:
            return stop_with_status(run_dir, loop_status, "provider_error", "provider/API error appeared during check/smoke", "retry_later", 75)

    repairs_done_by_loop = 0

    while True:
        if not smoke_passed(run_dir):
            if repairs_done_by_loop >= args.max_repairs:
                return stop_with_status(run_dir, loop_status, "repair_limit_reached", "check/smoke still failed after max repairs", "human_review", 4)

            reason = "code check or smoke test failed\n" + summarize_failure(run_dir)
            repair_result = run_cmd(
                "code_worker repair after check/smoke failure",
                [sys.executable, str(CODE_WORKER), "repair", "--run-dir", str(run_dir), "--reason", reason],
                cwd=ROOT,
                timeout=args.repair_timeout,
            )
            append_step(loop_status, "repair", "executed", "check/smoke failure", repair_result)
            if repair_result["provider_error"]:
                return stop_with_status(run_dir, loop_status, "provider_error", "Claude Code/API provider failed during repair", "retry_later", 75)
            if not repair_result["ok"]:
                return stop_with_status(run_dir, loop_status, "repair_invocation_failed", "code_worker repair command failed", "inspect codegen_report.json", 5)

            repairs_done_by_loop += 1

            check_result = run_cmd(
                "code_worker check/smoke",
                [sys.executable, str(CODE_WORKER), "check", "--run-dir", str(run_dir), "--run-smoke"],
                cwd=ROOT,
            )
            append_step(loop_status, "check_smoke", "executed_after_repair", result=check_result)
            if check_result["provider_error"]:
                return stop_with_status(run_dir, loop_status, "provider_error", "provider/API error appeared during check/smoke after repair", "retry_later", 75)
            continue

        if resume and run_completed(run_dir) and not args.force_run:
            append_step(loop_status, "run", "skipped", "existing run_status and metrics completed")
            break

        run_result = run_cmd(
            "experiment_worker run",
            [sys.executable, str(EXPERIMENT_WORKER), "run", "--run-dir", str(run_dir)],
            cwd=ROOT,
        )
        append_step(loop_status, "run", "executed", result=run_result)

        if run_completed(run_dir):
            break

        if repairs_done_by_loop >= args.max_repairs:
            return stop_with_status(run_dir, loop_status, "repair_limit_reached", "formal experiment still failed after max repairs", "human_review", 4)

        reason = "runtime error during experiment_worker run\n" + summarize_failure(run_dir)
        repair_result = run_cmd(
            "code_worker repair after run failure",
            [sys.executable, str(CODE_WORKER), "repair", "--run-dir", str(run_dir), "--reason", reason],
            cwd=ROOT,
            timeout=args.repair_timeout,
        )
        append_step(loop_status, "repair", "executed", "run failure", repair_result)
        if repair_result["provider_error"]:
            return stop_with_status(run_dir, loop_status, "provider_error", "Claude Code/API provider failed during repair after run failure", "retry_later", 75)
        if not repair_result["ok"]:
            return stop_with_status(run_dir, loop_status, "repair_invocation_failed", "code_worker repair command failed after run failure", "inspect codegen_report.json", 5)

        repairs_done_by_loop += 1

        check_result = run_cmd(
            "code_worker check/smoke",
            [sys.executable, str(CODE_WORKER), "check", "--run-dir", str(run_dir), "--run-smoke"],
            cwd=ROOT,
        )
        append_step(loop_status, "check_smoke", "executed_after_repair", result=check_result)

    # Audit.
    audit_script = ensure_result_audit_exists()
    if audit_script is None:
        return stop_with_status(run_dir, loop_status, "audit_script_missing", "could not find workers/result_audit.py or tools/result_audit.py", "copy result_audit.py into workers/ or tools/", 6)

    if resume and audit_completed(run_dir) and not args.force_audit:
        append_step(loop_status, "audit", "skipped", "existing result_audit.json is valid")
    else:
        audit_result = run_cmd(
            "result_audit",
            [sys.executable, str(audit_script), "--run-dir", str(run_dir)],
            cwd=ROOT,
        )
        append_step(loop_status, "audit", "executed", result=audit_result)
        if not audit_result["ok"]:
            return stop_with_status(run_dir, loop_status, "audit_failed", "result_audit command failed", "inspect result_audit.py and run directory", 6)

    audit = read_json(run_dir / "result_audit.json") or {}
    if not audit.get("audit_passed"):
        return stop_with_status(run_dir, loop_status, "audit_not_passed", "result_audit.json does not have audit_passed=true", "human_review", 6)

    loop_status["repair_attempts_used_by_loop"] = repairs_done_by_loop
    loop_status["final_result"] = audit.get("result")
    loop_status["audit_passed"] = audit.get("audit_passed")
    loop_status["experiment_valid"] = audit.get("experiment_valid")

    final_status = "completed_after_repair" if repairs_done_by_loop > 0 else "completed"
    return stop_with_status(run_dir, loop_status, final_status, "loop completed successfully", "archive_or_schedule_next_plan", 0)


if __name__ == "__main__":
    raise SystemExit(main())
