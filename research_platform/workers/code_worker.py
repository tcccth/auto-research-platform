#!/usr/bin/env python3
"""
code_worker.py
Claude Code 的受控适配层。

职责：
  1. prepare  — 读 dryrun 产物，生成 run 目录和 claude_code_prompt.md
  2. check    — 验证 Claude Code 写的代码包是否符合契约
  3. repair   — 根据错误日志生成 repair_prompt 并调用 Claude Code 修复代码
  4. list     — 查看所有 run 目录状态

Claude Code 只能在 run_dir/code/ 里写文件。
code_worker 不运行正式实验，不修改平台主目录，不判断实验成败。
"""

import ast
import json
import os
import selectors
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

WORKSPACE = Path.home() / "research_platform" / "workspace"
RUNS_DIR = WORKSPACE / "experiment_runs"
TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    from memory_retriever import (
        build_query_from_plan,
        log_retrieval,
        retrieve_context,
    )
except Exception:
    build_query_from_plan = None
    log_retrieval = None
    retrieve_context = None

CLAUDE_CODE_CMD = os.environ.get("CLAUDE_CODE_CMD", "claude")
CLAUDE_CODE_ARGS = os.environ.get("CLAUDE_CODE_ARGS", "").split()

DEFAULT_POLICY = {
    "coding_agent": "claude_code",
    "workdir_policy": "run_dir_only",
    "allow_network": False,
    "allow_package_install": False,
    "allow_global_file_edit": False,
    "allow_model_download": False,
    "max_codegen_minutes": 20,
    "max_repair_attempts": 3,
}

REQUIRED_CODE_FILES = [
    "experiment.py",
    "config.json",
    "requirements.txt",
    "README.md",
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _tail(file_path: Path, lines: int = 150) -> str:
    """Read the last N lines from a text file."""
    if not file_path.exists():
        return ""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return "\n".join(text.splitlines()[-lines:])


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _resolve_existing_dir(raw: str, prefix: str = "") -> Path:
    p = Path(raw).expanduser()
    if p.exists():
        return p
    if RUNS_DIR.exists():
        candidates = list(RUNS_DIR.glob(f"{prefix}*{p.name}*"))
        if candidates:
            return candidates[0]
    return p


# ── Prompt generation ────────────────────────────────────────────────────────

def _build_prompt(manifest: Dict, policy: Dict, memory_context: str = "") -> str:
    """Translate run_manifest.json into a strict Claude Code task."""
    primitives_block = ""
    if manifest.get("intervention_primitives"):
        lines = []
        for p in manifest["intervention_primitives"]:
            lines.append(
                f"  - {p.get('name', '')}:\n"
                f"      input:    {p.get('input', '')}\n"
                f"      output:   {p.get('output', '')}\n"
                f"      behavior: {p.get('behavior', '')}"
            )
        primitives_block = "## Intervention Primitives\n" + "\n".join(lines)

    selection = manifest.get("selection_protocol") or {}
    selection_block = ""
    if selection:
        seqs = selection.get("candidate_sequences", [])
        selection_block = f"""## Selection Protocol
Candidate sequences:
{json.dumps(seqs, ensure_ascii=False, indent=2)}

Selection metric: {selection.get("selection_metric", "")}
Retention rule:   {selection.get("retention_rule", "")}
Comparison target: {selection.get("comparison_target", "")}
"""
    elif "candidate" in manifest.get("intervention", "").lower():
        selection_block = (
            "## Selection Protocol\n"
            "NOTE: No structured selection_protocol in manifest. Infer candidate pool and retention rule from the Intervention description above.\n"
            "Make the selection mechanism explicit in code: evaluate all candidates, pick the one with the highest persistence score.\n"
        )

    proto = manifest.get("evaluation_protocol", {})
    conditions = proto.get("conditions", ["original"])
    n_examples = proto.get("num_examples_per_condition", 100)
    aggregation = proto.get("aggregation", "")
    deps = manifest.get("dependencies", ["torch", "numpy"])
    memory_section = (
        f"\n## Retrieved Research Memory\n{memory_context}\n"
        "\nUse these records to avoid known implementation, smoke-test, metric-schema, and audit failures. Do not copy irrelevant experiment details.\n"
        if memory_context else ""
    )

    return f"""# Experiment Code Generation Task

## Hard Boundaries (MUST FOLLOW)
- Work ONLY in the current directory. Do NOT read or write files outside it.
- Do NOT install packages globally (`pip install` without `--target` is forbidden).
- Do NOT download pretrained models larger than 1 GB.
- Do NOT call external APIs or open network connections.
- Do NOT modify `run_manifest.json`, `source_plan.json`, or any file outside `code/`.
- Do NOT execute commands, tests, smoke tests, imports, training, or Python scripts. Only write the required files. The platform will run all checks afterward.
- Keep total expected runtime under {policy['max_codegen_minutes'] * 6} minutes on CPU.
{memory_section}

## Required Output Files
Create ALL of these files in the current directory:
- `experiment.py`    — main experiment script
- `config.json`      — all configurable parameters
- `requirements.txt` — exact package versions
- `README.md`        — how to run the experiment
- `smoke_test.py`    — quick sanity check (< 30s, no real data needed)

## Execution Contract
The experiment MUST be runnable with:
```bash
python experiment.py --config config.json
```

It MUST produce a `metrics.json` file with exactly this schema:
```json
{{
  "run_id": "<string>",
  "status": "completed",
  "baseline":      {{"metric_name": "<string>", "value": <float>}},
  "intervention":  {{"metric_name": "<string>", "value": <float>}},
  "delta":         {{"absolute": <float>, "relative_percent": <float>}},
  "success":       <bool>,
  "success_criterion": "<string>",
  "failure_condition": "<string>",
  "runtime_seconds": <float>,
  "notes": []
}}
```

## Experiment Specification

**Hypothesis:**
{manifest.get("hypothesis", "")}

**Task:**
{manifest.get("minimal_task", "")}

**Dataset:**
{manifest.get("dataset", "")}

**Model:**
{manifest.get("model", "")}

**Baseline:**
{manifest.get("baseline", "")}

**Intervention:**
{manifest.get("intervention", "")}

{primitives_block}

{selection_block}
## Evaluation Protocol
- Conditions: {conditions}
- Examples per condition: {n_examples}
- Aggregation: {aggregation}

**Success criterion:** {manifest.get("success_criterion", "")}
**Failure condition:** {manifest.get("failure_condition", "")}
**Primary metric:** {manifest.get("metric", "")}

## Dependencies
Use these packages only if needed:
{chr(10).join(f"- {d}" for d in deps)}

## Implementation Notes
1. Implement each intervention primitive as a Python function matching its name, input, output, and behavior exactly.
2. All evaluation must be paired: the same examples across all conditions.
3. Write progress to stdout so logs are informative.
4. Handle exceptions gracefully: catch errors, write `metrics.json` with status="error", exit(1).
5. Add a top-level timeout: if runtime exceeds 90 minutes, write metrics.json with status="error" and exit.
6. `smoke_test.py` must run end-to-end in under 30 seconds using tiny synthetic data.
7. `smoke_test.py` must execute at least one baseline training step and one intervention training step, including `backward()` and `optimizer.step()`, so autograd errors are caught before full execution.
8. Config access must be robust: use `.get()` defaults or validate config clearly at startup.

## run_manifest.json (do not modify, use as reference)
```json
{json.dumps(manifest, ensure_ascii=False, indent=2)}
```
"""


def _build_repair_prompt(
    reason: str,
    stderr_tail: str,
    stdout_tail: str,
    metrics_text: str = "",
    memory_context: str = "",
) -> str:
    memory_section = (
        f"\n## Retrieved Similar Repair Memory\n{memory_context}\n"
        "\nUse these records to avoid repeating previous repair mistakes and to preserve the platform metrics/audit contract.\n"
        if memory_context else ""
    )
    return f"""# Experiment Code Repair Task

The generated experiment package failed during validation or execution.

## Repair Reason
{reason}

## stderr.log tail
```text
{stderr_tail or "No stderr output available."}
```

## stdout.log tail
```text
{stdout_tail or "No stdout output available."}
```

## metrics.json
```json
{metrics_text or "{}"}
```
{memory_section}

## Hard Constraints
- Work ONLY in the current directory.
- Only modify files inside the current `code/` directory.
- Do NOT modify `run_manifest.json`, `source_plan.json`, or any file outside `code/`.
- Do NOT change the experiment objective.
- Do NOT change the metric definition.
- Do NOT run tests, training, imports, or Python scripts.
- Preserve the required `metrics.json` schema.
- Fix the concrete error shown above.
- If the error is caused by config/schema mismatch, make config access robust with `.get()` defaults and/or update `config.json`.
- If the error is caused by PyTorch autograd, fix the training loop rather than using `retain_graph=True` as a workaround.
- After repair, the platform will run `code_worker check --run-smoke` and `experiment_worker run`.
"""


def _retrieve_memory_context(query: str, top_k: int, caller: str, source_path: Path = None) -> str:
    if retrieve_context is None or log_retrieval is None:
        print("⚠️  Memory retrieval unavailable: tools/memory_retriever.py could not be imported.")
        return ""

    context, scored = retrieve_context(WORKSPACE, query, top_k)
    log_retrieval(
        WORKSPACE,
        caller,
        query,
        top_k,
        scored,
        source_path=str(source_path) if source_path else "",
    )
    print(f"🧠 Retrieved {len(scored)} memory records for {caller}.")
    return context


# ── Code package checks ──────────────────────────────────────────────────────

def _check_code_package(code_dir: Path) -> Tuple[bool, Dict]:
    checks = {}
    all_pass = True

    for fname in REQUIRED_CODE_FILES:
        exists = (code_dir / fname).exists()
        checks[f"file_{fname}"] = {"pass": exists, "note": "exists" if exists else "MISSING"}
        if not exists:
            all_pass = False

    exp_path = code_dir / "experiment.py"
    if exp_path.exists():
        try:
            ast.parse(exp_path.read_text(encoding="utf-8"))
            checks["py_compile"] = {"pass": True, "note": "syntax OK"}
        except SyntaxError as e:
            checks["py_compile"] = {"pass": False, "note": f"SyntaxError: {e}"}
            all_pass = False
    else:
        checks["py_compile"] = {"pass": False, "note": "experiment.py missing"}
        all_pass = False

    if exp_path.exists():
        src = exp_path.read_text(encoding="utf-8", errors="ignore")
        has_metrics = "metrics.json" in src
        checks["metrics_json_written"] = {
            "pass": has_metrics,
            "note": "metrics.json write found" if has_metrics else "metrics.json write NOT found in experiment.py",
        }
        if not has_metrics:
            all_pass = False

        has_config_arg = "--config" in src or "argparse" in src
        checks["config_arg"] = {
            "pass": has_config_arg,
            "note": "--config argument found" if has_config_arg else "--config argument NOT found",
        }
        if not has_config_arg:
            all_pass = False

    has_smoke = (code_dir / "smoke_test.py").exists()
    checks["smoke_test"] = {
        "pass": has_smoke,
        "note": "smoke_test.py exists" if has_smoke else "smoke_test.py missing",
    }

    cfg_path = code_dir / "config.json"
    if cfg_path.exists():
        try:
            json.loads(cfg_path.read_text(encoding="utf-8"))
            checks["config_json_valid"] = {"pass": True, "note": "valid JSON"}
        except Exception as e:
            checks["config_json_valid"] = {"pass": False, "note": f"Invalid JSON: {e}"}
            all_pass = False

    return all_pass, {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "code_dir": str(code_dir),
        "all_pass": all_pass,
        "checks": checks,
        "entrypoint": "python experiment.py --config config.json",
        "next_step": "Run experiment_worker run to execute the experiment" if all_pass else "Fix issues above before running",
    }


def _run_smoke_test(code_dir: Path) -> Dict:
    smoke_script = code_dir / "smoke_test.py"
    exp_script = code_dir / "experiment.py"

    if smoke_script.exists():
        cmd = [sys.executable, str(smoke_script)]
        label = "smoke_test.py"
    elif exp_script.exists():
        cmd = [sys.executable, str(exp_script), "--smoke-test"]
        label = "experiment.py --smoke-test"
    else:
        return {"passed": False, "error": "No smoke_test.py or experiment.py found"}

    print(f"  ▶️  Running {label} (timeout 60s)...")
    t0 = time.time()
    try:
        result = subprocess.run(cmd, cwd=str(code_dir), capture_output=True, text=True, timeout=60)
        elapsed = time.time() - t0
        ok = result.returncode == 0
        return {
            "passed": ok,
            "label": label,
            "runtime_s": round(elapsed, 2),
            "stdout": result.stdout[-500:],
            "stderr": result.stderr[-500:] if not ok else "",
            "error": result.stderr[-200:] if not ok else None,
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "label": label, "error": "Smoke test timed out (60s)"}
    except Exception as e:
        return {"passed": False, "label": label, "error": str(e)}


# ── Claude Code invocation ───────────────────────────────────────────────────

def _invoke_claude_code(prompt_path: Path, code_dir: Path, codegen_dir: Path, policy: Dict) -> bool:
    cmd = [CLAUDE_CODE_CMD] + CLAUDE_CODE_ARGS
    timeout_sec = policy.get("max_codegen_minutes", 10) * 60
    cmd_str = f"cat {prompt_path} | {' '.join(cmd)}"

    print("\n🤖 Invoking Claude Code...")
    print(f"   Command: {cmd_str}")
    print(f"   Working dir: {code_dir}")
    print(f"   Timeout: {policy.get('max_codegen_minutes', 10)} minutes")

    stdout_chunks = []
    stderr_chunks = []

    try:
        proc = subprocess.Popen(
            cmd_str,
            cwd=str(code_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            shell=True,
        )

        sel = selectors.DefaultSelector()
        if proc.stdout:
            sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
        if proc.stderr:
            sel.register(proc.stderr, selectors.EVENT_READ, "stderr")

        deadline = time.time() + timeout_sec
        while sel.get_map():
            if time.time() > deadline:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(cmd_str, timeout_sec)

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
        stdout_text = "".join(stdout_chunks)
        stderr_text = "".join(stderr_chunks)
        (codegen_dir / "claude_stdout.log").write_text(stdout_text, encoding="utf-8")
        (codegen_dir / "claude_stderr.log").write_text(stderr_text, encoding="utf-8")

        ok = return_code == 0
        print(f"   {'✅' if ok else '❌'} Claude Code exit code: {return_code}")
        return ok

    except subprocess.TimeoutExpired:
        print(f"   ❌ Claude Code timed out after {policy.get('max_codegen_minutes', 10)} minutes.")
        (codegen_dir / "claude_stdout.log").write_text("".join(stdout_chunks), encoding="utf-8")
        (codegen_dir / "claude_stderr.log").write_text("".join(stderr_chunks) + "\nTIMEOUT", encoding="utf-8")
        return False
    except Exception as e:
        print(f"   ❌ Claude Code invocation failed: {e}")
        return False


# ── Commands ─────────────────────────────────────────────────────────────────

def cmd_prepare(
    dryrun_dir: Path,
    invoke_claude: bool = False,
    use_memory: bool = False,
    memory_top_k: int = 5,
) -> Path:
    manifest_path = dryrun_dir / "run_manifest.json"
    if not manifest_path.exists():
        print(f"❌ run_manifest.json not found in {dryrun_dir}")
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads((dryrun_dir / "dryrun_report.json").read_text(encoding="utf-8"))
    plan_id = manifest["plan_id"]

    if not report.get("ready_for_codegen"):
        print(f"⚠️  Dryrun report says not ready for codegen: {report.get('verdict')}")
        sys.exit(1)

    run_dir = RUNS_DIR / f"run_{plan_id}"
    codegen_dir = run_dir / "codegen"
    code_dir = run_dir / "code"
    for d in [run_dir, codegen_dir, code_dir]:
        d.mkdir(parents=True, exist_ok=True)

    shutil.copy2(manifest_path, run_dir / "run_manifest.json")
    shutil.copy2(dryrun_dir / "source_plan.json", run_dir / "source_plan.json")

    policy = DEFAULT_POLICY.copy()
    source_plan_path = dryrun_dir / "source_plan.json"
    memory_context = ""
    if use_memory:
        if build_query_from_plan is None:
            print("⚠️  Memory retrieval unavailable: build_query_from_plan could not be imported.")
        else:
            query = build_query_from_plan(source_plan_path)
            memory_context = _retrieve_memory_context(
                query=query,
                top_k=memory_top_k,
                caller="code_worker_codegen",
                source_path=source_plan_path,
            )

    prompt = _build_prompt(manifest, policy, memory_context=memory_context)
    prompt_path = codegen_dir / "claude_code_prompt.md"
    prompt_path.write_text(prompt, encoding="utf-8")

    request = {
        "plan_id": plan_id,
        "run_dir": str(run_dir),
        "code_dir": str(code_dir),
        "prompt_file": str(prompt_path),
        "policy": policy,
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "invoke_cmd": f"{CLAUDE_CODE_CMD} {' '.join(CLAUDE_CODE_ARGS)}".strip(),
        "repair_attempts": 0,
        "memory": {
            "enabled": use_memory,
            "top_k": memory_top_k,
        },
    }
    (codegen_dir / "codegen_report.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ Run directory created: {run_dir}")
    print(f"   Prompt: {prompt_path}")
    print(f"   Code dir: {code_dir}")

    if invoke_claude:
        _invoke_claude_code(prompt_path, code_dir, codegen_dir, policy)
    else:
        print("\n📋 Manual mode:")
        print(f"   cd {code_dir}")
        print(f"   cat ../codegen/claude_code_prompt.md | {CLAUDE_CODE_CMD} {' '.join(CLAUDE_CODE_ARGS)}")
        print("\n   After code generation:")
        print(f"   python workers/code_worker.py check --run-dir {run_dir} --run-smoke")

    return run_dir


def cmd_check(run_dir: Path, run_smoke: bool = False) -> Dict:
    code_dir = run_dir / "code"
    if not code_dir.exists():
        print(f"❌ code/ directory not found: {code_dir}")
        sys.exit(1)

    print(f"🔍 Checking code package: {code_dir}")
    passed, report = _check_code_package(code_dir)

    for name, check in report["checks"].items():
        icon = "✅" if check["pass"] else "❌"
        print(f"  {icon} {name}: {check['note']}")

    if run_smoke and passed:
        smoke_result = _run_smoke_test(code_dir)
        report["smoke_test_run"] = smoke_result
        if smoke_result.get("passed"):
            print(f"\n  ✅ Smoke test passed ({smoke_result.get('runtime_s', 0):.1f}s)")
        else:
            print(f"\n  ❌ Smoke test failed: {str(smoke_result.get('error', ''))[:120]}")
            passed = False
            report["all_pass"] = False

    print(f"\n{'✅ PASSED' if passed else '❌ FAILED'} — {report['next_step']}")

    codegen_dir = run_dir / "codegen"
    codegen_dir.mkdir(exist_ok=True)
    report_path = codegen_dir / "codegen_report.json"

    old_data = _read_json(report_path, default={}) or {}
    old_data.update(report)
    report = old_data
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"💾 Report: {report_path}")
    return report


def cmd_repair(
    run_dir: Path,
    reason: str,
    invoke_claude: bool = True,
    use_memory: bool = False,
    memory_top_k: int = 5,
) -> Dict:
    """Generate repair prompt and optionally invoke Claude Code."""
    codegen_dir = run_dir / "codegen"
    code_dir = run_dir / "code"
    report_path = codegen_dir / "codegen_report.json"

    if not code_dir.exists():
        print(f"❌ code/ directory not found: {code_dir}")
        sys.exit(1)

    codegen_dir.mkdir(parents=True, exist_ok=True)
    report_data = _read_json(report_path, default={}) or {}
    policy = report_data.get("policy", DEFAULT_POLICY.copy())
    max_attempts = policy.get("max_repair_attempts", DEFAULT_POLICY["max_repair_attempts"])
    current_attempts = report_data.get("repair_attempts", 0)

    if current_attempts >= max_attempts:
        print(f"❌ Repair limit reached: {current_attempts}/{max_attempts}")
        sys.exit(1)

    stderr_tail = _tail(run_dir / "stderr.log", 160)
    stdout_tail = _tail(run_dir / "stdout.log", 80)
    metrics_path = code_dir / "metrics.json"
    metrics_text = metrics_path.read_text(encoding="utf-8", errors="ignore")[:3000] if metrics_path.exists() else ""

    memory_context = ""
    if use_memory:
        query = "\n".join([
            "repair codegen smoke runtime error previous fix",
            reason,
            stderr_tail,
            stdout_tail,
            metrics_text,
        ])
        memory_context = _retrieve_memory_context(
            query=query,
            top_k=memory_top_k,
            caller="code_worker_repair",
            source_path=run_dir,
        )

    prompt = _build_repair_prompt(
        reason,
        stderr_tail,
        stdout_tail,
        metrics_text,
        memory_context=memory_context,
    )
    attempt = current_attempts + 1
    prompt_path = codegen_dir / f"repair_prompt_{attempt}.md"
    prompt_path.write_text(prompt, encoding="utf-8")

    print(f"🔧 Repair attempt {attempt}/{max_attempts}")
    print(f"   Prompt: {prompt_path}")
    print(f"   Code dir: {code_dir}")

    success = False
    if invoke_claude:
        success = _invoke_claude_code(prompt_path, code_dir, codegen_dir, policy)
    else:
        print("📋 Manual repair:")
        print(f"   cd {code_dir}")
        print(f"   cat ../codegen/{prompt_path.name} | {CLAUDE_CODE_CMD} {' '.join(CLAUDE_CODE_ARGS)}")

    repaired_at = datetime.now().isoformat(timespec="seconds")
    repair_result = {
        "worker": "code_worker",
        "action": "repair",
        "status": "completed" if success else "failed_invocation",
        "repair_attempts": attempt,
        "max_repair_attempts": max_attempts,
        "reason": reason,
        "repair_prompt": str(prompt_path),
        "repaired_at": repaired_at,
        "next_step": "code_worker check --run-smoke",
        "memory": {
            "enabled": use_memory,
            "top_k": memory_top_k,
        },
    }

    report_data["repair_attempts"] = attempt
    report_data["last_repair_reason"] = reason
    report_data["last_repair_at"] = repaired_at
    report_data["last_repair_result"] = repair_result
    report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"💾 Repair report updated: {report_path}")
    print(f"➡️  Next step: {repair_result['next_step']}")
    return repair_result


def cmd_list() -> None:
    if not RUNS_DIR.exists():
        print("No experiment runs yet.")
        return

    dryruns = sorted(RUNS_DIR.glob("dryrun_*"))
    runs = sorted(RUNS_DIR.glob("run_*"))

    print(f"Dry-run dirs ({len(dryruns)}):")
    for d in dryruns:
        rf = d / "dryrun_report.json"
        if rf.exists():
            r = _read_json(rf, default={}) or {}
            icon = "✅" if r.get("ready_for_codegen") else "⚠️ "
            print(f"  {icon} {d.name} [{r.get('runtime_risk', '?')}] {r.get('verdict', '?')}")

    print(f"\nRun dirs ({len(runs)}):")
    for d in runs:
        cr = d / "codegen" / "codegen_report.json"
        if cr.exists():
            r = _read_json(cr, default={}) or {}
            icon = "✅" if r.get("all_pass") else "❌"
            rep_count = r.get("repair_attempts", 0)
            rep_str = f" (repairs: {rep_count})" if rep_count > 0 else ""
            print(f"  {icon} {d.name} checks={'passed' if r.get('all_pass') else 'FAILED'}{rep_str}")
        else:
            print(f"  ⏳ {d.name} (not yet checked)")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="code_worker — Claude Code adapter for experiment codegen")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Generate run dir and prompt from dryrun")
    p.add_argument("--dryrun-dir", required=True)
    p.add_argument("--invoke-claude", action="store_true")
    p.add_argument("--use-memory", action="store_true",
                   help="Inject retrieved memory into the codegen prompt")
    p.add_argument("--memory-top-k", type=int, default=5,
                   help="Number of memory records to retrieve when --use-memory is enabled")

    c = sub.add_parser("check", help="Validate generated code package")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--run-smoke", action="store_true")

    r = sub.add_parser("repair", help="Repair generated code using Claude Code")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--reason", required=True)
    r.add_argument("--no-invoke-claude", action="store_true", help="Only generate repair prompt")
    r.add_argument("--use-memory", action="store_true",
                   help="Inject retrieved memory into the repair prompt")
    r.add_argument("--memory-top-k", type=int, default=5,
                   help="Number of memory records to retrieve when --use-memory is enabled")

    sub.add_parser("list", help="List all run directories and status")

    args = parser.parse_args()

    if args.command == "prepare":
        dryrun_dir = _resolve_existing_dir(args.dryrun_dir, prefix="dryrun_")
        if not dryrun_dir.exists():
            print(f"❌ Dryrun directory not found: {args.dryrun_dir}")
            sys.exit(1)
        cmd_prepare(
            dryrun_dir,
            invoke_claude=args.invoke_claude,
            use_memory=getattr(args, "use_memory", False),
            memory_top_k=getattr(args, "memory_top_k", 5),
        )

    elif args.command == "check":
        run_dir = _resolve_existing_dir(args.run_dir, prefix="run_")
        if not run_dir.exists():
            print(f"❌ Run directory not found: {args.run_dir}")
            sys.exit(1)
        cmd_check(run_dir, run_smoke=args.run_smoke)

    elif args.command == "repair":
        run_dir = _resolve_existing_dir(args.run_dir, prefix="run_")
        if not run_dir.exists():
            print(f"❌ Run directory not found: {args.run_dir}")
            sys.exit(1)
        cmd_repair(
            run_dir,
            reason=args.reason,
            invoke_claude=not args.no_invoke_claude,
            use_memory=getattr(args, "use_memory", False),
            memory_top_k=getattr(args, "memory_top_k", 5),
        )

    elif args.command == "list":
        cmd_list()
