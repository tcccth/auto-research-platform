#!/usr/bin/env python3
import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from openai import OpenAI

try:
    sys.path.append(str(Path(__file__).parent))
    from idea_pool import IdeaPool
except ImportError:
    IdeaPool = None

try:
    sys.path.append(str(Path(__file__).parent))
    from idea_vault import IdeaVault
except ImportError:
    IdeaVault = None

WORKSPACE = Path.home() / "research_platform" / "workspace"
STATES =["completed", "failed", "running", "queued"]

@dataclass
class AuditReport:
    task_id: str
    task_state: str
    audit_status: str
    has_result_json: bool
    has_stdout_log: bool
    has_stderr_log: bool
    result_status: str
    output_files_exist: bool
    output_files: List[str]
    ideas_count: int
    ideas_quality_score: float
    error_patterns: List[str]
    warning_patterns: List[str]
    openalex_used: bool
    qwen_used: bool
    recommendation: str
    reason: str
    created_at: str

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f: return json.load(f)

def save_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)

def find_task_dir(task_id: str) -> Tuple[Optional[str], Optional[Path]]:
    for state in STATES:
        task_dir = WORKSPACE / state / task_id
        if task_dir.exists(): return state, task_dir
    return None, None

def read_text(path: Path) -> str:
    if not path.exists(): return ""
    return path.read_text(encoding="utf-8", errors="ignore")

def detect_errors(stdout: str, stderr: str) -> Tuple[List[str], List[str]]:
    text = f"{stdout}\n{stderr}".lower()
    errors, warnings = [], []
    patterns = {"traceback":["traceback"], "import_error": ["modulenotfounderror", "importerror"], "api_error":["api error", "invalid_api_key"], "rate_limit": ["429", "rate limit"], "timeout": ["timeout"]}
    for name, keys in patterns.items():
        if any(k in text for k in keys): errors.append(name)
    warning_patterns = {"openalex_fallback":["openalex fallback"], "retry": ["retry", "backing off"], "warning": ["warning"]}
    for name, keys in warning_patterns.items():
        if any(k in text for k in keys): warnings.append(name)
    return sorted(set(errors)), sorted(set(warnings))

def find_ideas_file(result_data: Dict[str, Any], task_dir: Path) -> Optional[Path]:
    artifacts_dir = task_dir / "artifacts"
    if artifacts_dir.exists():
        candidates = list(artifacts_dir.glob("*.json"))
        if candidates: return candidates[0]
    for p in result_data.get("output_files",[]):
        path = Path(p).expanduser()
        if not path.is_absolute(): path = task_dir / path
        if path.exists() and path.suffix == ".json": return path
    return None

def normalize_ideas(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list): return[x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("ideas"), list): return [x for x in data["ideas"] if isinstance(x, dict)]
        values = list(data.values())
        if values and all(isinstance(v, dict) for v in values): return values
    return []

def idea_text(idea: Dict[str, Any]) -> str:
    parts = []
    for key in["Name", "Title", "title", "name", "Description", "description", "Experiment"]:
        if idea.get(key) is not None: parts.append(str(idea.get(key)))
    return " ".join(parts)

def llm_score_ideas(ideas: List[Dict[str, Any]], workshop_text: str, task_id: str) -> Tuple[float, str]:
    if not ideas: return 0.0, "No ideas provided."
    client = OpenAI(api_key=os.environ.get("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", timeout=60.0)
    
    past_context = ""
    vault = IdeaVault() if IdeaVault else None
    if vault:
        past_ideas = vault.retrieve_similar_ideas(idea_text(ideas[0]), top_k=2)
        if past_ideas:
            past_context = "\n🚫 AVOID DUPLICATING THESE PAST IDEAS:\n"
            for i, p in enumerate(past_ideas, 1):
                past_context += f"{i}. {p.get('Title', 'Untitled')}\n"

    new_ideas_text = ""
    for i, idea in enumerate(ideas, 1):
        new_ideas_text += f"\n{i}. {idea.get('Title', 'Untitled')}\n   {str(idea.get('Abstract', ''))[:300]}...\n"

    prompt = f"""You are a harsh academic reviewer. Rate these research ideas.
📋 RESEARCH GOAL:
{workshop_text[:3000]}
{past_context}
✨ NEW IDEAS TO EVALUATE:
{new_ideas_text}
Rate on scale 0-1 based on Alignment, Novelty, and Feasibility.
Output ONLY a JSON object: {{"average_score": 0.85, "review_reason": "..."}}"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini", 
            messages=[{"role": "system", "content": "Output valid JSON only."}, {"role": "user", "content": prompt}],
            temperature=0.1, response_format={"type": "json_object"}
        )
        res = json.loads(response.choices[0].message.content)
        score = float(res.get("average_score", 0.0))
        if score >= 0.5 and vault: vault.add_ideas(ideas, session_id=task_id)
        return score, res.get("review_reason", "")
    except Exception as e:
        return 0.33, f"LLM Error. Error: {e}"

def audit_task(task_id: str, workshop_file: str = "", save: bool = False) -> AuditReport:
    task_state, task_dir = find_task_dir(task_id)
    if task_dir is None: return AuditReport(task_id, "missing", "failed", False, False, False, "missing", False, [], 0, 0.0,[],[], False, False, "halt", "Task dir not found.", datetime.now().isoformat())

    task_json_path = task_dir / "task.json"
    attempt_number = load_json(task_json_path).get("attempt_number", 0) if task_json_path.exists() else 0
    result_data = load_json(task_dir / "result.json") if (task_dir / "result.json").exists() else {}
    stdout, stderr = read_text(task_dir / "stdout.log"), read_text(task_dir / "stderr.log")

    output_files_exist = bool(result_data.get("output_files"))
    errors, warnings = detect_errors(stdout, stderr)
    ideas_count, quality, llm_reason, ideas = 0, 0.0, "", []

    # ================= 核心补丁：只读取并审计 new_ideas =================
    if isinstance(result_data.get("new_ideas"), list) and result_data.get("new_ideas"):
        ideas = normalize_ideas(result_data["new_ideas"])
    elif result_data.get("new_ideas_file"):
        p = Path(result_data["new_ideas_file"]).expanduser()
        if not p.is_absolute(): p = task_dir / p
        if p.exists(): ideas = normalize_ideas(load_json(p))
    else:
        # Fallback 到旧逻辑
        ideas_file = find_ideas_file(result_data, task_dir)
        if ideas_file is not None:
            try: ideas = normalize_ideas(load_json(ideas_file))
            except Exception: pass

    ideas_count = len(ideas)
    # ===================================================================

    if ideas_count > 0:
        try:
            workshop_text = Path(workshop_file).read_text(encoding="utf-8") if workshop_file and Path(workshop_file).exists() else ""
            quality, llm_reason = llm_score_ideas(ideas, workshop_text, task_id)
        except Exception as e:
            errors.append("ideas_parse_error")

    if task_state == "failed":
        audit_status, recommendation = "failed", "retry" if any(e in errors for e in ["import_error", "api_error", "timeout", "runtime_error"]) else "halt"
        reason = f"Task failed. Errors: {errors}"
    elif task_state == "completed" and result_data.get("status") == "success":
        if "traceback" in errors or "import_error" in errors:
            audit_status, recommendation, reason = "failed", "retry", "Hidden errors found."
        elif ideas_count == 0:
            audit_status, recommendation, reason = "warning", "retry", "No NEW ideas generated in this round."
        else:
            audit_status = "passed" if quality >= 0.6 else ("warning" if quality >= 0.4 else "failed")
            recommendation = "continue" if quality >= 0.4 else "retry"
            reason = f"[LLM Review: {quality}] {llm_reason}"
    else:
        audit_status, recommendation, reason = "failed", "retry", "Abnormal state."

    if recommendation == "retry" and attempt_number >= 3:
        recommendation, reason = "halt", f"Max retries (3) exceeded."

    # ---- 更新 IdeaPool，支持去重 ----
    if IdeaPool is not None and ideas:
        try:
            pool = IdeaPool()
            routed_counts = {"candidate": 0, "rejected": 0, "duplicate": 0}
            for idea in ideas:
                routed = pool.route_from_audit(
                    idea=idea, quality_score=quality, recommendation=recommendation,
                    session_id=task_id, llm_reason=llm_reason, min_quality=0.6,
                )
                routed_counts[routed] = routed_counts.get(routed, 0) + 1
            print(f"IdeaPool updated: candidate={routed_counts.get('candidate', 0)}, rejected={routed_counts.get('rejected', 0)}, duplicate={routed_counts.get('duplicate', 0)} | {pool.summary()}")
        except Exception as e:
            print(f"Warning: failed to update IdeaPool: {e}")

    report = AuditReport(task_id, task_state or "unknown", audit_status, bool(result_data), True, True, str(result_data.get("status", "")), output_files_exist, result_data.get("output_files",[]), ideas_count, quality, errors, warnings, "openalex" in stdout.lower(), "qwen-plus" in stdout.lower(), recommendation, reason, datetime.now().isoformat(timespec="seconds"))
    if save and task_state in {"completed", "failed"}: save_json(task_dir / "audit.json", asdict(report))
    return report

def print_report(r: AuditReport) -> None:
    print(f"\n{'='*72}\nAudit Report: {r.task_id}\n{'='*72}")
    print(f"Audit status: {r.audit_status} | Quality: {r.ideas_quality_score} | Rec: {r.recommendation} | NEW Ideas: {r.ideas_count}")
    print(f"Reason: {r.reason}\n{'='*72}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=str)
    parser.add_argument("--workshop-file", type=str, default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--save-audit", action="store_true")
    args = parser.parse_args()
    
    if args.task_id: print_report(audit_task(args.task_id, args.workshop_file, args.save_audit))
    elif args.all:
        for state in["completed", "failed"]:
            root = WORKSPACE / state
            if root.exists():
                for p in root.iterdir():
                    if p.is_dir(): print_report(audit_task(p.name, args.workshop_file, args.save_audit))