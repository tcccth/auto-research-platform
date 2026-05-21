#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


WORKSPACE = Path.home() / "research_platform" / "workspace"


def atomic_write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_ideas_json(path: Path) -> list:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []

def update_status(task_dir: Path, task_id: str, status: str, stage: str, message: str):
    data = {
        "task_id": task_id,
        "status": status,
        "stage": stage,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "message": message
    }
    atomic_write_json(task_dir / "status.json", data)


def append_heartbeat(task_dir: Path, stage: str, message: str):
    line = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "message": message
    }
    with (task_dir / "heartbeat.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def run_task(task_dir: Path):
    task = load_json(task_dir / "task.json")
    task_id = task["task_id"]

    running_dir = WORKSPACE / "running" / task_id
    completed_dir = WORKSPACE / "completed" / task_id
    failed_dir = WORKSPACE / "failed" / task_id

    if running_dir.exists():
        raise RuntimeError(f"Running dir already exists: {running_dir}")

    shutil.move(str(task_dir), str(running_dir))
    task_dir = running_dir

    try:
        update_status(task_dir, task_id, "running", "starting", "AI Scientist task is starting.")
        append_heartbeat(task_dir, "starting", "Task moved to running.")

        ai_root = Path(task["ai_scientist_root"]).expanduser().resolve()
        workshop_file = task["workshop_file"]
        model = task.get("model", "openai-compatible/qwen-plus")
        max_num_generations = str(task.get("max_num_generations", 1))
        num_reflections = str(task.get("num_reflections", 5))

        workshop_path = Path(workshop_file).expanduser()
        if not workshop_path.is_absolute():
            workshop_path = ai_root / workshop_file

        # ================= 记录运行前的历史 Idea 长度 =================
        expected_json = workshop_path.with_suffix(".json")
        old_ideas = load_ideas_json(expected_json)
        old_count = len(old_ideas)
        # ==========================================================

        cmd = [
            "conda", "run", "-n", "ai_scientist",
            "python", "-u", "ai_scientist/perform_ideation_temp_free.py",
            "--workshop-file", str(workshop_path),
            "--model", model,
            "--max-num-generations", max_num_generations,
            "--num-reflections", num_reflections
        ]

        append_heartbeat(task_dir, "command", " ".join(cmd))
        update_status(task_dir, task_id, "running", "ideation", "Running AI Scientist ideation.")

        log_path = task_dir / "stdout.log"
        err_path = task_dir / "stderr.log"

        env = os.environ.copy()

        with log_path.open("w", encoding="utf-8") as stdout, err_path.open("w", encoding="utf-8") as stderr:
            proc = subprocess.run(cmd, cwd=ai_root, env=env, stdout=stdout, stderr=stderr, text=True, timeout=1800)

        if proc.returncode != 0:
            update_status(task_dir, task_id, "failed", "ideation_failed", f"Command failed with code {proc.returncode}.")
            append_heartbeat(task_dir, "failed", f"Return code: {proc.returncode}")

            result = {"task_id": task_id, "status": "failed", "return_code": proc.returncode, "stdout_log": "stdout.log", "stderr_log": "stderr.log"}
            atomic_write_json(task_dir / "result.json", result)
            shutil.move(str(task_dir), str(failed_dir))
            return

        # 智能定位生成的 ideas JSON
        artifacts_dir = task_dir / "artifacts"
        artifacts_dir.mkdir(exist_ok=True)
        output_files = []
        
        if expected_json.exists():
            ideas_copy = artifacts_dir / expected_json.name
            shutil.copy2(expected_json, ideas_copy)
            output_files.append(f"artifacts/{expected_json.name}")
        else:
            candidates = list(workshop_path.parent.glob("*.json"))
            if candidates:
                latest_json = max(candidates, key=lambda p: p.stat().st_mtime)
                ideas_copy = artifacts_dir / latest_json.name
                shutil.copy2(latest_json, ideas_copy)
                output_files.append(f"artifacts/{latest_json.name}")
                expected_json = latest_json  # 更新引用

        # ================= 提取并保存本次新增的 Idea =================
        all_ideas = load_ideas_json(expected_json)
        new_ideas = all_ideas[old_count:] if len(all_ideas) >= old_count else all_ideas
        
        new_ideas_path = artifacts_dir / "new_ideas.json"
        new_ideas_path.write_text(json.dumps(new_ideas, ensure_ascii=False, indent=2), encoding="utf-8")
        # ==========================================================

        result = {
            "task_id": task_id,
            "status": "success",
            "objective": task.get("objective"),
            "output_files": output_files,
            "stdout_log": "stdout.log",
            "stderr_log": "stderr.log",
            "message": "AI Scientist ideation completed successfully.",
            "all_ideas_file": str(expected_json),
            "all_ideas_count": len(all_ideas),
            "new_ideas_file": "artifacts/new_ideas.json",
            "new_ideas_count": len(new_ideas),
            "new_ideas": new_ideas,
        }

        atomic_write_json(task_dir / "result.json", result)
        update_status(task_dir, task_id, "completed", "done", "Task completed successfully.")
        append_heartbeat(task_dir, "completed", "AI Scientist ideation completed.")

        shutil.move(str(task_dir), str(completed_dir))

    except Exception as e:
        if task_dir.exists():
            update_status(task_dir, task_id, "failed", "exception", str(e))
            atomic_write_json(task_dir / "result.json", {"task_id": task_id, "status": "failed", "error": str(e), "stdout_log": "stdout.log", "stderr_log": "stderr.log"})
            if not failed_dir.exists():
                shutil.move(str(task_dir), str(failed_dir))
        raise

def main():
    queued_root = WORKSPACE / "queued"
    tasks = sorted([p for p in queued_root.iterdir() if p.is_dir()])
    if not tasks:
        print("No queued tasks.")
        return
    for task_dir in tasks:
        print(f"Running task: {task_dir.name}")
        run_task(task_dir)

if __name__ == "__main__":
    main()