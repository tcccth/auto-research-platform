#!/usr/bin/env python3
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


WORKSPACE = Path.home() / "research_platform" / "workspace"


def atomic_write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Path to task.json")
    args = parser.parse_args()

    task_path = Path(args.task).expanduser().resolve()
    if not task_path.exists():
        raise FileNotFoundError(f"Task file not found: {task_path}")

    with task_path.open("r", encoding="utf-8") as f:
        task = json.load(f)

    task_id = task["task_id"]
    queued_dir = WORKSPACE / "queued" / task_id
    queued_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(task_path, queued_dir / "task.json")

    status = {
        "task_id": task_id,
        "status": "queued",
        "stage": "submitted",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "message": "Task submitted to queue."
    }
    atomic_write_json(queued_dir / "status.json", status)

    print(f"Submitted task: {task_id}")
    print(f"Queued at: {queued_dir}")


if __name__ == "__main__":
    main()
