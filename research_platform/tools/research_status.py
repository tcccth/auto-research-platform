#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


WORKSPACE = Path.home() / "research_platform" / "workspace"
STATES = ["queued", "running", "completed", "failed"]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, help="Task id, e.g. task_0001")
    args = parser.parse_args()

    for state in STATES:
        task_dir = WORKSPACE / state / args.task_id
        status_path = task_dir / "status.json"
        result_path = task_dir / "result.json"

        if status_path.exists():
            print(f"Found task in: {state}")
            print(f"Task dir: {task_dir}")
            print("\nStatus:")
            print(json.dumps(load_json(status_path), ensure_ascii=False, indent=2))

            heartbeat_path = task_dir / "heartbeat.jsonl"
            if heartbeat_path.exists():
                print("\nHeartbeat:")
                with heartbeat_path.open("r", encoding="utf-8") as f:
                    for line in f.readlines()[-10:]:
                        print(line.rstrip())

            if result_path.exists():
                print("\nResult:")
                result = load_json(result_path)
                print(json.dumps(result, ensure_ascii=False, indent=2))

                stdout_log = result.get("stdout_log")
                stderr_log = result.get("stderr_log")

                if stdout_log or stderr_log:
                    print("\nResolved Logs:")
                    if stdout_log:
                        print(f"stdout_log: {task_dir / stdout_log}")
                    if stderr_log:
                        print(f"stderr_log: {task_dir / stderr_log}")

            return

    raise FileNotFoundError(f"Task not found: {args.task_id}")


if __name__ == "__main__":
    main()
