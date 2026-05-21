#!/usr/bin/env python3
"""
idea_pool.py
候选想法池 - 生成后的 idea 先进候选池等待批量评审，而不是立即决定命运。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

POOL_DIR = Path.home() / "research_platform" / "workspace" / "idea_pool"
DEFAULT_MIN_QUALITY = 0.4

def _idea_key(idea: Dict) -> str:
    title = idea.get("Title") or idea.get("Name") or idea.get("title") or idea.get("name") or ""
    return " ".join(str(title).lower().split())

class IdeaPool:
    def __init__(self, pool_dir: Optional[Path] = None):
        self.pool_dir = pool_dir or POOL_DIR
        self.pool_dir.mkdir(parents=True, exist_ok=True)

        self.candidates_file  = self.pool_dir / "candidates.jsonl"
        self.rejected_file    = self.pool_dir / "rejected.jsonl"
        self.selected_file    = self.pool_dir / "selected.jsonl"
        self.reviewed_file    = self.pool_dir / "reviewed.jsonl"
        self.exhausted_file   = self.pool_dir / "exhausted.jsonl"

    def _existing_keys(self) -> set:
        keys = set()
        for entry in (self.read_candidates() + self.read_selected() + 
                      self.read_reviewed() + self.read_rejected() + self.read_exhausted()):
            k = _idea_key(entry.get("idea", {}))
            if k: keys.add(k)
        return keys

    def add_candidate(self, idea: Dict, quality_score: float, session_id: str = "unknown", llm_reason: str = "") -> bool:
        key = _idea_key(idea)
        if key and key in self._existing_keys():
            print(f"⚠️ IdeaPool: Duplicate candidate detected '{key}', skipping.")
            return False

        entry = _make_entry(idea, quality_score, session_id, llm_reason)
        _append(self.candidates_file, entry)
        return True

    def add_rejected(self, idea: Dict, quality_score: float, session_id: str = "unknown", llm_reason: str = "") -> None:
        entry = _make_entry(idea, quality_score, session_id, llm_reason)
        _append(self.rejected_file, entry)

    def add_selected(self, idea_entry: Dict) -> None:
        idea_entry["selected_at"] = datetime.now().isoformat(timespec="seconds")
        _append(self.selected_file, idea_entry)

    def add_reviewed(self, idea_entry: Dict) -> None:
        idea_entry["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
        _append(self.reviewed_file, idea_entry)

    def archive_reviewed_batch(self, batch_id: str, selected_entries: List[Dict]) -> None:
        selected_ids = {e.get("idea", {}).get("Title", "") for e in selected_entries}
        unselected = [
            e for e in self.read_candidates()
            if e.get("idea", {}).get("Title", "") not in selected_ids
        ]
        for entry in unselected:
            entry["batch_id"]    = batch_id
            entry["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
            _append(self.reviewed_file, entry)
        self.candidates_file.write_text("", encoding="utf-8")
        print(f"📦 Archived {len(unselected)} ideas to reviewed. Candidates pool cleared.")

    def mark_exhausted(self, idea_entry: Dict) -> None:
        idea_entry["exhausted_at"] = datetime.now().isoformat(timespec="seconds")
        _append(self.exhausted_file, idea_entry)
        title = idea_entry.get("idea", {}).get("Title", "")
        remaining = [e for e in self.read_selected() if e.get("idea", {}).get("Title", "") != title]
        self.selected_file.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in remaining) + "\n",
            encoding="utf-8"
        )

    def read_candidates(self) -> List[Dict]: return _read_all(self.candidates_file)
    def read_selected(self) -> List[Dict]: return _read_all(self.selected_file)
    def read_rejected(self) -> List[Dict]: return _read_all(self.rejected_file)
    def read_reviewed(self) -> List[Dict]: return _read_all(self.reviewed_file)
    def read_exhausted(self) -> List[Dict]: return _read_all(self.exhausted_file)

    @property
    def candidate_count(self) -> int: return len(self.read_candidates())
    @property
    def selected_count(self) -> int: return len(self.read_selected())

    def summary(self) -> str:
        return (f"IdeaPool | candidates={self.candidate_count} selected={self.selected_count} "
                f"reviewed={len(self.read_reviewed())} rejected={len(self.read_rejected())}")

    def route_from_audit(self, idea: Dict, quality_score: float, recommendation: str, session_id: str = "unknown", llm_reason: str = "", min_quality: float = DEFAULT_MIN_QUALITY) -> str:
        if quality_score >= min_quality and recommendation == "continue":
            added = self.add_candidate(idea, quality_score, session_id, llm_reason)
            return "candidate" if added else "duplicate"
        else:
            self.add_rejected(idea, quality_score, session_id, llm_reason)
            return "rejected"

def _make_entry(idea: Dict, quality_score: float, session_id: str, llm_reason: str) -> Dict:
    return {"idea": idea, "quality_score": quality_score, "llm_reason": llm_reason, "session_id": session_id, "added_at": datetime.now().isoformat(timespec="seconds")}

def _append(path: Path, entry: Dict) -> None:
    with path.open("a", encoding="utf-8") as f: f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def _read_all(path: Path) -> List[Dict]:
    if not path.exists(): return []
    entries = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try: entries.append(json.loads(line))
                except: pass
    return entries

if __name__ == "__main__":
    pool = IdeaPool()
    print(pool.summary())