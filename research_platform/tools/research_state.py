#!/usr/bin/env python3
"""
research_state.py
全局研究状态读取器 - Hermes 通过它了解系统全局状态，而不是只看当前轮。

设计原则：只读，不写。写操作由各自的模块负责。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKSPACE    = Path.home() / "research_platform" / "workspace"
POOL_DIR     = WORKSPACE / "idea_pool"
STRATEGY_DIR = WORKSPACE / "strategy_memory"
REPORTS_DIR  = WORKSPACE / "strategic_reports"


class ResearchState:
    """
    提供系统全局状态的只读视图。
    Hermes 调用这个类来做调度决策，不直接读文件。
    """

    # ── 候选池状态 ────────────────────────────────────────────────────────────

    def candidate_count(self) -> int:
        return len(self._read_jsonl(POOL_DIR / "candidates.jsonl"))

    def selected_count(self) -> int:
        return len(self._read_jsonl(POOL_DIR / "selected.jsonl"))

    def reviewed_count(self) -> int:
        return len(self._read_jsonl(POOL_DIR / "reviewed.jsonl"))

    def rejected_count(self) -> int:
        return len(self._read_jsonl(POOL_DIR / "rejected.jsonl"))

    def exhausted_count(self) -> int:
        return len(self._read_jsonl(POOL_DIR / "exhausted.jsonl"))

    # ── 触发条件判断 ─────────────────────────────────────────────────────────

    def should_run_batch_review(self, threshold: int = 10) -> bool:
        """候选池达到阈值且存在未评审候选时，触发 batch review"""
        return self.candidate_count() >= threshold

    def has_selected_ideas(self) -> bool:
        """有已选中但尚未进入实验的 idea"""
        return self.selected_count() > 0

    def has_strategy_memory(self) -> bool:
        state_file = STRATEGY_DIR / "strategy_state.json"
        return state_file.exists()

    # ── 策略记忆读取 ──────────────────────────────────────────────────────────

    def latest_coverage_gaps(self) -> List[str]:
        f = STRATEGY_DIR / "coverage_gaps.md"
        if not f.exists():
            return []
        return [
            line.lstrip("- ").strip()
            for line in f.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("-")
        ]

    def latest_rejected_patterns(self) -> List[str]:
        f = STRATEGY_DIR / "rejected_patterns.md"
        if not f.exists():
            return []
        return [
            line.lstrip("- ").strip()
            for line in f.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("-")
        ]

    def latest_selected_themes(self) -> List[str]:
        f = STRATEGY_DIR / "selected_themes.md"
        if not f.exists():
            return []
        return [
            line.lstrip("- ").strip()
            for line in f.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("-")
        ]

    def strategy_state(self) -> Dict:
        f = STRATEGY_DIR / "strategy_state.json"
        if not f.exists():
            return {}
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return {}

    # ── 报告读取 ──────────────────────────────────────────────────────────────

    def latest_batch_report(self) -> Optional[Dict]:
        if not REPORTS_DIR.exists():
            return None
        reports = sorted(REPORTS_DIR.glob("batch_*.json"))
        if not reports:
            return None
        try:
            return json.loads(reports[-1].read_text(encoding="utf-8"))
        except Exception:
            return None

    def batch_review_count(self) -> int:
        if not REPORTS_DIR.exists():
            return 0
        return len(list(REPORTS_DIR.glob("batch_*.json")))

    # ── 综合摘要 ─────────────────────────────────────────────────────────────

    def summary(self) -> str:
        return (
            f"ResearchState | "
            f"candidates={self.candidate_count()} "
            f"selected={self.selected_count()} "
            f"reviewed={self.reviewed_count()} "
            f"rejected={self.rejected_count()} "
            f"exhausted={self.exhausted_count()} | "
            f"batch_reviews={self.batch_review_count()} "
            f"has_strategy={'yes' if self.has_strategy_memory() else 'no'}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_count":  self.candidate_count(),
            "selected_count":   self.selected_count(),
            "reviewed_count":   self.reviewed_count(),
            "rejected_count":   self.rejected_count(),
            "exhausted_count":  self.exhausted_count(),
            "batch_review_count": self.batch_review_count(),
            "has_strategy_memory": self.has_strategy_memory(),
            "coverage_gaps":    self.latest_coverage_gaps(),
            "rejected_patterns": self.latest_rejected_patterns(),
            "selected_themes":  self.latest_selected_themes(),
            "checked_at":       datetime.now().isoformat(timespec="seconds"),
        }

    # ── 工具方法 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict]:
        if not path.exists():
            return []
        entries = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except Exception:
                        pass
        return entries


if __name__ == "__main__":
    state = ResearchState()
    print(state.summary())
    gaps = state.latest_coverage_gaps()
    if gaps:
        print(f"\nCoverage gaps ({len(gaps)}):")
        for g in gaps:
            print(f"  • {g}")
