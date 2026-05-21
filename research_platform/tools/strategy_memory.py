#!/usr/bin/env python3
"""
strategy_memory.py
战略记忆管理器 - 从 batch review 报告中提取信息，写入结构化记忆文件。
perform_ideation 读这些文件来调整生成策略。

文件结构：
  workspace/strategy_memory/
  ├── coverage_gaps.md      ← 还没被探索的研究方向
  ├── selected_themes.md    ← 已被选中的方向（避免重复）
  ├── rejected_patterns.md  ← 应该避免的方向
  └── strategy_state.json   ← 机器可读的完整状态
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

WORKSPACE    = Path.home() / "research_platform" / "workspace"
STRATEGY_DIR = WORKSPACE / "strategy_memory"


def update_from_batch_report(report: Dict) -> None:
    """
    从一次 batch review 报告中提取战略信息并更新记忆文件。
    由 batch_reviewer.py 在每次 review 结束时调用。
    """
    STRATEGY_DIR.mkdir(parents=True, exist_ok=True)

    review        = report.get("review", {})
    coverage_gaps = review.get("coverage_gaps", [])
    rankings      = review.get("rankings", [])
    selected_idx  = set(review.get("selected_indices", []))
    rejected_idx  = set(review.get("rejected_indices", []))
    candidates    = report.get("_candidates_snapshot", [])  # 需要 batch_reviewer 传入

    # ── 1. coverage_gaps.md：追加新的未覆盖方向 ──────────────────────────────
    _update_list_file(
        path       = STRATEGY_DIR / "coverage_gaps.md",
        header     = "# Coverage Gaps\n（batch reviewer 发现的未覆盖研究方向，优先探索）\n",
        new_items  = coverage_gaps,
        session_id = report.get("session_id", "unknown"),
    )

    # ── 2. selected_themes.md：追加本次被选中的主题 ─────────────────────────
    selected_titles = [
        r["title"] for r in rankings if r.get("idea_index") in selected_idx
    ]
    _update_list_file(
        path       = STRATEGY_DIR / "selected_themes.md",
        header     = "# Selected Themes\n（已被选中进入实验的方向，不要重复生成）\n",
        new_items  = selected_titles,
        session_id = report.get("session_id", "unknown"),
    )

    # ── 3. rejected_patterns.md：追加本次被拒绝的方向 ────────────────────────
    rejected_titles = [
        r["title"] for r in rankings if r.get("idea_index") in rejected_idx
    ]
    # 加上 precheck 里的 high-risk 候选
    compact = report.get("compact_memory", {})
    for s in compact.get("candidate_screening", []):
        if s.get("duplicate_risk") == "high":
            warn = s.get("novelty_warning", "")
            if warn and warn not in rejected_titles:
                rejected_titles.append(warn)

    _update_list_file(
        path       = STRATEGY_DIR / "rejected_patterns.md",
        header     = "# Rejected Patterns\n（已拒绝或高重复风险的方向，避免继续采样）\n",
        new_items  = rejected_titles,
        session_id = report.get("session_id", "unknown"),
    )

    # ── 4. strategy_state.json：完整机器可读状态 ─────────────────────────────
    _update_state_json(report, coverage_gaps, selected_titles, rejected_titles)

    print(f"✅ Strategy memory updated from {report.get('session_id', 'unknown')}")
    print(f"   coverage_gaps={len(coverage_gaps)}  "
          f"selected_themes={len(selected_titles)}  "
          f"rejected_patterns={len(rejected_titles)}")


def build_strategy_prompt_injection(max_gaps: int = 5,
                                    max_selected: int = 5,
                                    max_rejected: int = 8) -> str:
    """
    生成注入 perform_ideation 的策略提示文本。
    如果没有任何记忆，返回空字符串。
    """
    gaps     = _read_list_file(STRATEGY_DIR / "coverage_gaps.md",     max_gaps)
    selected = _read_list_file(STRATEGY_DIR / "selected_themes.md",   max_selected)
    rejected = _read_list_file(STRATEGY_DIR / "rejected_patterns.md", max_rejected)

    if not any([gaps, selected, rejected]):
        return ""

    parts = ["## STRATEGY MEMORY (from previous batch reviews)\n"]

    if gaps:
        parts.append("### 🎯 Explore These Coverage Gaps (high priority):")
        parts.extend(f"- {g}" for g in gaps)
        parts.append("")

    if selected:
        parts.append("### ✅ Already Selected (do not duplicate these directions):")
        parts.extend(f"- {s}" for s in selected)
        parts.append("")

    if rejected:
        parts.append("### 🚫 Avoid These Patterns (rejected or saturated):")
        parts.extend(f"- {r}" for r in rejected)
        parts.append("")

    parts.append(
        "Generate an idea that addresses a COVERAGE GAP above, "
        "avoiding already-selected and rejected patterns.\n"
    )
    return "\n".join(parts)


# ── 内部工具 ──────────────────────────────────────────────────────────────────

def _update_list_file(path: Path, header: str,
                      new_items: List[str], session_id: str) -> None:
    """读取现有条目，追加新条目（去重），写回文件。"""
    existing = set(_read_list_file(path, max_items=9999))
    fresh = [item for item in new_items if item and item not in existing]
    if not fresh:
        return

    with path.open("a", encoding="utf-8") as f:
        if path.stat().st_size == 0 if path.exists() else True:
            # 文件是新建的，写 header
            if not path.exists() or path.stat().st_size == 0:
                f.write(header + "\n")
        f.write(f"\n<!-- session: {session_id} -->\n")
        for item in fresh:
            f.write(f"- {item}\n")


def _read_list_file(path: Path, max_items: int = 10) -> List[str]:
    """读取 markdown list 文件，返回最近 max_items 条目。"""
    if not path.exists():
        return []
    items = [
        line.lstrip("- ").strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("-")
    ]
    return items[-max_items:]


def _update_state_json(report: Dict, gaps: List[str],
                       selected: List[str], rejected: List[str]) -> None:
    state_path = STRATEGY_DIR / "strategy_state.json"
    existing   = {}
    if state_path.exists():
        try:
            existing = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    existing.update({
        "last_batch_session":  report.get("session_id"),
        "last_updated":        datetime.now().isoformat(timespec="seconds"),
        "total_candidates_reviewed": (
            existing.get("total_candidates_reviewed", 0)
            + report.get("candidates_count", 0)
        ),
        "total_selected":      (
            existing.get("total_selected", 0)
            + report.get("selected_count", 0)
        ),
        "latest_coverage_gaps":     gaps,
        "latest_selected_themes":   selected,
        "latest_rejected_patterns": rejected,
    })

    state_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    # 测试：打印当前策略注入文本
    text = build_strategy_prompt_injection()
    if text:
        print(text)
    else:
        print("No strategy memory yet. Run batch_reviewer first.")
