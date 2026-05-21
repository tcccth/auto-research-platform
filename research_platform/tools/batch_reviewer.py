#!/usr/bin/env python3
"""
batch_reviewer.py
批量评审器 - 候选池达到阈值后，做横向比较和战略筛选。
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from openai import OpenAI

try:
    sys.path.insert(0, str(Path(__file__).parent))
    from idea_pool import IdeaPool
    from idea_vault import IdeaVault
    from strategy_memory import update_from_batch_report
except ImportError:
    IdeaPool = None
    IdeaVault = None
    update_from_batch_report = None

WORKSPACE            = Path.home() / "research_platform" / "workspace"
REPORTS_DIR          = WORKSPACE / "strategic_reports"
DEFAULT_THRESHOLD    = 10
DEFAULT_TOP_K        = 3

DEFAULT_CHEAP_MODEL  = "openai/gpt-4o-mini"
DEFAULT_REVIEW_MODEL = "~anthropic/claude-opus-latest"  
# ───────────────────────────────────────────────────

def _client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY", "EMPTY"),
        base_url="https://openrouter.ai/api/v1",
    )

def _format_candidates(candidates: List[Dict]) -> str:
    lines = []
    for i, entry in enumerate(candidates, 1):
        idea  = entry.get("idea", {})
        score = entry.get("quality_score", 0)
        title = idea.get("Title", idea.get("Name", f"Idea {i}"))
        hyp   = str(idea.get("Short Hypothesis", idea.get("Abstract", "")))[:250]
        lines.append(f"{i}. [{score:.2f}] **{title}**\n   {hyp}...")
    return "\n\n".join(lines)

def _format_historical_ideas(max_history: int = 20) -> str:
    if IdeaVault is None: return ""
    vault = IdeaVault()
    if not vault.ideas: return ""
    lines = []
    for i, idea in enumerate(vault.ideas[-max_history:], 1):
        title = idea.get("Title") or idea.get("Name") or f"Historical Idea {i}"
        hyp   = str(idea.get("Short Hypothesis") or idea.get("Abstract") or idea.get("Description") or "")[:220]
        lines.append(f"{i}. {title}\n   {hyp}...")
    return "\n\n".join(lines)

def _run_cheap_memory_precheck(candidates: List[Dict], workshop_text: str, precheck_model: str = DEFAULT_CHEAP_MODEL, max_history: int = 20) -> Dict:
    historical_text = _format_historical_ideas(max_history=max_history)
    if not historical_text:
        return {"historical_summary": [], "candidate_screening": [], "compact_context": "No historical ideas available."}

    prompt = f"""You are a cheap but careful research-memory pre-reviewer.

## Research Goal
{workshop_text[:1200]}

## Historical Ideas
{historical_text}

## Current Candidate Ideas
{_format_candidates(candidates)}

## Task
Do NOT select final winners.
Your job is only to compress memory and detect duplication risks before a stronger reviewer sees the batch.

Output ONLY valid JSON:
{{
  "historical_summary": ["compact banned or already-covered research direction"],
  "candidate_screening": [
    {{
      "candidate_index": 1,
      "duplicate_risk": "low/medium/high",
      "nearest_historical_ideas": ["title if any"],
      "novelty_warning": "short warning",
      "keep_for_strong_review": true
    }}
  ],
  "compact_context": "A concise 300-800 token summary for the final senior reviewer."
}}

Rules:
- Mark high duplicate risk only if a candidate reuses the same core mechanism AND experiment framing as a historical idea.
- Do not over-penalize broad thematic similarity.
- The compact_context should be short and useful for final portfolio ranking.
"""
    resp = _client().chat.completions.create(
        model=precheck_model,
        messages=[
            {"role": "system", "content": "You are a research memory compressor. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

def _run_llm_batch_review(candidates: List[Dict], workshop_text: str, top_k: int, compact_memory: Optional[Dict] = None, reviewer_model: str = DEFAULT_REVIEW_MODEL) -> Dict:
    memory_context = ""
    if compact_memory:
        memory_context = json.dumps(compact_memory, ensure_ascii=False, indent=2)[:3000]

    prompt = f"""You are a senior AI research director selecting ideas for experimentation.

## Research Goal
{workshop_text[:2000]}

## Compact Historical Memory and Pre-Screening
{memory_context}

## Candidate Ideas ({len(candidates)} total)
{_format_candidates(candidates)}

## Your Task
Select the best {top_k} ideas to move into the experiment pipeline.
Consider ALL ideas together — compare, cluster, and rank them holistically.

Output ONLY a JSON object:
{{
  "clusters": [
    {{
      "theme": "short theme label",
      "idea_indices": [1, 3],
      "overlap_risk": "low/medium/high"
    }}
  ],
  "rankings": [
    {{
      "rank": 1,
      "idea_index": 4,
      "title": "...",
      "novelty":     0.85,
      "feasibility": 0.75,
      "impact":      0.80,
      "composite":   0.80,
      "why_selected": "concise reason"
    }}
  ],
  "selected_indices": [4, 2, 7],
  "rejected_indices": [1, 3, 5],
  "coverage_gaps": ["research direction not yet represented in any candidate"],
  "portfolio_note": "1-2 sentence note on the selected portfolio's diversity and risk"
}}

Scoring guide (0-1):
  novelty     — how different from typical literature
  feasibility — can an academic lab run this in 6 months
  impact      — contribution significance
  composite   — 0.4*novelty + 0.3*feasibility + 0.3*impact

Select exactly {top_k} ideas (or fewer if fewer than {top_k} candidates pass the bar).
"""
    resp = _client().chat.completions.create(
        model=reviewer_model,
        messages=[
            {"role": "system", "content": "You are an expert AI research director. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

def run_batch_review(workshop_file: str, threshold: int = DEFAULT_THRESHOLD, top_k: int = DEFAULT_TOP_K, force: bool = False, precheck_model: str = DEFAULT_CHEAP_MODEL, reviewer_model: str = DEFAULT_REVIEW_MODEL, max_history: int = 20) -> Optional[Dict]:
    if IdeaPool is None:
        print("⚠️  IdeaPool not available.")
        return None

    pool = IdeaPool()
    candidates = pool.read_candidates()

    if not force and len(candidates) < threshold:
        print(f"📦 BatchReviewer: {len(candidates)}/{threshold} candidates. Not triggered yet.")
        return None

    if not candidates:
        print("⚠️  No candidates in pool.")
        return None

    print(f"\n🔍 BatchReviewer: reviewing {len(candidates)} candidates, selecting top {top_k}...")
    workshop_text = ""
    wp = Path(workshop_file).expanduser()
    if wp.exists(): workshop_text = wp.read_text(encoding="utf-8")

    print(f"🧠 Running memory precheck ({precheck_model})...")
    compact_memory = _run_cheap_memory_precheck(candidates, workshop_text, precheck_model, max_history)

    print(f"🎯 Running final review ({reviewer_model})...")
    review = _run_llm_batch_review(candidates, workshop_text, top_k, compact_memory, reviewer_model)

    selected_indices = review.get("selected_indices", [])
    selected_entries = []
    for idx in selected_indices:
        i = idx - 1
        if 0 <= i < len(candidates):
            entry = candidates[i].copy()
            for r in review.get("rankings", []):
                if r.get("idea_index") == idx:
                    entry["batch_rank"] = r.get("rank")
                    entry["batch_composite"] = r.get("composite")
                    entry["batch_reason"] = r.get("why_selected")
                    break
            pool.add_selected(entry)
            selected_entries.append(entry)

    session_id = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "session_id": session_id,
        "candidates_count": len(candidates),
        "top_k_requested": top_k,
        "selected_count": len(selected_entries),
        "precheck_model": precheck_model,
        "reviewer_model": reviewer_model,
        "compact_memory": compact_memory,
        "review": review,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "_candidates_snapshot": [{"idea": e.get("idea", {})} for e in candidates],
    }
    report_path = REPORTS_DIR / f"{session_id}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    pool.archive_reviewed_batch(session_id, selected_entries)

    if update_from_batch_report is not None:
        update_from_batch_report(report)

    _print_report(report, selected_entries)
    print(f"\n💾 Report: {report_path}")
    print(f"✅ {len(selected_entries)} ideas written to selected pool.")
    return report

def _print_report(report: Dict, selected: List[Dict]) -> None:
    rev = report.get("review", {})
    print("\n" + "=" * 70)
    print("🔍  BATCH REVIEW REPORT")
    print("=" * 70)
    print(f"\n📋 Portfolio Note:\n   {rev.get('portfolio_note', 'N/A')}")
    print(f"\n🏆 Selected (top {report['top_k_requested']}):")
    for r in rev.get("rankings", []):
        if r.get("idea_index") in rev.get("selected_indices", []):
            bar = "█" * int(r.get("composite", 0) * 10)
            print(f"  #{r['rank']} [{bar:<10}] {r['composite']:.2f}  {r['title']}")
            print(f"       novelty={r['novelty']:.2f}  feasibility={r['feasibility']:.2f}  impact={r['impact']:.2f}")
            print(f"       → {r.get('why_selected', '')}")
    print(f"\n🗂️  Clusters:")
    for c in rev.get("clusters", []):
        risk_icon = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(c.get("overlap_risk", "low"), "⚪")
        print(f"  {risk_icon} [{c['theme']}] ideas={c['idea_indices']}  overlap={c.get('overlap_risk')}")
    print(f"\n🔍 Coverage Gaps:")
    for gap in rev.get("coverage_gaps", []): print(f"  • {gap}")
    print("\n" + "=" * 70)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch Reviewer - select top ideas from pool")
    parser.add_argument("--workshop-file", required=True)
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--precheck-model", type=str, default=DEFAULT_CHEAP_MODEL)
    parser.add_argument("--reviewer-model", type=str, default=DEFAULT_REVIEW_MODEL)
    parser.add_argument("--max-history", type=int, default=20)
    args = parser.parse_args()

    run_batch_review(
        workshop_file=args.workshop_file,
        threshold=args.threshold,
        top_k=args.top_k,
        force=args.force,
        precheck_model=args.precheck_model,
        reviewer_model=args.reviewer_model,
        max_history=args.max_history,
    )