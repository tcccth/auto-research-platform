#!/usr/bin/env python3
"""
experiment_planner.py
把 selected idea 转成结构化的最小可行实验规格。

不执行实验，只生成计划。
不生成代码，只生成协议。
一个 idea 如果连计划都生成不了，就不应该进 sandbox。

流程：
  selected.jsonl → plan  → verifier  → pending/ 或 rejected/
"""

import json
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from openai import OpenAI

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    from memory_retriever import (
        build_query_from_idea,
        log_retrieval,
        retrieve_context,
    )
except Exception:
    build_query_from_idea = None
    log_retrieval = None
    retrieve_context = None

WORKSPACE    = Path.home() / "research_platform" / "workspace"
POOL_DIR     = WORKSPACE / "idea_pool"
PLANS_DIR    = WORKSPACE / "experiment_plans"
PENDING_DIR  = PLANS_DIR / "pending"    # 生成但未验证（暂未使用，预留）
ACCEPTED_DIR = PLANS_DIR / "accepted"   # 通过 verifier
REJECTED_DIR = PLANS_DIR / "rejected"   # 未通过 verifier
TEMPLATE_CTX = WORKSPACE / "system_context" / "experiment_templates.md"

DEFAULT_PLANNER_MODEL  = "qwen3.6-plus"
DEFAULT_VERIFIER_MODEL = "~anthropic/claude-opus-latest"


# ── LLM 客户端 ────────────────────────────────────────────────────────────────

def _dashscope_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY", "EMPTY"),
        base_url=os.environ.get(
            "OPENAI_COMPATIBLE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
    )

def _openrouter_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY", "EMPTY"),
        base_url="https://openrouter.ai/api/v1",
    )

# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _safe_plan_id(title: str) -> str:
    """包含 title hash，避免同秒批量生成时 ID 冲突。"""
    h = hashlib.md5(title.encode("utf-8")).hexdigest()[:8]
    return datetime.now().strftime(f"plan_%Y%m%d_%H%M%S_{h}")


def _load_template_context() -> str:
    """
    读取实验模板上下文（可选）。
    文件存在时注入 prompt，引导 planner 生成与本地模板匹配的计划。
    创建示例：echo '# Available templates...' > workspace/system_context/experiment_templates.md
    """
    if TEMPLATE_CTX.exists():
        return TEMPLATE_CTX.read_text(encoding="utf-8")[:3000]
    return ""


# ── 核心：计划生成 ────────────────────────────────────────────────────────────

def _memory_context_for_idea(idea: Dict, top_k: int) -> str:
    if retrieve_context is None or log_retrieval is None:
        print("  ⚠️  Memory retrieval unavailable: tools/memory_retriever.py could not be imported.")
        return ""

    query = " ".join(str(v) for v in [
        idea.get("Title", ""),
        idea.get("Name", ""),
        idea.get("Short Hypothesis", ""),
        idea.get("Abstract", ""),
        idea.get("Experiments", ""),
        idea.get("Risk Factors and Limitations", ""),
    ] if v)
    context, scored = retrieve_context(WORKSPACE, query, top_k)
    log_retrieval(WORKSPACE, "experiment_planner", query, top_k, scored)
    print(f"  🧠 Retrieved {len(scored)} memory records for planner context.")
    return context


def _generate_plan(idea: Dict, model: str, memory_context: str = "") -> Dict:
    """
    把一个 selected idea 转成 12 字段最小实验规格。
    强制约束：最小任务，玩具数据集，不做完整训练。
    """
    print(f"  [MODEL_CALL] planner model={model} base_url={os.environ.get('OPENAI_COMPATIBLE_BASE_URL')}")

    title    = idea.get("Title", idea.get("Name", "Untitled"))
    hyp      = idea.get("Short Hypothesis", "")
    abstract = idea.get("Abstract", "")
    exps     = idea.get("Experiments", "")
    risks    = idea.get("Risk Factors and Limitations", "")

    template_context = _load_template_context()
    template_section = (
        f"\n## Available Experiment Templates\n{template_context}\n"
        if template_context else ""
    )
    memory_section = (
        f"\n## Retrieved Research Memory\n{memory_context}\n"
        "\nUse these records as non-binding prior experience. Prefer constraints and empirical lessons that apply to this idea, but do not copy irrelevant details.\n"
        if memory_context else ""
    )

    prompt = f"""You are a careful experimental design assistant.
Convert this research idea into the SMALLEST possible verifiable experiment.

## Research Idea
Title: {title}
Hypothesis: {hyp}
Abstract: {abstract[:800]}
Proposed Experiments: {str(exps)[:600]}
Risks: {str(risks)[:400]}
{template_section}
{memory_section}
## Constraints (STRICTLY FOLLOW THESE)
- Design the MINIMAL experiment, not the full paper experiment.
- Prefer: toy tasks, synthetic data, small subsets, frozen pretrained models.
- Do NOT propose full-scale training runs.
- The experiment must be runnable by one researcher on a single consumer GPU or CPU in under 2 hours.
- If the idea requires >2 GPU-hours even at minimum scale, mark sandbox_readiness as "needs_refinement".
- If using accuracy on a small dataset, success_criterion must correspond to at least 2 additional correct examples. Report both percentage and absolute count.
- For robustness/self-validation ideas, include both original and perturbed evaluation conditions.
- PRIMITIVES RULE: If the intervention uses named primitives, operators, controllers, policies, sequences, or modules, you MUST list each one in "intervention_primitives". Each primitive must have: name, input (one sentence), output (one sentence), behavior (one sentence describing the exact algorithm or lookup). Do not leave intervention_primitives as an empty list if the intervention text mentions any named component.
- EVALUATION PROTOCOL RULE: Always include evaluation_protocol. If the metric aggregates over multiple conditions, perturbation axes, tasks, or runs, explicitly define conditions, num_examples_per_condition, aggregation, success_unit, success_threshold, and failure_threshold. The success_criterion and failure_condition must be consistent with evaluation_protocol.
- SELECTION PROTOCOL RULE: If the experiment includes selection, retention, ranking, filtering, or choosing among candidate interventions, you MUST include selection_protocol. It must define candidate_sequences, selection_metric, retention_rule, and comparison_target. If no selection is involved, set selection_protocol to null.
- RUNTIME RULE: estimated_runtime_minutes must be realistic for the chosen model and dataset size. If unsure, double your estimate. If runtime may exceed 120 minutes, reduce model size or sample count first, then re-estimate. A frozen inference-only run on 50 samples with distilbert should be under 10 minutes.
- Hypothesis must be a concrete falsifiable sentence
## Output
Output ONLY a JSON object with EXACTLY these fields:

{{
  "hypothesis": "A single falsifiable sentence: if we do X, metric Y will change by Z compared to baseline B.",
  "minimal_task": "The simplest task/benchmark that can test this hypothesis. E.g. 'sentiment classification on SST-2 100-sample subset'.",
  "dataset": "Exact dataset name and size. E.g. 'SST-2, 100 train / 50 test samples'.",
  "model": "Exact model to use. Must be small. E.g. 'distilbert-base-uncased (frozen encoder)'.",
  "baseline": "What is the control condition? E.g. 'standard inference without the proposed modification'.",
  "intervention": "High-level description of what changes. If it uses primitives, list them below.",
  "intervention_primitives": [
    {{
      "name": "primitive_name",
      "input": "what this primitive receives",
      "output": "what this primitive returns",
      "behavior": "exact algorithm or lookup in one sentence"
    }}
  ],
  "evaluation_protocol": {{
    "conditions": ["original", "perturbation_1", "perturbation_2"],
    "num_examples_per_condition": 50,
    "aggregation": "How results are aggregated across conditions. E.g. mean accuracy delta over perturbation axes.",
    "success_unit": "What one unit of success means. E.g. per-axis average improvement or total correct predictions.",
    "success_threshold": "Quantitative threshold using the same unit as success_criterion.",
    "failure_threshold": "Quantitative failure threshold using the same unit as failure_condition."
  }},
  "selection_protocol": {{
    "candidate_sequences": [
      ["example_retrieval", "self_verification"],
      ["syntactic_rewrite", "self_verification"],
      ["example_retrieval", "format_constraint"]
    ],
    "selection_metric": "persistence score",
    "retention_rule": "select candidate with highest positive mean accuracy delta across perturbation axes",
    "comparison_target": "average non-retained candidates"
  }},
  "metric": "Primary evaluation metric. E.g. 'accuracy on test set' or 'persistence score'.",
  "success_criterion": "Quantitative threshold that confirms the hypothesis. E.g. '>1% accuracy improvement over baseline'.",
  "failure_condition": "Quantitative threshold that falsifies the hypothesis. E.g. '<0.5% improvement or regression'.",
  "estimated_runtime_minutes": 30,
  "sandbox_readiness": "ready",
  "readiness_reason": "Why this is or isn't ready for automated execution."
}}
If the experiment does not involve selection, retention, ranking, filtering, or candidate comparison, set "selection_protocol" to null.
If the intervention has no named primitives, set "intervention_primitives" to [].
sandbox_readiness values:
  "ready"            — can be scripted and run automatically
  "needs_refinement" — idea is good but plan needs human adjustment before running
  "not_ready"        — idea cannot be reduced to a minimal experiment in current form
"""

    resp = _dashscope_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system",
             "content": "You are an experimental design expert. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


# ── 核心：计划验证 ────────────────────────────────────────────────────────────

def _verify_plan(plan: Dict, idea: Dict, model: str) -> Tuple[bool, str, Dict]:
    """
    独立验证计划是否真正可执行。
    返回 (passed: bool, reason: str, full_result: dict)
    """
    print(f"  [MODEL_CALL] verifier model={model} base_url=openrouter.ai/api/v1")
    prompt = f"""You are a strict experiment plan reviewer.
Check if this experiment plan is actually executable and well-defined.

## Plan to Review
{json.dumps(plan, indent=2)}

## Original Idea Title
{idea.get("Title", idea.get("Name", "?"))}

## Check these criteria (answer each with pass/fail and one sentence):
1. FALSIFIABLE: Is the hypothesis a single falsifiable statement?
2. MINIMAL: Is the dataset/model truly small (runnable in <2 hours on one GPU)?
3. BASELINE_CLEAR: Is the baseline condition unambiguous?
4. METRIC_DEFINED: Is the metric concrete and measurable?
5. SUCCESS_QUANTIFIED: Is the success criterion a specific number?
6. FAILURE_DEFINED: Is there a clear failure condition (not just "no improvement")?
7. MATH_CONSISTENT: If percentage and sample count are both mentioned, are they mathematically consistent?
8. IDEA_SPECIFIC: Does the metric test the core mechanism of the idea rather than generic task performance?
9. PRIMITIVES_DEFINED: If the intervention text mentions named primitives/operators/sequences/modules, are ALL of them listed in intervention_primitives with name+input+output+behavior? If no named components exist, mark pass.
10. RUNTIME_REALISTIC: Is estimated_runtime_minutes plausible given the model size and dataset size? A frozen inference-only run with a small model on 50-200 samples should be under 30 minutes. If the estimate seems too optimistic or pessimistic, mark fail.
11. EVALUATION_PROTOCOL_CLEAR: Does evaluation_protocol clearly define conditions, sample counts, aggregation, success unit, and thresholds?
12. SELECTION_PROTOCOL_CLEAR: If the plan includes selection, retention, ranking, or filtering, does it define selection_protocol with candidate_sequences, selection_metric, retention_rule, and comparison_target? If no selection is involved, mark pass.
Set needs_revision=true if the plan technically passes but has a serious weakness that should be fixed before sandbox execution.
## Output ONLY this JSON:
{{
  "checks": {{
    "falsifiable":         {{"pass": true, "note": "..."}},
    "minimal":             {{"pass": true, "note": "..."}},
    "baseline_clear":      {{"pass": true, "note": "..."}},
    "metric_defined":      {{"pass": true, "note": "..."}},
    "success_quantified":  {{"pass": true, "note": "..."}},
    "failure_defined":     {{"pass": true, "note": "..."}},
    "math_consistent":     {{"pass": true, "note": "..."}},
    "idea_specific":       {{"pass": true, "note": "..."}},
    "primitives_defined":  {{"pass": true, "note": "..."}},
    "runtime_realistic":   {{"pass": true, "note": "..."}},
    "evaluation_protocol_clear": {{"pass": true, "note": "..."}},
    "selection_protocol_clear": {{"pass": true, "note": "..."}}
  }},
  "overall_pass": true,
  "needs_revision": false,
  "revision_instructions": [],
  "verdict": "One sentence summary of why this plan passes or fails verification."
}}
"""

    resp = _openrouter_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system",
             "content": "You are a strict experiment reviewer. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    result = json.loads(resp.choices[0].message.content)
    passed = result.get("overall_pass", False)
    verdict = result.get("verdict", "")
    return passed, verdict, result



def _revise_plan(
    idea: Dict,
    plan: Dict,
    verification: Dict,
    model: str,
) -> Dict:
    """
    根据 verifier 的反馈修订实验计划。
    输出必须保持和 _generate_plan() 相同的 JSON schema。
    """
    print(f"  [MODEL_CALL] planner_revision model={model} base_url={os.environ.get('OPENAI_COMPATIBLE_BASE_URL')}")

    title = idea.get("Title", idea.get("Name", "Untitled"))

    revision_instructions = verification.get("revision_instructions", [])
    checks = verification.get("checks", {})
    verdict = verification.get("verdict", "")

    prompt = f"""You are revising an experiment plan based on verifier feedback.

## Original Idea
Title: {title}
Hypothesis: {idea.get("Short Hypothesis", "")}
Abstract: {str(idea.get("Abstract", ""))[:800]}

## Current Plan
{json.dumps(plan, ensure_ascii=False, indent=2)}

## Verifier Feedback
Verdict: {verdict}

Checks:
{json.dumps(checks, ensure_ascii=False, indent=2)}

Revision instructions:
{json.dumps(revision_instructions, ensure_ascii=False, indent=2)}

## Your Task
Revise the experiment plan to fix all verifier concerns.

Strict rules:
- Keep the same JSON schema as the original plan (including the intervention_primitives field).
- Keep the experiment minimal and runnable under 2 hours.
- Do not turn this into a full paper-scale experiment.
- If using accuracy on a small dataset, ensure percentage thresholds are mathematically consistent with sample counts.
- Prefer at least 100 test examples for accuracy-based evaluation unless runtime makes this impossible.
- For robustness/self-validation ideas, include both original and perturbed evaluation conditions.
- For robustness/self-validation ideas, define a retention-style metric rather than only a single perturbed accuracy.
- PRIMITIVES RULE: If the intervention mentions any named primitive/operator/controller/module/sequence, you MUST populate intervention_primitives with one entry per named component. Each entry must have name, input, output, and behavior. Do not leave the list empty if the intervention text names components.
- RUNTIME RULE: Set estimated_runtime_minutes to a realistic value. Frozen inference on 50-200 samples with a small model should be under 30 min. If you previously over-estimated, reduce it. If the original estimate was unrealistic, fix it and reduce dataset or model size if needed.
- Keep and update the evaluation_protocol field. If the metric aggregates across perturbation axes, original/perturbed conditions, tasks, or repeated runs, evaluation_protocol must define conditions, num_examples_per_condition, aggregation, success_unit, success_threshold, and failure_threshold.
- Keep and update the selection_protocol field. If the plan includes selection, retention, ranking, filtering, or candidate comparison, selection_protocol must define candidate_sequences, selection_metric, retention_rule, and comparison_target. If no selection is involved, set it to null.
Output ONLY the revised JSON object.
"""

    resp = _dashscope_client().chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You revise experiment plans. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    return json.loads(resp.choices[0].message.content)

# ── 生命周期管理 ──────────────────────────────────────────────────────────────

def _read_selected() -> List[Dict]:
    f = POOL_DIR / "selected.jsonl"
    if not f.exists():
        return []
    entries = []
    with f.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    pass
    return entries


def _already_planned(idea_title: str) -> bool:
    """检查这个 idea 是否已经有计划了（避免重复规划）"""
    for d in [PENDING_DIR, ACCEPTED_DIR, REJECTED_DIR]:
        if not d.exists():
            continue
        for f in d.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("source_idea_title", "") == idea_title:
                    return True
            except Exception:
                pass
    return False


def _save_plan(plan_doc: Dict, passed: bool) -> Path:
    # passed → accepted（已验证可用），failed → rejected
    dest = ACCEPTED_DIR if passed else REJECTED_DIR
    dest.mkdir(parents=True, exist_ok=True)
    plan_id   = plan_doc["plan_id"]
    plan_path = dest / f"{plan_id}.json"
    plan_path.write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return plan_path


# ── 主流程 ────────────────────────────────────────────────────────────────────
def run_planner(
    top_n: int = 1,
    planner_model: str = DEFAULT_PLANNER_MODEL,
    verifier_model: str = DEFAULT_VERIFIER_MODEL,
    force_replan: bool = False,
    max_revisions: int = 2,
    use_memory: bool = False,
    memory_top_k: int = 5,
) -> List[Dict]:
    """
    从 selected.jsonl 取 top_n 个 idea，生成、验证、必要时修订实验计划。
    返回生成的 plan 文档列表。
    """
    for d in [PENDING_DIR, ACCEPTED_DIR, REJECTED_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    selected = _read_selected()
    if not selected:
        print("⚠️  No selected ideas found. Run batch_reviewer first.")
        return []

    print(
        f"📋 ExperimentPlanner: {len(selected)} selected ideas available, "
        f"planning top {top_n}."
    )

    planned_docs = []

    for entry in selected[-top_n:]:
        idea = entry.get("idea", {})
        title = idea.get("Title", idea.get("Name", "Untitled"))

        if not force_replan and _already_planned(title):
            print(f"  ⏭️  Already planned: {title[:60]}...")
            continue

        print(f"\n📐 Planning: {title[:70]}...")

        # ── Step 1: 生成初版计划 ─────────────────────────────────────────────
        print(f"  🔧 Generating plan ({planner_model})...")
        try:
            memory_context = _memory_context_for_idea(idea, memory_top_k) if use_memory else ""
            plan = _generate_plan(idea, planner_model, memory_context=memory_context)
        except Exception as e:
            print(f"  ❌ Plan generation failed: {e}")
            continue

        revisions = []
        passed = False
        verdict = ""
        verification = {}

        # ── Step 2: verifier ↔ planner 小闭环 ───────────────────────────────
        for revision_round in range(max_revisions + 1):
            print(
                f"  🔍 Verifying plan ({verifier_model}) "
                f"[round {revision_round + 1}/{max_revisions + 1}]..."
            )

            try:
                passed, verdict, verification = _verify_plan(
                    plan, idea, verifier_model
                )
            except Exception as e:
                print(f"  ❌ Verification failed: {e}")
                passed = False
                verdict = f"Verification error: {e}"
                verification = {
                    "overall_pass": False,
                    "needs_revision": True,
                    "revision_instructions": [
                        f"Fix verification/runtime error: {e}"
                    ],
                    "verdict": verdict,
                }

            needs_revision = bool(
                verification.get("needs_revision", not passed)
            )

            if passed and not needs_revision:
                break

            if revision_round >= max_revisions:
                break

            print(
                f"  🔁 Revising plan based on verifier feedback "
                f"({revision_round + 1}/{max_revisions})..."
            )

            revisions.append({
                "round": revision_round + 1,
                "verdict": verdict,
                "verification": verification,
                "plan_before_revision": plan,
            })

            try:
                plan = _revise_plan(
                    idea=idea,
                    plan=plan,
                    verification=verification,
                    model=planner_model,
                )
            except Exception as e:
                print(f"  ❌ Plan revision failed: {e}")
                passed = False
                verdict = f"Revision error: {e}"
                verification = {
                    "overall_pass": False,
                    "needs_revision": False,
                    "revision_instructions": [],
                    "verdict": verdict,
                }
                break

        # ── Step 3: 组装完整文档 ─────────────────────────────────────────────
        plan_id = _safe_plan_id(title)
        final_passed = bool(passed and not verification.get("needs_revision", False))

        plan_doc = {
            "plan_id": plan_id,
            "source_idea_title": title,
            "source_idea": idea,
            "plan": plan,
            "verification": verification,
            "verification_passed": final_passed,
            "verdict": verdict,
            "revision_history": revisions,
            "planner_model": planner_model,
            "verifier_model": verifier_model,
            "max_revisions": max_revisions,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        plan_path = _save_plan(plan_doc, final_passed)
        planned_docs.append(plan_doc)

        # ── Step 4: 打印结果 ────────────────────────────────────────────────
        status = "✅ PASSED" if final_passed else "❌ FAILED"
        print(f"  {status} → {plan_path.parent.name}/{plan_path.name}")
        print(f"  Verdict: {verdict}")

        if final_passed:
            _print_plan_summary(plan)

    print(f"\n📊 ExperimentPlanner done: {len(planned_docs)} plans generated.")
    return planned_docs

def _print_plan_summary(plan: Dict) -> None:
    print(f"""
  ┌─ Experiment Plan ────────────────────────────────────────────
  │ Hypothesis:  {plan.get('hypothesis', '')[:80]}...
  │ Task:        {plan.get('minimal_task', '')}
  │ Dataset:     {plan.get('dataset', '')}
  │ Model:       {plan.get('model', '')}
  │ Baseline:    {plan.get('baseline', '')[:60]}
  │ Metric:      {plan.get('metric', '')}
  │ Success:     {plan.get('success_criterion', '')}
  │ Failure:     {plan.get('failure_condition', '')}
  │ Runtime:     ~{plan.get('estimated_runtime_minutes', '?')} min
  │ Readiness:   {plan.get('sandbox_readiness', '?')}
  └───────────────────────────────────────────────────────────────""")


# ── 辅助：查看现有计划 ────────────────────────────────────────────────────────

def list_plans(status: str = "all") -> None:
    dirs = {
        "pending":  PENDING_DIR,
        "accepted": ACCEPTED_DIR,
        "rejected": REJECTED_DIR,
    }
    target = {status: dirs[status]} if status in dirs else dirs

    for name, d in target.items():
        files = list(d.glob("*.json")) if d.exists() else []
        print(f"\n{name.upper()} ({len(files)}):")
        for f in sorted(files):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
                title   = doc.get("source_idea_title", "?")[:60]
                verdict = doc.get("verdict", "")[:60]
                print(f"  [{f.stem}] {title}")
                print(f"           {verdict}")
            except Exception:
                print(f"  [{f.name}] (unreadable)")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ExperimentPlanner - convert selected ideas to experiment specs"
    )
    subparsers = parser.add_subparsers(dest="command")

    # plan
    p_plan = subparsers.add_parser("plan", help="Generate plans for selected ideas")
    p_plan.add_argument("--top-n", type=int, default=1,
                        help="Number of selected ideas to plan (default 1)")
    p_plan.add_argument("--planner-model",  default=DEFAULT_PLANNER_MODEL)
    p_plan.add_argument("--verifier-model", default=DEFAULT_VERIFIER_MODEL)
    p_plan.add_argument("--force-replan",   action="store_true",
                        help="Re-plan even if a plan already exists")
    p_plan.add_argument(
        "--max-revisions",
        type=int,
        default=2,
        help="Maximum planner revision rounds after verifier feedback."
    )
    p_plan.add_argument("--use-memory", action="store_true",
                        help="Inject retrieved experiment memory into planner prompt")
    p_plan.add_argument("--memory-top-k", type=int, default=5,
                        help="Number of memory records to retrieve when --use-memory is enabled")

    # list
    p_list = subparsers.add_parser("list", help="List existing plans")
    p_list.add_argument("--status", default="all",
                        choices=["all", "pending", "accepted", "rejected"])

    args = parser.parse_args()

    if args.command == "plan" or args.command is None:
        top_n = getattr(args, "top_n", 1)
        run_planner(
            top_n=top_n,
            planner_model=getattr(args, "planner_model", DEFAULT_PLANNER_MODEL),
            verifier_model=getattr(args, "verifier_model", DEFAULT_VERIFIER_MODEL),
            force_replan=getattr(args, "force_replan", False),
            max_revisions=getattr(args, "max_revisions", 2),
            use_memory=getattr(args, "use_memory", False),
            memory_top_k=getattr(args, "memory_top_k", 5),
        )
    elif args.command == "list":
        list_plans(args.status)
