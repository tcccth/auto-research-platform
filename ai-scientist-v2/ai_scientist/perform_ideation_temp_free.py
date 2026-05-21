#!/usr/bin/env python3
import argparse
import json
import os.path as osp
import re
import traceback
from typing import Any, Dict, List
from pathlib import Path
import sys

sys.path.append(osp.join(osp.dirname(__file__), ".."))

# ── 关键补丁：接入全局战略记忆 ─────────────────────────────────────────────
try:
    sys.path.insert(0, str(Path.home() / "research_platform" / "tools"))
    from strategy_memory import build_strategy_prompt_injection
except ImportError as e:
    print(f"⚠️ Warning: Could not import strategy_memory: {e}")
    build_strategy_prompt_injection = None
# ───────────────────────────────────────────────────────────────────────

from ai_scientist.llm import (
    AVAILABLE_LLMS,
    create_client,
    get_response_from_llm,
)

from ai_scientist.tools.semantic_scholar import SemanticScholarSearchTool
from ai_scientist.tools.base_tool import BaseTool

def robust_json_load(text: str) -> Dict:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^```\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    
    start = text.find('{')
    end = text.rfind('}')
    
    if start == -1 or end == -1:
        raise ValueError("No JSON structure found in text")
    
    clean_content = text[start:end+1]
    clean_content = re.sub(r"[\x00-\x1F\x7F]", "", clean_content)
    return json.loads(clean_content)

semantic_scholar_tool = SemanticScholarSearchTool()

tools = [
    semantic_scholar_tool,
    {
        "name": "FinalizeIdea",
        "description": "Finalize your idea by providing the idea details.",
    },
]

system_prompt = f"""You are an experienced AI researcher. You must use the following tools:
1. SearchSemanticScholar: Search literature.
2. FinalizeIdea: Use this when you are ready to submit your final idea.

Respond EXACTLY in this format:

THOUGHT:
<Your internal reasoning>

ACTION:
<One of: "SearchSemanticScholar" or "FinalizeIdea">

ARGUMENTS:
<A valid JSON object>

If you choose "FinalizeIdea", the ARGUMENTS JSON must contain these fields: 
"Name", "Title", "Short Hypothesis", "Related Work", "Abstract", "Experiments", "Risk Factors and Limitations".

Note: You MUST perform at least one literature search before finalizing."""

# ── 关键补丁：在 Prompt 中预留 strategy_memory 槽位 ──────────────────────
idea_generation_prompt = """{workshop_description}

{strategy_memory}

Pre-existing ideas: 
{prev_ideas_string}

Begin by generating an interestingly new high-level research proposal.
Prioritize coverage gaps if strategy memory is provided.
Avoid already-selected and rejected patterns."""

idea_reflection_prompt = """Round {current_round}/{num_reflections}.
Review your previous thought. If you have tool results, incorporate them.
Tool results: {last_tool_results}"""

def generate_temp_free_idea(
    idea_fname: str,
    client: Any,
    model: str,
    workshop_description: str,
    max_num_generations: int = 1,
    num_reflections: int = 5,
    reload_ideas: bool = True,
) -> List[Dict]:
    idea_str_archive = []
    if reload_ideas and osp.exists(idea_fname):
        try:
            with open(idea_fname, "r") as f:
                content = json.load(f)
                idea_str_archive = [json.dumps(i) for i in content]
            print(f"Loaded {len(idea_str_archive)} ideas")
        except: pass

    for gen_idx in range(max_num_generations):
        print(f"\n--- Generating Idea {gen_idx + 1}/{max_num_generations} ---")
        last_tool_results = ""
        idea_finalized = False
        msg_history = []
        parse_failures = 0

        for reflection_round in range(num_reflections):
            if reflection_round == 0:
                # ── 关键补丁：动态注入战略记忆 ────────────────────────────────
                strategy_memory_text = ""
                if build_strategy_prompt_injection is not None:
                    strategy_memory_text = build_strategy_prompt_injection()
                    if strategy_memory_text.strip():
                        print("🧭 Strategy memory injected into ideation prompt.")

                prompt_text = idea_generation_prompt.format(
                    workshop_description=workshop_description,
                    strategy_memory=strategy_memory_text,
                    prev_ideas_string="\n".join(idea_str_archive[-3:]),
                )
                # ─────────────────────────────────────────────────────────
            else:
                prompt_text = idea_reflection_prompt.format(
                    current_round=reflection_round + 1,
                    num_reflections=num_reflections,
                    last_tool_results=last_tool_results or "No new results.",
                )
                if parse_failures > 0:
                    prompt_text += "\n\nCRITICAL WARNING: Your previous ARGUMENTS JSON was malformed. You MUST output strictly valid JSON inside ARGUMENTS."
                if reflection_round == num_reflections - 1:
                    prompt_text += "\n\nFINAL INSTRUCTION: You are at the final round. You MUST use ACTION: FinalizeIdea now."

            try:
                response_text, msg_history = get_response_from_llm(
                    prompt=prompt_text,
                    client=client,
                    model=model,
                    system_message=system_prompt,
                    msg_history=msg_history,
                )

                print(f"\n{'='*20} ROUND {reflection_round + 1} DEBUG {'='*20}")
                if msg_history:
                    last_msg_snippet = msg_history[-1].get("content", "")[:100].replace("\n", " ")
                    print(f"📖 Last User msg: {last_msg_snippet}...")
                print(f"🗣️ [LLM RAW RESPONSE]\n{response_text[:500]}...\n{'='*55}\n")

                action_match = re.search(r"ACTION:\s*(\w+)", response_text, re.IGNORECASE)
                arg_block_match = re.search(r"ARGUMENTS:(.*)", response_text, re.DOTALL | re.IGNORECASE)

                if not action_match or not arg_block_match:
                    parse_failures += 1
                    last_tool_results = "Error: Invalid format. Ensure you include ACTION: and ARGUMENTS: sections."
                    continue

                action = action_match.group(1).strip()
                arg_text = arg_block_match.group(1).strip()

                try:
                    arguments_json = robust_json_load(arg_text)
                    parse_failures = 0
                except Exception as e:
                    parse_failures += 1
                    last_tool_results = f"Error: Failed to parse ARGUMENTS JSON. Error: {str(e)}"
                    continue

                print(f"🛠️  Action Dispatch: {action}")

                if action == "SearchSemanticScholar":
                    query = arguments_json.get("query", str(arguments_json))
                    result = semantic_scholar_tool.use_tool(query=query)
                    if len(result) > 3000:
                        result = result[:3000] + "\n...[TRUNCATED]..."
                    print(f"🔍 [Tool Result Snippet]: {result[:200]}...")
                    last_tool_results = result

                elif action == "FinalizeIdea":
                    idea_content = arguments_json.get("idea", arguments_json)
                    if "Title" in idea_content or "Abstract" in idea_content:
                        idea_str_archive.append(json.dumps(idea_content))
                        print(f"✅ Proposal successfully finalized: {idea_content.get('Title')}")
                        idea_finalized = True
                        break
                    else:
                        parse_failures += 1
                        last_tool_results = "Error: FinalizeIdea JSON missing required fields."
            except Exception as e:
                print(f"Reflection round failed: {str(e)}")
                last_tool_results = f"Exception: {str(e)}"

        if not idea_finalized:
            print(f"❌ Warning: Reached max reflections but failed to finalize idea.")

        if idea_finalized or len(idea_str_archive) > 0:
            temp_ideas = [json.loads(i) for i in idea_str_archive]
            with open(idea_fname, "w") as f:
                json.dump(temp_ideas, f, indent=4)

    return [json.loads(idea_str) for idea_str in idea_str_archive]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="openai-compatible/qwen-plus")
    parser.add_argument("--max-num-generations", type=int, default=1)
    parser.add_argument("--workshop-file", type=str, required=True)
    parser.add_argument("--num-reflections", type=int, default=5)
    args = parser.parse_args()

    client, client_model = create_client(args.model)
    with open(args.workshop_file, "r") as f:
        workshop_description = f.read()

    idea_fname = args.workshop_file.replace(".md", ".json")
    generate_temp_free_idea(
        idea_fname=idea_fname,
        client=client,
        model=client_model,
        workshop_description=workshop_description,
        max_num_generations=args.max_num_generations,
        num_reflections=args.num_reflections,
    )