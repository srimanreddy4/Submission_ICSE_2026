#!/usr/bin/env python3
"""
APPS Hypotheses Generation Script (Qwen Model)
================================================

This script generates hypotheses (planning + execution steps + code) from the Qwen2.5-Coder-7B-Instruct
model for ALL problems in the APPS dataset (both train and test splits, all difficulty levels).

Expected output: ~9,500-9,800 entries (out of 10,000 problems)
Expected runtime: 3-7 days depending on hardware
Output format: JSON Lines (.jsonl)

Usage:
    python3 apps_qwen_hypotheses.py

For long runs, use screen or nohup:
    screen -S qwen_gen
    python3 apps_qwen_hypotheses.py
    # Ctrl+A, D to detach
    # screen -r qwen_gen to reattach

Monitor progress:
    watch -n 5 'wc -l hypotheses_dataset_all.jsonl'
    tail -f hypotheses_dataset_all.jsonl
"""

import json
import os
import re
import sys
import traceback
import itertools
from typing import TypedDict, List, Optional
from datasets import load_dataset
from langgraph.graph import StateGraph, END
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model configuration
MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

# Output file
OUTPUT_FILE = "hypotheses_dataset_all.jsonl"

# Processing limits (set to None to process all)
PROBLEM_LIMIT = None  # Process ALL problems (set to a number like 100 for testing)
DIFFICULTY_FILTER = None  # Process ALL difficulties: introductory, interview, competition

# ============================================================================
# MODEL LOADING
# ============================================================================

print("=" * 80)
print("APPS HYPOTHESES GENERATION - QWEN 2.5 CODER 7B")
print("=" * 80)

print(f"\n🔧 Loading {MODEL_NAME}...")
print("   This may take a few minutes on first run...")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    print(f"✅ Model loaded successfully on {model.device}")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# ============================================================================
# AGENT STATE & HELPER FUNCTIONS
# ============================================================================

class AgentState(TypedDict):
    task: str
    plan: Optional[List[str]]
    generated_code: str
    hypotheses: List[str]
    error: str

def call_qwen_helper(prompt: str, max_new_tokens: int = 2048) -> str:
    """Helper function to call the Qwen model."""
    try:
        messages = [
            {"role": "system", "content": "You are a helpful AI programming assistant."},
            {"role": "user", "content": prompt}
        ]
        
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()
        
    except Exception as e:
        raise Exception(f"Qwen model error: {str(e)}")

def planner_node(state: AgentState) -> AgentState:
    """Creates a plan for the coding task."""
    task = state["task"]
    hypotheses = state.get("hypotheses", []).copy()
    
    prompt_template = f"Create a step-by-step plan to write a Python script that solves the following competitive programming problem. The script must read from stdin and print to stdout. Respond ONLY with a numbered list.\n\nProblem:\n{task}"
    
    try:
        hypotheses.append(f"Hypothesis: Planning task: {task[:70]}...")
        plan_text = call_qwen_helper(prompt_template, max_new_tokens=1024)
        plan_steps = re.split(r'\n?\d+\.\s+', plan_text)
        plan_steps = [step.strip() for step in plan_steps if step.strip()]

        if not plan_steps:
            raise Exception("Planner did not return a valid plan.")

        hypotheses.append(f"Observation: Plan created with {len(plan_steps)} steps.")
        hypotheses.extend([f"  - Plan Step: {step}" for step in plan_steps])
        return {**state, "plan": plan_steps, "hypotheses": hypotheses, "error": ""}
    except Exception as e:
        return {**state, "hypotheses": hypotheses, "error": str(e)}

def executor_node(state: AgentState) -> AgentState:
    """Executes a single step of the plan."""
    plan = state.get("plan", []).copy()
    hypotheses = state.get("hypotheses", []).copy()
    current_code = state.get("generated_code", "")
    task = state["task"]

    if not plan:
        return {**state, "error": "Executor called with no plan."}
    
    current_step = plan.pop(0)
    hypotheses.append(f"Hypothesis: Executing step: '{current_step}'")

    prompt_template = f"""
    Original Problem:
    {task}
    
    Code So Far:
    {current_code}
    
    Current Task: {current_step}
    
    Your goal is to write the *complete* Python script to solve the original problem.
    The script MUST read input from standard input (stdin) and print to standard output (stdout).
    If code exists, refine it. If not, write it from scratch.
    
    CRITICAL RULES:
    1. Output ONLY valid Python code
    2. Do NOT add any explanations, descriptions, or text after the code
    3. Do NOT use markdown code blocks (no ```python or ```)
    4. Every line must be valid Python code or a proper Python comment starting with #
    5. Do NOT add sentences like "This code does..." at the end
    
    Output the complete Python script now:
    """
    
    try:
        generated_code = call_qwen_helper(prompt_template, max_new_tokens=2048)
        
        # Clean up markdown artifacts
        generated_code = generated_code.replace("```python", "").replace("```", "").strip()
        
        # Remove trailing explanatory text (sentences that aren't Python code)
        # Split by newlines and remove lines that look like prose explanations
        lines = generated_code.split('\n')
        cleaned_lines = []
        code_ended = False
        
        for line in lines:
            stripped = line.strip()
            
            # Skip empty lines at the end
            if code_ended:
                continue
                
            # Check if line looks like explanatory text (starts with capital, has spaces, ends with period)
            # and doesn't look like a comment or code
            if stripped and not stripped.startswith('#'):
                # Heuristic: if line starts with "This ", "The ", "It ", etc. and has no Python syntax
                explanation_starters = ['This code', 'This script', 'The code', 'The script', 
                                       'It handles', 'It processes', 'This function', 'The function',
                                       'This program', 'The program', 'Note that', 'Example:']
                if any(stripped.startswith(starter) for starter in explanation_starters):
                    # Found trailing explanation, stop including lines
                    code_ended = True
                    continue
            
            cleaned_lines.append(line)
        
        generated_code = '\n'.join(cleaned_lines).strip()
        
        hypotheses.append(f"Observation: Code generated/refined for step. (Chars: {len(generated_code)})")
        return {
            **state,
            "plan": plan,
            "generated_code": generated_code,
            "hypotheses": hypotheses,
            "error": ""
        }
    except Exception as e:
        hypotheses.append(f"Error executing step '{current_step}': {e}")
        return {**state, "plan": plan, "hypotheses": hypotheses, "error": str(e)}

def router(state: AgentState):
    """Decides if the agent's work is done."""
    if state.get("error"):
        return "END"
    plan = state.get("plan", [])
    if plan:
        return "executor"
    else:
        return "END"

def get_qwen_agent_app():
    """Builds and compiles the LangGraph workflow."""
    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.set_entry_point("planner")
    workflow.add_conditional_edges("planner", router, {"executor": "executor", "END": END})
    workflow.add_conditional_edges("executor", router, {"executor": "executor", "END": END})
    return workflow.compile()

# ============================================================================
# DATASET LOADING
# ============================================================================

print(f"\n🔄 Loading APPS dataset...")
try:
    dataset = load_dataset("codeparrot/apps")
    print(f"✅ Dataset loaded successfully")
    print(f"   Train split: {len(dataset['train'])} problems")
    print(f"   Test split: {len(dataset['test'])} problems")
    print(f"   Total: {len(dataset['train']) + len(dataset['test'])} problems")
except Exception as e:
    print(f"❌ Failed to load dataset: {e}")
    print("\nTroubleshooting:")
    print("  1. Install datasets: pip install datasets")
    print("  2. Clear cache: rm -rf ~/.cache/huggingface/datasets/codeparrot___apps")
    print("  3. Check internet connection")
    sys.exit(1)

# ============================================================================
# COMPILE AGENT
# ============================================================================

print(f"\n🔧 Compiling Qwen agent workflow...")
agent_app = get_qwen_agent_app()
print(f"✅ Agent compiled successfully")

# ============================================================================
# MAIN PROCESSING LOOP
# ============================================================================

print("\n" + "=" * 80)
print("STARTING HYPOTHESES GENERATION")
print("=" * 80)

print(f"\n📋 Configuration:")
print(f"   Output file: {OUTPUT_FILE}")
print(f"   Problem limit: {PROBLEM_LIMIT or 'ALL (10,000)'}")
print(f"   Difficulty filter: {DIFFICULTY_FILTER or 'ALL (introductory, interview, competition)'}")

# Statistics
total_attempted = 0
total_saved = 0
total_skipped = 0
difficulty_counts = {
    'introductory': {'attempted': 0, 'saved': 0},
    'interview': {'attempted': 0, 'saved': 0},
    'competition': {'attempted': 0, 'saved': 0}
}

# Combine both train and test splits, then sort by difficulty
print(f"\n🔄 Combining train and test splits...")
all_problems = list(itertools.chain(dataset['train'], dataset['test']))

# Sort by difficulty: introductory → interview → competition
print(f"   Sorting by difficulty (introductory → interview → competition)...")
difficulty_order = {'introductory': 0, 'interview': 1, 'competition': 2}
all_problems.sort(key=lambda p: difficulty_order.get(p['difficulty'], 999))

# Apply filters
if DIFFICULTY_FILTER:
    print(f"   Filtering for difficulty: {DIFFICULTY_FILTER}")
    all_problems = [p for p in all_problems if p['difficulty'] == DIFFICULTY_FILTER]

if PROBLEM_LIMIT:
    print(f"   Limiting to first {PROBLEM_LIMIT} problems")
    all_problems = all_problems[:PROBLEM_LIMIT]

# Show breakdown by difficulty
difficulty_breakdown = {}
for p in all_problems:
    diff = p['difficulty']
    difficulty_breakdown[diff] = difficulty_breakdown.get(diff, 0) + 1

print(f"\n   Problem breakdown:")
for diff in ['introductory', 'interview', 'competition']:
    if diff in difficulty_breakdown:
        print(f"      {diff.capitalize()}: {difficulty_breakdown[diff]} problems")

problem_list = all_problems
total_to_process = len(problem_list)

print(f"\n✅ Ready to process {total_to_process} problems")
print(f"\n🚀 Starting generation (this will take a long time)...\n")

# Open output file in write mode (overwrites if exists)
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    # Process with progress bar
    for problem in tqdm(problem_list, desc="Generating hypotheses", unit="problem"):
        task_id = problem['problem_id']
        prompt = problem['question']
        difficulty = problem['difficulty']
        
        # Determine split (train or test) - need to check which split this came from
        # Since we combined, we need to track this differently
        # Let's determine by task_id range (train is 0-4999, test is 5000-9999 typically)
        split = 'train' if task_id < 5000 else 'test'
        
        total_attempted += 1
        difficulty_counts[difficulty]['attempted'] += 1
        
        try:
            # Initialize agent state
            initial_state = {
                "task": prompt,
                "plan": None,
                "generated_code": "",
                "hypotheses": [],
                "error": ""
            }
            
            # Run Qwen agent
            final_state = agent_app.invoke(initial_state)
            
            # Extract results
            generated_code = final_state.get('generated_code', '')
            hypotheses = final_state.get('hypotheses', [])
            error = final_state.get('error', '')
            
            # Check if generation was successful
            if not generated_code or error:
                tqdm.write(f"⚠️  Task {task_id} ({difficulty}): Failed - {error or 'No code generated'}")
                total_skipped += 1
                continue
            
            # Prepare data entry
            data_entry = {
                "task_id": task_id,
                "split": split,
                "difficulty": difficulty,
                "prompt": prompt,
                "hypotheses": hypotheses,
                "generated_code": generated_code,
                "num_hypotheses": len(hypotheses),
                "code_length": len(generated_code),
                "has_error": bool(error),
                "error_message": error if error else None
            }
            
            # Save immediately (incremental saving)
            f.write(json.dumps(data_entry) + "\n")
            f.flush()  # Force write to disk
            
            total_saved += 1
            difficulty_counts[difficulty]['saved'] += 1
            
            # Periodic status update
            if total_saved % 100 == 0:
                tqdm.write(f"✅ Milestone: {total_saved} problems saved!")
            
        except KeyboardInterrupt:
            tqdm.write("\n⚠️  Interrupted by user. Saving progress...")
            break
            
        except Exception as e:
            tqdm.write(f"❌ Task {task_id} ({difficulty}): Unexpected error - {str(e)[:100]}")
            total_skipped += 1
            continue

# ============================================================================
# FINAL STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("GENERATION COMPLETE")
print("=" * 80)

print(f"\n📊 Overall Statistics:")
print(f"   Total attempted: {total_attempted}")
print(f"   Successfully saved: {total_saved}")
print(f"   Skipped (errors): {total_skipped}")
print(f"   Success rate: {(total_saved/total_attempted*100):.1f}%")

print(f"\n📊 By Difficulty Level:")
for difficulty, stats in difficulty_counts.items():
    if stats['attempted'] > 0:
        success_rate = (stats['saved'] / stats['attempted'] * 100)
        print(f"   {difficulty.capitalize()}:")
        print(f"      Attempted: {stats['attempted']}")
        print(f"      Saved: {stats['saved']}")
        print(f"      Success rate: {success_rate:.1f}%")

print(f"\n💾 Output:")
print(f"   File: {OUTPUT_FILE}")
print(f"   Total rows: {total_saved}")
if os.path.exists(OUTPUT_FILE):
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"   File size: {file_size_mb:.2f} MB")

print("\n✨ Next steps:")
print("   1. Inspect the dataset: head -n 1 hypotheses_dataset_all.jsonl | jq")
print("   2. Count rows: wc -l hypotheses_dataset_all.jsonl")
print("   3. Run test suite: python3 test_qwen_code.py")

print("\n" + "=" * 80)
