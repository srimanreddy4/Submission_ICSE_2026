#!/usr/bin/env python3
"""
Qwen Self-Debugging Analysis
=============================

This script takes the oracle-passed entries from apps_dataset_oracle_passed.jsonl
and asks the Qwen model (the same model that generated the buggy code) to analyze
its own mistakes by identifying buggy lines and explaining the reason.

The output will include both:
- Oracle's analysis (oracle_buggy_lines, oracle_reason) - ground truth from GPT-4o
- Qwen's self-analysis (qwen_buggy_lines, qwen_reason) - model's self-reflection

This allows comparison between expert debugging and self-debugging.

Usage:
    python qwen_self_debug.py

Output: apps_dataset_with_qwen_analysis.jsonl
"""

import json
import os
import re
import sys
import traceback
from typing import Optional, Tuple, Dict, Any
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Fix for large integer conversion in JSON
sys.set_int_max_str_digits(0)

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
INPUT_FILE = "apps_dataset_oracle_passed.jsonl"
OUTPUT_FILE = "apps_dataset_with_qwen_analysis.jsonl"

print("=" * 80)
print("QWEN SELF-DEBUGGING ANALYSIS")
print("=" * 80)

print(f"\n📋 Configuration:")
print(f"   Model: {MODEL_NAME}")
print(f"   Input file: {INPUT_FILE}")
print(f"   Output file: {OUTPUT_FILE}")

# Check if input file exists
if not os.path.exists(INPUT_FILE):
    print(f"\n❌ Error: Input file '{INPUT_FILE}' not found!")
    print(f"   Please run extract_oracle_passed.py first.")
    sys.exit(1)

# ============================================================================
# LOAD QWEN MODEL
# ============================================================================

print(f"\n🔧 Loading {MODEL_NAME}...")
print("   This may take a few minutes...")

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
# QWEN HELPER FUNCTION
# ============================================================================

def call_qwen_for_analysis(
    buggy_code: str,
    hypotheses: list,
    test_failure: str
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Calls Qwen to analyze the buggy code and identify the root cause.
    
    Returns:
        (analysis_json, raw_response)
        analysis_json: {"buggy_lines": [1, 2, 3], "reason": "..."}
        raw_response: The full text response from Qwen
    """
    
    # Format hypotheses for better context
    hypotheses_text = "\n".join([f"  {i+1}. {h}" for i, h in enumerate(hypotheses)])
    
    system_prompt = """You are an expert Python debugger analyzing your own code. You previously generated code that had bugs. Now you need to identify exactly which lines were buggy and explain why."""
    
    user_prompt = f"""You previously generated the following Python code based on a problem-solving plan:

--- YOUR PLANNING STEPS (HYPOTHESES) ---
{hypotheses_text}

--- YOUR GENERATED CODE ---
{buggy_code}

--- TEST FAILURE LOG ---
{test_failure}

--- YOUR TASK ---
Analyze your code and identify the bugs. Respond with ONLY a JSON object containing:
1. "buggy_lines": A list of line numbers (as integers) that contain bugs or incorrect logic
2. "reason": A single concise sentence explaining the root cause of the bug

Example response:
{{
    "buggy_lines": [12, 15],
    "reason": "The loop counter was incremented incorrectly, causing an off-by-one error."
}}

Respond ONLY with the JSON object, nothing else."""

    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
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
                max_new_tokens=1024,
                temperature=0.3,  # Lower temperature for more focused analysis
                top_p=0.9,
                do_sample=True
            )
        
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        response = response.strip()
        
        # Try to extract JSON from response
        # Method 1: Direct JSON parse
        try:
            analysis_json = json.loads(response)
            if 'buggy_lines' in analysis_json and 'reason' in analysis_json:
                return analysis_json, response
        except json.JSONDecodeError:
            pass
        
        # Method 2: Find JSON pattern in response
        json_match = re.search(r'\{\s*"buggy_lines"\s*:.*?"reason"\s*:.*?\}', response, re.DOTALL)
        if json_match:
            try:
                analysis_json = json.loads(json_match.group(0))
                if 'buggy_lines' in analysis_json and 'reason' in analysis_json:
                    return analysis_json, response
            except json.JSONDecodeError:
                pass
        
        # Method 3: Extract fields individually
        buggy_lines = []
        reason = ""
        
        buggy_lines_match = re.search(r'"buggy_lines"\s*:\s*\[([\d,\s]+)\]', response)
        if buggy_lines_match:
            try:
                buggy_lines = [int(x.strip()) for x in buggy_lines_match.group(1).split(',') if x.strip()]
            except:
                pass
        
        reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', response)
        if reason_match:
            reason = reason_match.group(1)
        
        if buggy_lines or reason:
            return {"buggy_lines": buggy_lines, "reason": reason}, response
        
        # Failed to parse
        return None, response
        
    except Exception as e:
        print(f"  [!] Qwen Error: {e}")
        return None, str(e)

# ============================================================================
# MAIN PROCESSING LOOP
# ============================================================================

print("\n" + "=" * 80)
print("STARTING QWEN SELF-ANALYSIS")
print("=" * 80)

# Load all entries
print(f"\n🔄 Loading entries from {INPUT_FILE}...")
all_entries = []
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            all_entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue

print(f"✅ Loaded {len(all_entries)} entries")

# Statistics
total_processed = 0
total_success = 0
total_failed = 0

# Process each entry
with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
    for entry in tqdm(all_entries, desc="Qwen self-analysis", unit="problem"):
        try:
            task_id = entry.get('task_id')
            split = entry.get('split', 'train')
            
            # Extract required fields
            buggy_code = entry.get('generated_code', '')
            hypotheses = entry.get('hypotheses', [])
            test_failure = entry.get('test_output', '')
            
            if not buggy_code or not test_failure:
                tqdm.write(f"⚠️  Task {task_id} ({split}): Missing required fields. Skipping.")
                total_failed += 1
                continue
            
            # Call Qwen for self-analysis
            analysis_json, raw_response = call_qwen_for_analysis(
                buggy_code, 
                hypotheses, 
                test_failure
            )
            
            if analysis_json:
                # Add Qwen's analysis to the entry
                entry['qwen_buggy_lines'] = analysis_json.get('buggy_lines', [])
                entry['qwen_reason'] = analysis_json.get('reason', '')
                entry['qwen_raw_response'] = raw_response
                total_success += 1
            else:
                # Failed to parse, but save the raw response
                entry['qwen_buggy_lines'] = []
                entry['qwen_reason'] = ''
                entry['qwen_raw_response'] = raw_response
                entry['qwen_parse_failed'] = True
                tqdm.write(f"⚠️  Task {task_id} ({split}): Failed to parse Qwen response.")
                total_failed += 1
            
            # Write to output file immediately
            out_f.write(json.dumps(entry) + "\n")
            out_f.flush()
            total_processed += 1
            
            # Periodic updates
            if total_processed % 50 == 0:
                success_rate = (total_success / total_processed * 100) if total_processed > 0 else 0
                tqdm.write(f"\n✅ Milestone: {total_processed} processed, {total_success} successful ({success_rate:.1f}%)")
            
        except Exception as e:
            tqdm.write(f"⚠️  UNHANDLED ERROR processing task {task_id}: {e}")
            traceback.print_exc()
            total_failed += 1
            continue

# ============================================================================
# FINAL STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("QWEN SELF-ANALYSIS COMPLETE")
print("=" * 80)

print(f"\n📊 Overall Statistics:")
print(f"   Total processed: {total_processed}")
print(f"   Successfully analyzed: {total_success} ({total_success/total_processed*100:.1f}%)")
print(f"   Failed to parse: {total_failed}")

print(f"\n💾 Output:")
print(f"   File: {OUTPUT_FILE}")
if os.path.exists(OUTPUT_FILE):
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"   File size: {file_size_mb:.2f} MB")

print(f"\n✨ Next steps:")
print(f"   1. Compare analyses: Check oracle_buggy_lines vs qwen_buggy_lines")
print(f"   2. Measure agreement: Calculate overlap between oracle and Qwen")
print(f"   3. Analyze patterns: See where self-debugging succeeds/fails")

print("\n" + "=" * 80)
