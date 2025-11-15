import json
import os
import sys
import traceback
from openai import OpenAI
from typing import List, Dict, Any, Optional

# --- 0. Environment & API Key Setup ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not set. The Classifier Agent will fail.")
    sys.exit(1)

try:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    print("OpenAI client for Classifier Agent initialized.")
except Exception as e:
    print(f"Failed to initialize OpenAI client: {e}")
    sys.exit(1)

# --- 1. The Classifier Agent (The new "Tool") ---

# This is the "brain" of our classifier.
CLASSIFIER_PROMPT_TEMPLATE = """
You are an expert AI agent fault analyst. Your task is to classify the *granularity level* of a reasoning fault.

I will provide the agent's full "thought" process (Hypotheses) and the "reason" for the bug (provided by an expert). You must classify the reason into one of three levels:

--- Granularity Levels ---
1.  **Prompt-Understanding**: A fundamental misunderstanding of the *entire* problem. The agent's *overall plan* (the list of "Plan Step:" items) is completely wrong or misses the core requirement.
2.  **Planning-Phase**: The overall plan is mostly correct, but one specific "Plan Step:" (a "component") is logically flawed, missing an edge case, or incorrect. This is a *design flaw* in one part of the plan.
3.  **Execution-Phase**: The plan and the specific "Plan Step:" were correct in *intent*, but the agent failed to *implement* it correctly in code during an "Executing step: ..." phase. This is a *code implementation flaw*.
---

Here is the data:

--- 1. Agent's Hypotheses (Thoughts) ---
{hypotheses}

--- 2. Expert Reasons for the Bug ---
Oracle Reason: "{oracle_reason}"
Qwen Reason: "{qwen_reason}"

--- YOUR TASK ---
Classify *both* reasons based on the Hypotheses. Respond *only* with a single, minified JSON object with two keys: "oracle_level" and "qwen_level".
The values must be *exactly* one of: "Prompt-Understanding", "Planning-Phase", or "Execution-Phase".

Example Output:
{{"oracle_level": "Execution-Phase", "qwen_level": "Planning-Phase"}}
"""

def call_classifier_agent(
    hypotheses: List[str], 
    oracle_reason: str, 
    qwen_reason: str
) -> Optional[Dict[str, str]]:
    """
    Calls our powerful "Classifier Agent" (GPT-4o) to get the granularity levels.
    """
    
    # Format the hypotheses for the prompt
    hyp_str = "\n".join(hypotheses)
    
    # Format the final prompt
    prompt = CLASSIFIER_PROMPT_TEMPLATE.format(
        hypotheses=hyp_str,
        oracle_reason=oracle_reason,
        qwen_reason=qwen_reason
    )
    
    system_prompt = "You are an expert fault analyst. You will output *only* a single, minified JSON object."
    
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o", # SOTA model for best classification
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"} # Force JSON output
        )
        
        response_text = completion.choices[0].message.content
        response_json = json.loads(response_text)
        
        # Validate the response keys and values
        valid_levels = {"Prompt-Understanding", "Planning-Phase", "Execution-Phase"}
        if (
            'oracle_level' in response_json and
            'qwen_level' in response_json and
            response_json['oracle_level'] in valid_levels and
            response_json['qwen_level'] in valid_levels
        ):
            return response_json
        else:
            print(f"  [!] Classifier returned invalid JSON: {response_text}")
            return None
        
    except Exception as e:
        print(f"  [!] Classifier Agent Error: {e}")
        print(traceback.format_exc())
        return None

# --- 2. The Main Automated ALD Pipeline ---

def main():
    """
    Main function to load the dataset, run the classifier,
    and calculate the Average Localization Depth (ALD).
    """
    # --- CONFIGURATION ---
    # This is your final, merged dataset file
    DATASET_FILE = "apps_dataset_with_qwen_analysis_fixed.jsonl"
    # This is the new file we'll create with the classifications
    OUTPUT_FILE = "dataset_apps_with_granularity.jsonl"
    # Set a limit for testing, or None to run all
    LIMIT = None
    # ---
    
    print(f"--- Starting Automated ALD Metric Calculation for {DATASET_FILE} ---")

    ald_matches = 0
    total_classified = 0
    
    try:
        f_in = open(DATASET_FILE, 'r', encoding='utf-8')
        f_out = open(OUTPUT_FILE, 'w', encoding='utf-8')

        for i, line in enumerate(f_in):
            if LIMIT and i >= LIMIT:
                print(f"\nReached test limit of {LIMIT}. Stopping.")
                break
                
            try:
                data_point = json.loads(line)
                task_id = data_point.get('task_id', 'unknown')
                print(f"\n--- Processing Task: {task_id} ({i+1}) ---")

                # 1. Get all the required data
                hypotheses = data_point.get('hypotheses', [])
                oracle_reason = data_point.get('oracle_reason', '')
                qwen_reason = data_point.get('qwen_reason', '')

                if not all([hypotheses, oracle_reason, qwen_reason]):
                    print(f"  [!] Skipping {task_id} (missing data).")
                    continue
                
                # 2. Call the Classifier Agent
                print(f"  [1/2] Calling Classifier Agent (GPT-4o) to get granularity...")
                levels = call_classifier_agent(hypotheses, oracle_reason, qwen_reason)
                
                if not levels:
                    print(f"  [!] Failed to classify {task_id}. Skipping.")
                    continue
                
                print(f"  [+] Classification: {levels}")
                
                # 3. Calculate ALD match
                total_classified += 1
                if levels['oracle_level'] == levels['qwen_level']:
                    ald_matches += 1
                    
                # 4. Save the new, enriched data point
                data_point['oracle_granularity_level'] = levels['oracle_level']
                data_point['qwen_granularity_level'] = levels['qwen_level']
                f_out.write(json.dumps(data_point) + "\n")
                
            except json.JSONDecodeError:
                print(f"Warning: Skipping line {i+1} (invalid JSON).")
            except Exception as e:
                print(f"Warning: Unhandled error on line {i+1}: {e}")

    except FileNotFoundError:
        print(f"Error: Dataset file not found at {DATASET_FILE}")
        return
    finally:
        if 'f_in' in locals():
            f_in.close()
        if 'f_out' in locals():
            f_out.close()

    if total_classified == 0:
        print("\nError: No data was successfully classified.")
        return

    # --- Calculate Final ALD ---
    
    average_localization_depth_rate = ald_matches / total_classified

    # --- Print Final Report ---
    print("\n--- FINAL RESULTS (from automated classification) ---")
    print(f"Total Erroneous Outputs Classified: {total_classified}")
    print("\n--- 3. Average Localization Depth (ALD) ---")
    print(f"  ALD (Granularity Match Rate): {average_localization_depth_rate * 100:.2f}%  ({ald_matches}/{total_classified})")
    print(f"\nEnriched dataset saved to: {OUTPUT_FILE}")
    print("--- Calculation Complete ---")


if __name__ == "__main__":
    main()