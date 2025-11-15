import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from typing import Dict, Any, Optional, List, Tuple
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm

# --- 0. IMPORTS & SETUP ---
# (Make sure you have installed: pip install datasets openai)

# Fix for large integer conversion in JSON
sys.set_int_max_str_digits(0)  # 0 = unlimited

# --- Environment & API Key Setup ---
# Set your OpenAI API key here
 # Replace with your actual API key

if not OPENAI_API_KEY or OPENAI_API_KEY == "your-api-key-here":
    print("Error: Please set your OpenAI API key in the OPENAI_API_KEY variable.")
    sys.exit(1)

try:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    print("OpenAI client initialized successfully.")
except Exception as e:
    print(f"Failed to initialize OpenAI client: {e}")
    sys.exit(1)


# --- 1. THE ORACLE (MODEL B) ---

def call_openai_oracle(buggy_code: str, test_failure: str) -> Tuple[Optional[str], Optional[dict]]:
    """
    Calls Model B (GPT-4o) to act as the oracle.
    Returns (fixed_code, ground_truth_json)
    """
    system_prompt = "You are an expert Python debugger. You will be given a buggy Python script and the failing test case (input/output/error). Your task is to provide a corrected version of the code and a JSON object explaining the root cause."
    
    # The 'test_output' or 'test_details' from the JSON is perfect for this
    user_prompt = f"""
    --- BUGGY SCRIPT ---
    {buggy_code}
    
    --- FAILED TEST CASE LOG ---
    {test_failure}
    
    --- YOUR TASK ---
    1.  Provide the complete, corrected Python script, enclosed in ```python ... ``` tags.
    2.  Provide a single JSON object with two keys:
        - "buggy_lines": A list of line numbers (as integers) in the *original* buggy script that are incorrect.
        - "reason": A one-sentence explanation of the *logical flaw* (the root cause).
        
    Respond *only* with the corrected code, followed by the JSON object.
    
    Example Response:
    ```python
    # Corrected script here
    x = int(input())
    print(x + 1)
    ```
    {{
        "buggy_lines": [3],
        "reason": "The original script was reading as a string, not an integer."
    }}
    """
    
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o",  # Best OpenAI model (GPT-4o)
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        
        response_text = completion.choices[0].message.content
        fixed_code = None
        ground_truth_json = None
        
        # 1. Extract the code
        code_match = re.search(r"```python\n(.*?)\n```", response_text, re.DOTALL)
        if code_match:
            fixed_code = code_match.group(1).strip()
        else:
            # Fallback if no markdown tags
            if "{" not in response_text:
                fixed_code = response_text.strip() # Assume entire response is code
            else:
                fixed_code = response_text.split('{', 1)[0].strip()

        # 2. Extract the JSON
        json_match = re.search(r"\{\s*\"buggy_lines\".*?\}", response_text, re.DOTALL)
        if json_match:
            try:
                ground_truth_json = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                print("  [!] Oracle Error: Failed to parse generated JSON.")
                return None, None
        
        if not fixed_code or not ground_truth_json:
            print(f"  [!] Oracle Error: Failed to parse response text: {response_text[:100]}...")
            return None, None
            
        return fixed_code, ground_truth_json
        
    except Exception as e:
        print(f"  [!] OpenAI API Error: {e}")
        return None, None


# --- 2. THE VALIDATOR (TEST RUNNER) ---
# This is the test runner for APPS (stdin/stdout)
# It's crucial for validating Model B's fix.

def run_test_suite_apps(code_to_test: str, input_output_json) -> Tuple[str, str, int, int, List[dict]]:
    """
    Runs the generated script against APPS (stdin/stdout) test cases.
    Returns (status, output, passed_count, total_count, test_results)
    Status: "PASSED", "FAILED", "SYNTAX_ERROR", "RUNTIME_ERROR", "NO_TESTS"
    """
    # Handle both string and already-parsed formats
    if isinstance(input_output_json, str):
        try:
            test_cases = json.loads(input_output_json)
        except json.JSONDecodeError:
            return "RUNTIME_ERROR", "Failed to parse input_output JSON.", 0, 0, []
    else:
        test_cases = input_output_json

    # Handle both dict and list formats
    if isinstance(test_cases, dict):
        if 'inputs' in test_cases and 'outputs' in test_cases:
            inputs = test_cases['inputs']
            outputs = test_cases['outputs']
            test_cases = [{'input': inp, 'output': out} for inp, out in zip(inputs, outputs)]
        else:
            return "RUNTIME_ERROR", f"Unexpected test case format (dict): {list(test_cases.keys())}", 0, 0, []
    
    if not test_cases or len(test_cases) == 0:
        return "NO_TESTS", "No test cases provided.", 0, 0, []

    try:
        # Write code to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.py') as f:
            f.write(code_to_test)
            temp_file_path = f.name
        
        # Check for syntax errors first
        syntax_check = subprocess.run(
            [sys.executable, "-m", "py_compile", temp_file_path],
            capture_output=True, text=True, timeout=5
        )
        if syntax_check.returncode != 0:
            return "SYNTAX_ERROR", syntax_check.stderr, 0, len(test_cases), []
            
        # Run tests one by one - CONTINUE THROUGH ALL TESTS
        passed_tests = 0
        total_tests = len(test_cases)
        test_results = []  # Store detailed results for each test case
        first_error = None
        
        for i, case in enumerate(test_cases):
            test_result = {
                "test_number": i + 1,
                "status": "UNKNOWN",
                "input": None,
                "expected": None,
                "actual": None,
                "error": None
            }
            
            # Handle different test case formats
            if isinstance(case, str):
                try:
                    case = json.loads(case)
                except Exception as e:
                    test_result["status"] = "PARSE_ERROR"
                    test_result["error"] = f"Cannot parse test case: {str(e)}"
                    test_results.append(test_result)
                    if not first_error:
                        first_error = ("RUNTIME_ERROR", f"Test {i+1}: Parse error")
                    continue
            
            if not isinstance(case, dict):
                test_result["status"] = "FORMAT_ERROR"
                test_result["error"] = f"Test case is not a dict. Type: {type(case)}"
                test_results.append(test_result)
                if not first_error:
                    first_error = ("RUNTIME_ERROR", f"Test {i+1}: Invalid format")
                continue
            
            if 'input' not in case or 'output' not in case:
                test_result["status"] = "FORMAT_ERROR"
                test_result["error"] = f"Missing 'input' or 'output'. Keys: {list(case.keys())}"
                test_results.append(test_result)
                if not first_error:
                    first_error = ("RUNTIME_ERROR", f"Test {i+1}: Missing keys")
                continue
            
            # Handle input being either a string or a list
            input_data = case['input']
            if isinstance(input_data, list):
                input_str = '\n'.join(str(item) for item in input_data)
            else:
                input_str = str(input_data)
            
            # Handle output being either a string or a list
            output_data = case['output']
            if isinstance(output_data, list):
                expected_output = '\n'.join(str(item) for item in output_data)
            else:
                expected_output = str(output_data).strip().replace('\r\n', '\n')
            
            test_result["input"] = input_str
            test_result["expected"] = expected_output
            
            try:
                process = subprocess.run(
                    [sys.executable, temp_file_path],
                    input=input_str,
                    capture_output=True,
                    text=True,
                    timeout=10  # 10-second timeout per test case
                )
                
                actual_output = process.stdout.strip().replace('\r\n', '\n')
                test_result["actual"] = actual_output
                
                if process.returncode != 0:
                    test_result["status"] = "RUNTIME_ERROR"
                    test_result["error"] = process.stderr
                    test_results.append(test_result)
                    if not first_error:
                        first_error = ("RUNTIME_ERROR", f"Test {i+1}: Runtime error")
                    continue

                # Normalize whitespace: strip trailing spaces from each line
                def normalize_output(text):
                    return '\n'.join(line.rstrip() for line in text.split('\n'))
                
                actual_normalized = normalize_output(actual_output)
                expected_normalized = normalize_output(expected_output)

                if actual_normalized != expected_normalized:
                    test_result["status"] = "WRONG_ANSWER"
                    test_results.append(test_result)
                    if not first_error:
                        first_error = ("FAILED", f"Test {i+1}: Wrong answer")
                    continue
                
                # Test passed!
                test_result["status"] = "PASSED"
                test_results.append(test_result)
                passed_tests += 1
            
            except subprocess.TimeoutExpired:
                test_result["status"] = "TIMEOUT"
                test_result["error"] = "Time limit exceeded (10s)"
                test_results.append(test_result)
                if not first_error:
                    first_error = ("RUNTIME_ERROR", f"Test {i+1}: Timeout")
                continue

        # Determine overall status
        if passed_tests == total_tests:
            summary = f"All {total_tests} test cases passed."
            return "PASSED", summary, passed_tests, total_tests, test_results
        elif passed_tests == 0:
            failed_summary = "\n".join([
                f"Test {r['test_number']}: {r['status']}" + 
                (f" - {r['error'][:100]}" if r.get('error') else "")
                for r in test_results
            ])
            summary = f"All tests failed (0/{total_tests}):\n{failed_summary}"
            return "FAILED", summary, passed_tests, total_tests, test_results
        else:
            failed_tests = [r for r in test_results if r['status'] != 'PASSED']
            failed_summary = "\n".join([
                f"Test {r['test_number']}: {r['status']}" +
                (f" - {r['error'][:100]}" if r.get('error') else "")
                for r in failed_tests[:5]
            ])
            if len(failed_tests) > 5:
                failed_summary += f"\n... and {len(failed_tests) - 5} more failed tests"
            
            summary = f"Partial Success: Passed {passed_tests}/{total_tests} tests\n\nFailed tests:\n{failed_summary}"
            return "FAILED", summary, passed_tests, total_tests, test_results

    except Exception as e:
        return "RUNTIME_ERROR", f"Failed to run subprocess: {e}\n{traceback.format_exc()}", 0, len(test_cases) if isinstance(test_cases, list) else 0, []
    finally:
        if 'temp_file_path' in locals() and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# --- 3. THE REPAIR PIPELINE (MAIN) ---

def main():
    # --- Configuration ---
    INPUT_FILE = "apps_dataset_with_test_results.jsonl" 
    OUTPUT_FILE = "apps_dataset_complete_with_oracle.jsonl"
    DATASET_NAME = "codeparrot/apps"
    # ---------------------

    print("=" * 80)
    print("DATASET REPAIR PIPELINE WITH ORACLE (GPT-4o)")
    print("=" * 80)
    
    print(f"\n📋 Configuration:")
    print(f"   Input file: {INPUT_FILE}")
    print(f"   Output file: {OUTPUT_FILE}")
    print(f"   Dataset: {DATASET_NAME}")
    
    # Check if input file exists
    if not os.path.exists(INPUT_FILE):
        print(f"\n❌ Error: Input file '{INPUT_FILE}' not found!")
        print(f"   Please run test_code.py first to generate the dataset.")
        sys.exit(1)
    
    # 1. Load the *original* APPS dataset to get a map of test suites.
    print(f"\n🔄 Loading APPS dataset from Hugging Face (for test suite lookup)...")
    try:
        dataset = load_dataset(DATASET_NAME)
        
        # Create a dictionary mapping: (task_id, split) -> input_output_json_string
        test_suite_map = {}
        for split in ['train', 'test']:
            for problem in dataset[split]:
                task_id = problem['problem_id']
                input_output = problem['input_output']
                test_suite_map[(task_id, split)] = input_output
        
        print(f"✅ Created lookup map for {len(test_suite_map)} APPS test suites.")
    except Exception as e:
        print(f"❌ Fatal Error: Failed to load APPS dataset from Hugging Face. {e}")
        print("   Make sure you have an internet connection and 'datasets' installed.")
        return

    # 2. Open the input and output files
    try:
        f_in = open(INPUT_FILE, 'r', encoding='utf-8')
    except FileNotFoundError:
        print(f"❌ Fatal Error: Input file not found: {INPUT_FILE}")
        return
        
    f_out = open(OUTPUT_FILE, 'w', encoding='utf-8')
    
    total_processed = 0
    total_failed = 0
    total_repaired = 0
    total_skipped = 0

    # 3. Load all entries first
    print(f"\n🔄 Loading entries from {INPUT_FILE}...")
    all_entries = []
    for line in f_in:
        try:
            all_entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    f_in.close()
    
    # Filter only failed entries
    failed_entries = [e for e in all_entries if e.get("test_status") == "FAILED"]
    print(f"✅ Loaded {len(all_entries)} total entries")
    print(f"✅ Found {len(failed_entries)} failed entries to repair")
    
    print("\n" + "=" * 80)
    print("STARTING REPAIR PROCESS")
    print("=" * 80)
    
    # 4. Process each failed entry
    for data_point in tqdm(failed_entries, desc="Repairing failed code", unit="problem"):
        try:
            task_id = data_point['task_id']
            split = data_point.get('split', 'train')
            total_processed += 1
            total_failed += 1
            
            # 1. Get the buggy code and failure log
            buggy_code = data_point.get("generated_code")
            
            # Use 'test_output' as the summary for the oracle
            test_failure_log = data_point.get("test_output") 
            # If 'test_output' is simple, use 'test_details'
            if not test_failure_log or test_failure_log.startswith("All tests failed"):
                 test_failure_log = json.dumps(data_point.get("test_details", "No details"))

            if not buggy_code or not test_failure_log:
                tqdm.write(f"⚠️  Task {task_id} ({split}): Missing 'generated_code' or 'test_output'. Skipping.")
                total_skipped += 1
                continue

            # 2. Call Model B (Oracle) to get fix and ground truth
            fixed_code, ground_truth_json = call_openai_oracle(buggy_code, test_failure_log)
            
            if not fixed_code or not ground_truth_json:
                tqdm.write(f"⚠️  Task {task_id} ({split}): Oracle failed to provide fix. Skipping.")
                total_skipped += 1
                continue

            # 3. Validate Model B's fix using the *real* test suite
            lookup_key = (task_id, split)
            if lookup_key not in test_suite_map:
                tqdm.write(f"⚠️  Task {task_id} ({split}): Test suite not found. Skipping.")
                total_skipped += 1
                continue
            
            full_test_suite_json = test_suite_map[lookup_key]
            oracle_status, oracle_output, oracle_passed, oracle_total, oracle_test_details = run_test_suite_apps(fixed_code, full_test_suite_json)
            
            # Save the data point regardless of whether oracle fix passed or failed
            # This allows you to see what GPT-4o attempted even if it didn't fully work
            data_point['oracle_fixed_code'] = fixed_code
            data_point['oracle_buggy_lines'] = ground_truth_json.get('buggy_lines', [])
            data_point['oracle_reason'] = ground_truth_json.get('reason', '')
            data_point['oracle_test_status'] = oracle_status
            data_point['oracle_test_output'] = oracle_output
            data_point['oracle_tests_passed'] = oracle_passed
            data_point['oracle_tests_total'] = oracle_total
            data_point['oracle_test_details'] = oracle_test_details
            
            f_out.write(json.dumps(data_point) + "\n")
            f_out.flush()
            
            if oracle_status == "PASSED":
                total_repaired += 1
            else:
                tqdm.write(f"⚠️  Task {task_id} ({split}): Oracle fix validation: {oracle_status} ({oracle_passed}/{oracle_total} tests). Saved anyway.")
                total_skipped += 1
            
            # Periodic updates
            if total_processed % 50 == 0:
                repair_rate = (total_repaired / total_processed * 100) if total_processed > 0 else 0
                tqdm.write(f"\n✅ Milestone: {total_processed} processed, {total_repaired} repaired ({repair_rate:.1f}%)")
            
        except json.JSONDecodeError:
            tqdm.write("⚠️  Skipping a line (invalid JSON).")
        except Exception as e:
            tqdm.write(f"⚠️  UNHANDLED ERROR processing task {task_id}: {e}")
            total_skipped += 1
            continue
            
    # 5. Clean up
    f_out.close()
    
    print("\n" + "=" * 80)
    print("REPAIR PIPELINE FINISHED")
    print("=" * 80)
    
    print(f"\n📊 Overall Statistics:")
    print(f"   Total failed entries: {total_failed}")
    print(f"   Successfully processed: {total_processed}")
    print(f"   Successfully repaired: {total_repaired} ({total_repaired/total_processed*100:.1f}%)")
    print(f"   Skipped (errors): {total_skipped}")
    
    print(f"\n💾 Output:")
    print(f"   File: {OUTPUT_FILE}")
    if os.path.exists(OUTPUT_FILE):
        file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
        print(f"   File size: {file_size_mb:.2f} MB")
    
    print(f"\n✨ Next steps:")
    print(f"   1. Analyze repaired code: grep '\"oracle_test_status\": \"PASSED\"' {OUTPUT_FILE} | wc -l")
    print(f"   2. Extract buggy lines: grep '\"oracle_buggy_lines\"' {OUTPUT_FILE}")
    print(f"   3. Use for training: Each entry has buggy code + fixed code + ground truth annotations")
    
    print("\n" + "=" * 80)


# --- 4. SCRIPT EXECUTION ---
if __name__ == "__main__":
    main()
