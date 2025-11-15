## 📊 Dataset Overview

### Main Dataset: `apps_dataset_oracle_passed_only.jsonl`

The primary dataset contains 2,450 validated failure cases where:
- An LLM agent (Qwen 7B Coder) attempted to solve a competitive programming problem
- The agent's generated code failed test cases
- An Oracle Agent (GPT-4o) successfully debugged the code and provided ground-truth annotations

Each entry includes:
- **Problem Description**: Original APPS problem statement with examples and constraints
- **Agent Reasoning Log**: Complete hypothesis trace showing the agent's step-by-step reasoning process
- **Buggy Code**: The agent's generated Python solution that failed
- **Test Failure Details**: Input/output mismatches and error messages
- **Oracle Annotations**: 
  - `oracle_fixed_code`: Corrected version that passes all tests
  - `oracle_buggy_lines`: Line numbers containing bugs (ground truth)
  - `oracle_reason`: Root cause explanation of the logical flaw


## 🗂️ Dataset Files

### Core Dataset Files

- **`apps_dataset_oracle_passed_only.jsonl`** (Main Dataset)  
  2,450 validated reasoning failures with complete annotations
  
- **`apps_dataset_with_test_results.jsonl`**  
  Full dataset with test execution results (includes both passing and failing code)

- **`apps_dataset_with_qwen_analysis.jsonl`**  
  Extended dataset with self-debugging attempts by the original agent

### Intermediate Files

- **`apps_dataset.jsonl`**: Raw agent-generated code with reasoning traces
- **`apps_dataset_complete_with_oracle.jsonl`**: All oracle-annotated entries (before filtering)
- **`dataset_apps_with_granularity.jsonl`**: Dataset with additional metadata

### Key Scripts

- **`validator_qwen_gpt4o.py`**: Oracle-annotated pipeline for dataset generation
- **`test_qwen_code.py`**: Automated test runner for APPS problems
- **`qwen_self_debug.py`**: Self-debugging analysis (agent reflects on its own failures)
- **`oracle_validator.py`**: Oracle validation and annotation engine
- **`extract_oracle_passed.py`**: Filters dataset to only validated repairs

---

## 🔬 Dataset Format

Each entry in `apps_dataset_oracle_passed_only.jsonl` contains:

```json
{
  "task_id": 2361,
  "split": "train",
  "difficulty": "introductory",
  "prompt": "Original APPS problem statement...",
  "hypotheses": ["Hypothesis: Planning task...", "Observation: Plan created..."],
  "generated_code": "def solve():\n    ...",
  "test_status": "FAILED",
  "test_output": "Test failure details...",
  "oracle_fixed_code": "def solve():\n    # corrected code",
  "oracle_buggy_lines": [23, 25],
  "oracle_reason": "The loop counter was incremented incorrectly...",
  "oracle_test_status": "PASSED"
}
```

