import json
from typing import List, Dict, Any, Set

def calculate_set_metrics(predicted_set: Set[int], actual_set: Set[int]) -> Dict[str, float]:
    """
    Calculates Precision, Recall, and F1-Score for two sets of line numbers.
    """
    if not actual_set:
        # Ground truth has no buggy lines.
        # If prediction is also empty, it's perfect (1.0).
        # If prediction is not empty, it's all false positives (0.0).
        if not predicted_set:
            return {"precision": 1.0, "recall": 1.0, "f1_score": 1.0}
        else:
            return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}

    if not predicted_set:
        # Prediction is empty, but ground truth is not.
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}

    true_positives = len(predicted_set.intersection(actual_set))
    
    precision = true_positives / len(predicted_set)
    recall = true_positives / len(actual_set)
    
    if (precision + recall) == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)
        
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }

def main():
    """
    Main function to load the dataset and calculate all metrics.
    """
    # --- CONFIGURATION ---
    # Update this to the name of your final, merged dataset file
    DATASET_FILE = "/home/xiaofeng/projects/SET/apps_dataset_with_qwen_analysis_fixed.jsonl" 
    # ---

    print(f"--- Starting Final Metric Calculation for {DATASET_FILE} ---")

    all_metrics = []
    rcir_hits_strict = 0
    rcir_hits_lenient = 0
    total_entries = 0

    try:
        with open(DATASET_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data_point = json.loads(line)
                    total_entries += 1
                    
                    # 1. Get Prediction vs. Ground Truth sets
                    # We get the 'qwen_' keys (your tool's prediction)
                    pred_lines = set(data_point.get('qwen_buggy_lines', []))
                    
                    # We get the 'oracle_' keys (the ground truth)
                    true_lines = set(data_point.get('oracle_buggy_lines', []))
                    
                    if not true_lines:
                        # This was a data point where the oracle found no buggy lines?
                        # This might indicate a problem with the oracle run, but we'll
                        # handle it gracefully.
                        if not pred_lines:
                            rcir_hits_strict += 1
                            rcir_hits_lenient += 1
                        continue # Skip metric calculation if no ground truth

                    # 2. Calculate Precision, Recall, F1 for this entry
                    metrics = calculate_set_metrics(pred_lines, true_lines)
                    all_metrics.append(metrics)
                    
                    # 3. Check for RCIR (Strict)
                    if pred_lines == true_lines:
                        rcir_hits_strict += 1
                        
                    # 4. Check for RCIR (Lenient / Hit Rate)
                    if pred_lines.intersection(true_lines):
                        rcir_hits_lenient += 1
                        
                except json.JSONDecodeError:
                    print(f"Warning: Skipping a line (invalid JSON).")
                    
    except FileNotFoundError:
        print(f"Error: Dataset file not found at {DATASET_FILE}")
        return
    except Exception as e:
        print(f"An error occurred: {e}")
        return

    if total_entries == 0:
        print("Error: No data was processed. Is the file empty?")
        return

    # --- Calculate Final Averages ---
    
    # Root Cause Identification Rate (RCIR)
    rcir_strict_rate = rcir_hits_strict / total_entries
    rcir_lenient_rate = rcir_hits_lenient / total_entries
    
    # Average Granularity Metrics
    avg_precision = sum(m['precision'] for m in all_metrics) / len(all_metrics)
    avg_recall = sum(m['recall'] for m in all_metrics) / len(all_metrics)
    avg_f1 = sum(m['f1_score'] for m in all_metrics) / len(all_metrics)

    # --- Print Final Report ---
    print("\n--- FINAL RESULTS ---")
    print(f"Total Erroneous Outputs Analyzed: {total_entries}")
    print("\n--- 1. Root Cause Identification Rate (RCIR) ---")
    print(f"  Strict RCIR (Exact Match):  {rcir_strict_rate * 100:.2f}%  ({rcir_hits_strict}/{total_entries})")
    print(f"  Lenient RCIR (Hit Rate):    {rcir_lenient_rate * 100:.2f}%  ({rcir_hits_lenient}/{total_entries})")

    print("\n--- 2. Granularity Metrics (Code-Line-Level) ---")
    print(f"  Average Precision: {avg_precision:.4f}")
    print(f"  Average Recall:    {avg_recall:.4f}")
    print(f"  Average F1-Score:  {avg_f1:.4f}")
    print("\n--- Calculation Complete ---")


if __name__ == "__main__":
    main()