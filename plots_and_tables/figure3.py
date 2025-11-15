import json
from collections import Counter

# --- CONFIGURATION ---
INPUT_FILE = "dataset_apps_with_granularity.jsonl"
# ---

print(f"--- Analyzing fault distribution in {INPUT_FILE} ---")

level_counter = Counter()
total_entries = 0

try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data_point = json.loads(line)
                level = data_point.get('oracle_granularity_level')
                
                if level:
                    level_counter[level] += 1
                    total_entries += 1
                
            except json.JSONDecodeError:
                pass # Ignore bad lines

    print(f"\n--- Fault Type Distribution (for RQ1 / Figure 3) ---")
    print(f"Total classified: {total_entries}")
    
    if total_entries > 0:
        for level, count in level_counter.items():
            percentage = (count / total_entries) * 100
            print(f"  - {level}: {count} entries ({percentage:.2f}%)")

except FileNotFoundError:
    print(f"Error: File not found: {INPUT_FILE}")