#!/usr/bin/env python3
"""
Extract entries with oracle_test_status == "PASSED" from a JSONL file.

Usage:
    python extract_oracle_passed.py \
        --input apps_dataset_complete_with_oracle.jsonl \
        --passed-out apps_dataset_oracle_passed.jsonl \
        --other-out apps_dataset_oracle_notpassed.jsonl

The script writes the passed entries to `--passed-out`. If `--other-out` is provided,
non-passed entries are written there as well.
"""
import sys
import os
import json
import argparse

# Allow parsing of very large integers if present in JSON fields
try:
    sys.set_int_max_str_digits(0)
except Exception:
    # Older Python versions may not have this; ignore if unavailable
    pass


def parse_args():
    p = argparse.ArgumentParser(description="Extract oracle-passed entries from a JSONL dataset")
    p.add_argument("--input", "-i", default="apps_dataset_complete_with_oracle.jsonl", help="Input JSONL file")
    p.add_argument("--passed-out", "-p", default="apps_dataset_oracle_passed.jsonl", help="Output JSONL file for passed entries")
    p.add_argument("--other-out", "-o", default=None, help="Optional output JSONL file for non-passed entries")
    p.add_argument("--show-sample", "-s", type=int, default=5, help="Show up to N sample task_ids for passed entries")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        sys.exit(2)

    total = 0
    passed_count = 0
    other_count = 0
    passed_samples = []

    with open(args.input, 'r', encoding='utf-8') as fin, \
         open(args.passed_out, 'w', encoding='utf-8') as fout_passed:

        fout_other = open(args.other_out, 'w', encoding='utf-8') if args.other_out else None

        try:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    entry = json.loads(line)
                except Exception as e:
                    # Skip malformed lines but report at the end
                    print(f"Warning: failed to parse JSON on line {total}: {e}")
                    continue

                status = entry.get('oracle_test_status')
                if status == 'PASSED':
                    fout_passed.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    passed_count += 1
                    if len(passed_samples) < args.show_sample:
                        # collect a simple identifier
                        passed_samples.append(entry.get('task_id', entry.get('id', None)))
                else:
                    if fout_other:
                        fout_other.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    other_count += 1
        finally:
            if fout_other:
                fout_other.close()

    print("Extraction complete")
    print(f"  Input file: {args.input}")
    print(f"  Passed out: {args.passed_out}")
    if args.other_out:
        print(f"  Other out: {args.other_out}")
    print(f"  Total entries processed: {total}")
    print(f"  Passed: {passed_count}")
    print(f"  Not passed/written to other: {other_count}")
    if passed_samples:
        print(f"  Sample passed task_ids: {passed_samples}")


if __name__ == '__main__':
    main()
