import json
import csv
import sys
import os

print("Starting conversion...", flush=True)

# input_path = 'clasifLLM/v2/artifacts/training_history_llm_v2.json'
# output_path = 'clasifLLM/v2/artifacts/training_history_llm_v2.csv'
input_path = 'clasifNN/improved_artifacts/training_history.json'
output_path = 'clasifNN/improved_artifacts/training_history.csv'


if not os.path.exists(input_path):
    print(f"Input file not found: {os.path.abspath(input_path)}")
    sys.exit(1)

try:
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not data:
        print("JSON file is empty.")
        sys.exit(1)

    headers = list(data[0].keys())

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)

    print(f"Successfully converted {input_path} to {output_path}")

except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)

