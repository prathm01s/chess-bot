#!/bin/bash
source .venv/bin/activate

# Get the timestamp from the first argument, or use a wildcard if not provided
TIMESTAMP=${1:-*}

for d in saved_sessions/*_${TIMESTAMP}; do
    if [ -d "$d" ]; then
        echo "============================================================"
        echo "Running Evaluation for: $d"
        echo "============================================================"
        python3 evaluate_sessions.py --session_dir "$d"
    fi
done
