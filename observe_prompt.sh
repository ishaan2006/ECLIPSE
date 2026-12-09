#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -eq 0 ]; then
  echo "Usage: ./observe_prompt.sh \"<your prompt>\" [--serve]"
  echo "Example: ./observe_prompt.sh \"Can you compute 25 * 4?\" --serve"
  exit 1
fi

PYTHONPATH=. .venv/bin/python tools/observe_prompt.py "$@"
