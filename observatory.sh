#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

run=""
port=8000
no_browser=0
yes_mode=0
demo=0
while (($#)); do
  case "$1" in
    --run) run="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --no-browser) no_browser=1; shift ;;
    --yes) yes_mode=1; shift ;;
    --demo) demo=1; shift ;;
    -h|--help) echo "Usage: ./observatory.sh [--run PATH] [--port PORT] [--no-browser] [--yes] [--demo]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x .venv/bin/python ]]; then
  if ((yes_mode)); then
    python3 -m venv .venv
  else
    read -r -p "Create .venv and install pinned requirements? [Y/n] " answer
    [[ "$answer" =~ ^[Nn] ]] && exit 1
    python3 -m venv .venv
  fi
fi
.venv/bin/python -m pip install --quiet -r requirements.txt -r requirements-observatory.txt
mkdir -p build/ffn_observatory
if [[ -z "$run" ]]; then
  runs=()
  while IFS= read -r run_path; do runs+=("$run_path"); done < <(find build/ffn_observatory -mindepth 1 -maxdepth 3 -name manifest.json -print 2>/dev/null | sed 's#/manifest.json##' | sort)
  if ((${#runs[@]})); then
    printf 'Available runs:\n'; printf '  %s\n' "${runs[@]}"
  fi
  if ((!yes_mode)); then
    printf '1) Start empty\n2) Build the offline demo fixture\n'
    read -r -p 'Choose a run [1]: ' choice
    if [[ "$choice" == 2 ]]; then
      demo=1
    fi
  fi
  if ((!demo)) && ((!yes_mode)); then
    read -r -p "Enter a listed run path, or leave empty to start empty: " selected
    run="$selected"
  fi
fi
if ((demo)); then
  demo_root="build/ffn_observatory/demo"
  mkdir -p "$demo_root"
  fixture_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  fixture_path="$demo_root/fixture-$fixture_stamp"
  run_path="$demo_root/run-a-$fixture_stamp"
  .venv/bin/python -m tools.ffn_observatory.quickstart_fixture --output-directory "$fixture_path"
  .venv/bin/python -m tools.ffn_observatory collect \
    --adapter stage3-sequence \
    --config "$fixture_path/config.json" \
    --checkpoint "$fixture_path/state_a.pt" \
    --input "$fixture_path/records.jsonl" \
    --input-provenance "$fixture_path/input_provenance.json" \
    --output "$run_path" \
    --device cpu --epsilon 0 --batch-size 2
  run="$run_path"
fi
extra=()
((no_browser)) && extra+=(--no-browser)
if [[ -z "$run" ]]; then
  extra+=(--empty)
  run="build/ffn_observatory"
fi
exec env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -m tools.ffn_observatory.gui.launch --run "$run" --port "$port" "${extra[@]}"
