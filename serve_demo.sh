#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (($#)); then
  exec ./observatory.sh --run "$1" "${@:2}"
fi
exec ./observatory.sh --demo
