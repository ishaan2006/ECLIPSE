#!/usr/bin/env bash
# Run from a lane worktree root. Links gitignored shared assets (D029) so tests can run. Never `git add` these links.
set -euo pipefail
leader_root="/Users/ishaandixit/orca/workspaces/TIG1/soldierfish"
main_checkout="/Users/ishaandixit/TIG1"
ln -sfn "$leader_root/.venv" .venv
for shared_directory in third_party datasets CEdev; do ln -sfn "$main_checkout/$shared_directory" "$shared_directory"; done
mkdir -p build && ln -sfn "$main_checkout/build/P5-T01.1" build/P5-T01.1
echo "linked: .venv third_party datasets CEdev build/P5-T01.1"
