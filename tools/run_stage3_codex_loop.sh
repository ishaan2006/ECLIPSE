#!/usr/bin/env bash
# Optional restart wrapper for the ECLIPSE Stage 3 Codex agent.
# Starts a fresh non-interactive Codex session each time the previous one ends, until the agent writes
# agent_state/IDLE_WAITING_FOR_HUMAN, or a file named STOP appears in the repository root.
# Each session resumes from agent_state/STAGE3_PROGRESS.md, so nothing is lost between sessions.
#
# Usage (from anywhere):  caffeinate -dimsu ~/TIG1/tools/run_stage3_codex_loop.sh
# Stop it:                touch ~/TIG1/STOP
set -u

repository_root_directory="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repository_root_directory"
export PATH="$repository_root_directory/CEdev/bin:$PATH"
export ECLIPSE_CODEX_LOOP=1

prompt_file="agent_state/STAGE3_CODEX_PROMPT.txt"
idle_marker_file="agent_state/IDLE_WAITING_FOR_HUMAN"
session_log_directory="agent_state/session_logs"
maximum_sessions=200
short_session_seconds=180
consecutive_short_sessions=0

mkdir -p "$session_log_directory"

# The owner starting this script means the agent should work, so clear an old idle marker once.
rm -f "$idle_marker_file"

for session_number in $(seq 1 "$maximum_sessions"); do
    if [ -f STOP ]; then echo "STOP file found. Exiting."; exit 0; fi
    if [ -f "$idle_marker_file" ]; then echo "Agent reports nothing left to do. Exiting."; exit 0; fi

    session_log_file="$session_log_directory/codex_$(date +%Y%m%d_%H%M%S).log"
    echo "$(date): starting Codex session $session_number, log $session_log_file"
    session_start_seconds=$(date +%s)
    codex exec --dangerously-bypass-approvals-and-sandbox "$(cat "$prompt_file")" > "$session_log_file" 2>&1
    session_exit_code=$?
    session_duration_seconds=$(( $(date +%s) - session_start_seconds ))
    echo "$(date): session $session_number ended with code $session_exit_code after ${session_duration_seconds}s"

    # A very short session usually means a usage limit or a startup error: back off instead of spinning.
    if [ "$session_duration_seconds" -lt "$short_session_seconds" ]; then
        consecutive_short_sessions=$((consecutive_short_sessions + 1))
        backoff_seconds=$(( 1800 * consecutive_short_sessions ))
        if [ "$backoff_seconds" -gt 7200 ]; then backoff_seconds=7200; fi
        echo "$(date): short session, waiting ${backoff_seconds}s (see $session_log_file)"
        sleep "$backoff_seconds"
    else
        consecutive_short_sessions=0
        sleep 30
    fi
done
echo "Reached $maximum_sessions sessions. Exiting."
