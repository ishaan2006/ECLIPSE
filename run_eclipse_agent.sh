#!/usr/bin/env bash
# Driver for the ECLIPSE autonomous agent.
# Relaunches Claude Code in non-interactive mode, one work-loop iteration per launch,
# until you create a file named STOP or the agent marks the project complete.
#
# Before the first run:
#   1. Run `claude --help` and confirm the flags used below exist in your version.
#   2. Unattended runs need a permission mode that does not stop to ask. Set it with
#      the CLAUDE_PERMISSION_FLAGS variable, for example:
#        export CLAUDE_PERMISSION_FLAGS="--dangerously-skip-permissions"
#      Only do this inside a repo you are comfortable letting the agent change freely.
set -euo pipefail

repository_root_directory="$(cd "$(dirname "$0")" && pwd)"
cd "$repository_root_directory"

session_log_directory="agent_state/session_logs"
idle_marker_file="agent_state/IDLE_WAITING_FOR_HUMAN"
project_complete_marker_file="agent_state/PROJECT_COMPLETE"
human_queue_file="agent_state/HUMAN_QUEUE.md"
seconds_to_wait_while_idle=1800
seconds_to_wait_after_failure=600
maximum_consecutive_failed_sessions=10
consecutive_failed_sessions=0

mkdir -p "$session_log_directory"

iteration_prompt='Read ECLIPSE_AGENT.md completely. Then perform exactly ONE iteration of the Autonomous Work Loop in section 5.2, starting at Step 1, finishing with the Session-End Checklist in section 14. Do not ask questions in chat; follow section 3. Then exit.'

while true; do
    if [ -f STOP ]; then
        echo "STOP file found. Exiting."
        exit 0
    fi
    if [ -f "$project_complete_marker_file" ]; then
        echo "Agent marked the project complete. Exiting."
        exit 0
    fi
    if [ -f "$idle_marker_file" ]; then
        # Resume only when the human has edited the queue since the agent went idle.
        if [ -f "$human_queue_file" ] && [ "$human_queue_file" -nt "$idle_marker_file" ]; then
            echo "Human queue updated. Resuming."
            rm -f "$idle_marker_file"
        else
            echo "$(date): agent idle, waiting for HUMAN_QUEUE.md updates."
            sleep "$seconds_to_wait_while_idle"
            continue
        fi
    fi

    session_log_file="$session_log_directory/session_$(date +%Y%m%d_%H%M%S).log"
    echo "$(date): starting session, log: $session_log_file"

    # shellcheck disable=SC2086
    if claude -p "$iteration_prompt" ${CLAUDE_PERMISSION_FLAGS:-} 2>&1 | tee "$session_log_file"; then
        consecutive_failed_sessions=0
    else
        consecutive_failed_sessions=$((consecutive_failed_sessions + 1))
        echo "$(date): session failed ($consecutive_failed_sessions in a row)."
        if [ "$consecutive_failed_sessions" -ge "$maximum_consecutive_failed_sessions" ]; then
            echo "Too many failed sessions in a row. Exiting so a human can look."
            exit 1
        fi
        sleep "$seconds_to_wait_after_failure"
    fi
    sleep 5
done
