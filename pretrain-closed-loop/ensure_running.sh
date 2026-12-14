#!/usr/bin/env bash
# Silent, idempotent auto-starter for the LLM Closed-Loop Workbench (port 8080).
# Safe to call from ~/.bashrc on every SSH / IDE connection (<5ms when already running).

pgrep -f "pretrain-closed-loop/backend/server.py" >/dev/null 2>&1 && exit 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/data/server.log"
mkdir -p "${SCRIPT_DIR}/data"

(
  flock -n 9 || exit 0
  pgrep -f "pretrain-closed-loop/backend/server.py" >/dev/null 2>&1 && exit 0
  setsid python3 "${SCRIPT_DIR}/backend/server.py" --port 8080 </dev/null >>"${LOG_FILE}" 2>&1 &
) 9>/tmp/llm_full_loop_8080.lock

exit 0
