#!/usr/bin/env bash
set -eu

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
local_python="$project_dir/.venv/bin/python"
capture_python="$project_dir/../../seniorProject/Capture/.venv/bin/python"

if [[ -n "${RECORDER_PYTHON:-}" ]]; then
    interpreter="$RECORDER_PYTHON"
elif [[ -x "$local_python" ]]; then
    interpreter="$local_python"
elif [[ -x "$capture_python" ]]; then
    interpreter="$capture_python"
else
    interpreter=/usr/bin/python3
fi

export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$interpreter" -m recorder.app "$@"
