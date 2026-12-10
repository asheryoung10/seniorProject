#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
unit=stereo-recorder.service
legacy_unit=capture-gui.service
power_rule=stereo-recorder-power
mount_rule=stereo-recorder-external-mount.rules

unit_template="$project_dir/systemd/$unit"
# systemd-analyze validates files by their unit-type extension.
rendered_unit="$(mktemp --suffix=.service)"
trap 'rm -f "$rendered_unit"' EXIT

# systemd unit directives require absolute paths.  Render this template at
# install time so the project can live anywhere on the Pi.
python3 - "$unit_template" "$rendered_unit" "$project_dir" <<'PY'
from pathlib import Path
import sys

template, destination, project_dir = map(Path, sys.argv[1:])
contents = template.read_text(encoding="utf-8")
if "@PROJECT_DIR@" not in contents:
    raise SystemExit("service template is missing @PROJECT_DIR@")
destination.write_text(contents.replace("@PROJECT_DIR@", str(project_dir)), encoding="utf-8")
PY

sudo -v
sudo /usr/sbin/visudo -c -f "$project_dir/systemd/$power_rule"
systemd-analyze verify "$rendered_unit"
sudo install -o root -g root -m 0440 \
    "$project_dir/systemd/$power_rule" "/etc/sudoers.d/$power_rule"
sudo install -o root -g root -m 0644 \
    "$project_dir/systemd/$mount_rule" "/etc/polkit-1/rules.d/$mount_rule"
sudo install -o root -g root -m 0644 \
    "$rendered_unit" "/etc/systemd/system/$unit"
sudo systemctl daemon-reload
sudo systemctl disable --now "$legacy_unit"
sudo systemctl enable "$unit"
sudo systemctl restart "$unit"
systemctl is-enabled "$unit"
