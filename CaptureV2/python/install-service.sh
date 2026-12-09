#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
unit=stereo-recorder.service
legacy_unit=capture-gui.service
power_rule=stereo-recorder-power
mount_rule=stereo-recorder-external-mount.rules

if [[ "$project_dir" != /home/team/Desktop/codexWork/python ]]; then
    printf 'This service is configured for /home/team/Desktop/codexWork/python.\n' >&2
    exit 1
fi

sudo -v
sudo /usr/sbin/visudo -c -f "$project_dir/systemd/$power_rule"
systemd-analyze verify "$project_dir/systemd/$unit"
sudo install -o root -g root -m 0440 \
    "$project_dir/systemd/$power_rule" "/etc/sudoers.d/$power_rule"
sudo install -o root -g root -m 0644 \
    "$project_dir/systemd/$mount_rule" "/etc/polkit-1/rules.d/$mount_rule"
sudo install -o root -g root -m 0644 \
    "$project_dir/systemd/$unit" "/etc/systemd/system/$unit"
sudo systemctl daemon-reload
sudo systemctl disable --now "$legacy_unit"
sudo systemctl enable "$unit"
sudo systemctl restart "$unit"
systemctl is-enabled "$unit"
