#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
desktop=$(xdg-user-dir DESKTOP)
applications="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p -- "$desktop" "$applications"
launcher=$(mktemp --suffix=.desktop)
trap 'rm -f -- "$launcher"' EXIT
cat > "$launcher" <<ENTRY
[Desktop Entry]
Type=Application
Name=AuK Audio Editor
Comment=Edit speech and audio locally with AuK
Exec="$root/auk-gui"
Icon=audio-x-generic
Terminal=false
Categories=AudioVideo;Audio;
StartupNotify=true
ENTRY
desktop-file-validate "$launcher"
install -m 755 -- "$launcher" "$desktop/auk-local.desktop"
install -m 644 -- "$launcher" "$applications/auk-local.desktop"
printf '%s\n' "$desktop/auk-local.desktop" "$applications/auk-local.desktop"
