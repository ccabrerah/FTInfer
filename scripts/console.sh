#!/usr/bin/env bash
# The fti console: pick a downloaded model, get settings for this machine, start/stop the server, watch it live.
cd "$(dirname "$0")/.." && exec python3 tools/fti_console.py "$@"
