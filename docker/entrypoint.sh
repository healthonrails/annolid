#!/usr/bin/env bash
set -euo pipefail

# Default to launching the Annolid GUI when no command is passed, or forward
# option flags (such as --version or --labels) directly to `annolid`.
# Explicit commands (e.g. `annolid-run list-models`, `python`, `bash`) run as-is.
if [ "$#" -eq 0 ]; then
    exec annolid
fi

if [ "${1#-}" != "$1" ]; then
    exec annolid "$@"
fi

exec "$@"
