#!/usr/bin/env bash
# Resumes the v3 experiment queue from where it stopped (see experiments/resume_v3.ps1).
#   bash experiments/resume_v3.sh                 # main plan
#   bash experiments/resume_v3.sh -Plan verify    # arguments are passed to resume_v3.ps1
set -eu
cd "$(dirname "$0")/.."
exec powershell.exe -NoProfile -ExecutionPolicy Bypass -File experiments/resume_v3.ps1 "$@"
