#!/usr/bin/env bash
# The services, the API and the web app in one terminal:  make start
set -euo pipefail
cd "$(dirname "$0")/.."
make up
trap 'trap - EXIT INT TERM; kill 0' EXIT INT TERM
make api &
make web
