#!/bin/sh
exec node "$(dirname "$0")/fetch_stage_extras.mjs" "$@"
