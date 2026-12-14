#!/bin/sh
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
exec "$root/live2d-forge" fetch-stage-extras --root "$root" "$@"
