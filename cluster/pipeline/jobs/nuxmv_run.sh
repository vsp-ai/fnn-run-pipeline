#!/bin/sh
# nuXmv job entry point (transferred with nuxmv_run.py; runs in the nuXmv image without the home mount).
exec python3 nuxmv_run.py "$@"
