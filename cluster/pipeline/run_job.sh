#!/bin/sh
# Entry point of every HTCondor job except nuXmv.
exec python3 "$(dirname "$0")/run_job.py" "$@"
