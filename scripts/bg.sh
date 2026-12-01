#!/usr/bin/env bash
# Run a job on the VM, detached from the SSH session, inside the project venv.
# The job writes <name>.log, and <name>.done with its exit code when it ends.
#
# Usage (on the VM): bash scripts/bg.sh <name> <command ...>
name=$1
shift
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
rm -f "$name.done"
# The braces send the output of every command in a chain to the log, not only the last one.
nohup setsid bash -c "{ $*; } > $name.log 2>&1; echo exit=\$? > $name.done" > /dev/null 2>&1 < /dev/null &
echo "started $name"
