#!/bin/bash
# Stand-in for run_task.sh in retry_test.sub: prints the machine and exits with the status given (86: GPU fault).
echo "attempt on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC'), job ad:"
grep -E '^(NumJobStarts|MachineAttrMachine[0-9]) ' "${_CONDOR_JOB_AD}"
sleep 20
exit "$1"
