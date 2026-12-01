#!/bin/bash
# Run the Nautilus train Job's script on the Vast instance with the Job's retry rule (vast/RUN-vast.md step 7):
# backoffLimit 3 = up to 4 attempts; the exit codes the Job's podFailurePolicy marks FailJob (2 10 13 14 15 18 19 20)
# and 0 end it at once; any other exit (a crash, 1, 16, 17 watchdog, 137) starts the script again, which resumes from
# ckpt.pt (MODE resume), as a retried pod would. Each attempt's console output goes to /root/afm/attempt-<n>.log.
set -u
[ -f /root/image-env.sh ] || { echo "ABORT: /root/image-env.sh missing (the create's --onstart-cmd did not run)"; exit 10; }
. /root/image-env.sh                      # the image's environment, saved quoted by export -p at instance start
set -a; . /root/afm/job-env.sh; set +a    # the Job's env, last, so it wins
for n in 1 2 3 4; do
  echo "=== attempt $n $(date -u)" | tee -a /root/afm/attempts.log
  bash /root/afm/job-script.sh > /root/afm/attempt-$n.log 2>&1 < /dev/null
  rc=$?
  echo "=== attempt $n exit $rc $(date -u)" | tee -a /root/afm/attempts.log
  case $rc in 0|2|10|13|14|15|18|19|20) exit $rc ;; esac
  sleep 30
done
echo "=== retries exhausted" | tee -a /root/afm/attempts.log
exit $rc
