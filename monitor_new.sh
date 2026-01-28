#!/usr/bin/env bash
# monitor_resubmit_not_twin.sh
# Submits a set of jobs and keeps monitoring them; whenever a job ends in TIMEOUT, it is re-submitted.
# Run from the repository root (so the relative paths below are valid).

set -euo pipefail

# ----------------------------
# 0) Set up logging
# ----------------------------
# Create logs directory if it doesn't exist
mkdir -p logs

# Generate log file name with timestamp
LOG_FILE="logs/monitor_resubmit_$(date +%Y%m%d_%H%M%S).log"

# Function to log and print (writes to both log file and stdout)
log_and_print() {
    echo "$@" | tee -a "$LOG_FILE"
}

# Redirect stderr to also go to log file (via tee)
exec 2> >(tee -a "$LOG_FILE" >&2)

# Email configuration (set MONITOR_EMAIL environment variable to enable email notifications)
MONITOR_EMAIL="xiang90@purdue.edu"

# Store start time for email summary
SCRIPT_START_TIME="$(date)"

# Log script start
log_and_print "=========================================="
log_and_print "Monitor script started"
log_and_print "Log file: $LOG_FILE"
log_and_print "Start time: $SCRIPT_START_TIME"
if [[ -n "${MONITOR_EMAIL:-}" ]]; then
    log_and_print "Email notifications enabled: $MONITOR_EMAIL"
else
    log_and_print "Email notifications disabled (set MONITOR_EMAIL to enable)"
fi
log_and_print "=========================================="
log_and_print ""

# ----------------------------
# 1) Define the jobs to submit
# ----------------------------
# Format: "relative/dir:submission_script"
# Use "." for root directory scripts
JOBS=(
  ".:CARE_SFT_NEW.sh"
)

# Optional: set a sleep interval (seconds) between status checks
SLEEP_SECS="${SLEEP_SECS:-60}"

# Helper to timestamp log lines
ts() { date +"[%F %T]"; }

# Function to send email notification
send_email() {
    local subject="$1"
    local body="$2"
    
    if [[ -z "${MONITOR_EMAIL:-}" ]]; then
        return 0  # Email not configured, silently skip
    fi
    
    # Try to find mail command (mailx, mail, or sendmail)
    local mail_cmd=""
    if command -v mailx &> /dev/null; then
        mail_cmd="mailx"
    elif command -v mail &> /dev/null; then
        mail_cmd="mail"
    elif command -v sendmail &> /dev/null; then
        mail_cmd="sendmail"
    else
        log_and_print "$(ts) WARNING: No mail command found. Email notification skipped."
        return 1
    fi
    
    # Send email
    if [[ "$mail_cmd" == "sendmail" ]]; then
        {
            echo "To: $MONITOR_EMAIL"
            echo "Subject: $subject"
            echo ""
            echo "$body"
        } | sendmail "$MONITOR_EMAIL" 2>/dev/null || true
    else
        echo "$body" | $mail_cmd -s "$subject" "$MONITOR_EMAIL" 2>/dev/null || true
    fi
    
    if [[ $? -eq 0 ]]; then
        log_and_print "$(ts) Email notification sent to $MONITOR_EMAIL"
    else
        log_and_print "$(ts) WARNING: Failed to send email notification"
    fi
}

# --------------------------------------
# 2) Submit all jobs and capture their IDs
# --------------------------------------
declare -a JOB_IDS=()
declare -a JOB_DIRS=()
declare -a JOB_SCRIPTS=()
declare -a JOB_ATTEMPTS=()
declare -a JOB_FINAL_STATES=()  # Track final state of each job
declare -a JOB_ERRORS=()        # Track errors encountered
EXIT_CODE=0                      # Track if there were any errors

submit_job () {
  local dir="$1"
  local script="$2"
  ( cd "$dir" && sbatch "$script" ) | awk '/Submitted batch job/ {print $4}'
}

log_and_print "$(ts) Submitting initial jobs..."
for entry in "${JOBS[@]}"; do
  IFS=":" read -r dir script <<< "$entry"
  jobid="$(submit_job "$dir" "$script")"
  if [[ -z "${jobid:-}" ]]; then
    log_and_print "$(ts) ERROR: Failed to submit $dir/$script" >&2
    ERROR_MSG="Failed to submit job: $dir/$script"
    JOB_ERRORS+=("$ERROR_MSG")
    EXIT_CODE=1
    # Send error email immediately
    send_email "Monitor Error: Failed to submit job" \
        "The monitor script encountered an error while submitting jobs.\n\nError: $ERROR_MSG\n\nLog file: $LOG_FILE\nTime: $(date)"
    exit 1
  fi
  JOB_IDS+=("$jobid")
  JOB_DIRS+=("$dir")
  JOB_SCRIPTS+=("$script")
  JOB_ATTEMPTS+=(1)
  JOB_FINAL_STATES+=("")  # Initialize as empty (will be set when job completes)
  log_and_print "$(ts) Submitted $dir/$script -> jobid=$jobid (attempt 1)"
done

# --------------------------------------
# 3) Monitor loop: re-submit on TIMEOUT
# --------------------------------------
# We consider a job "active" until it reaches a terminal NON-TIMEOUT state (e.g., COMPLETED/FAILED/CANCELLED).
# On TIMEOUT, we immediately re-submit the same script in the same directory and replace the tracked jobid.
# sacct shows terminal states; squeue shows live states. We use both.

is_any_active=true

while $is_any_active; do
  is_any_active=false

  for i in "${!JOB_IDS[@]}"; do
    jobid="${JOB_IDS[$i]}"
    dir="${JOB_DIRS[$i]}"
    script="${JOB_SCRIPTS[$i]}"
    attempts="${JOB_ATTEMPTS[$i]}"

    # Check live state first via squeue (may be empty if job already finished)
    live_state="$(squeue -h -j "$jobid" -o "%T" || true)"

    if [[ -n "$live_state" ]]; then
      # Job is still running or pending etc.
      log_and_print "$(ts) Job $jobid ($dir/$script) live_state=$live_state (attempt $attempts)"
      is_any_active=true
      continue
    fi

    # If not live, check terminal state via sacct.
    # -X: hide steps; -P: parsable with '|'; -n: no header; we take the first line (most relevant aggregate job state)
    term_state="$(sacct -X -j "$jobid" -P -n -o State 2>/dev/null | head -n1 | cut -d'|' -f1 || true)"

    if [[ -z "$term_state" ]]; then
      # Could be very new or purged quickly—treat as still active for one more cycle
      log_and_print "$(ts) Job $jobid ($dir/$script) has no sacct record yet; will re-check."
      is_any_active=true
      continue
    fi

    case "$term_state" in
      TIMEOUT*|TIME_LIMIT*)
        log_and_print "$(ts) Job $jobid ($dir/$script) ended with TIMEOUT/TIME_LIMIT. Re-submitting..."
        new_jobid="$(submit_job "$dir" "$script")"
        if [[ -z "${new_jobid:-}" ]]; then
          log_and_print "$(ts) ERROR: Re-submission failed for $dir/$script" >&2
          ERROR_MSG="Re-submission failed for job $jobid ($dir/$script)"
          JOB_ERRORS+=("$ERROR_MSG")
          EXIT_CODE=1
          JOB_FINAL_STATES[$i]="ERROR: Re-submission failed"
          # Keep it active to try again next loop (or exit if desired)
          is_any_active=true
          continue
        fi
        attempts=$((attempts+1))
        JOB_IDS[$i]="$new_jobid"
        JOB_ATTEMPTS[$i]="$attempts"
        log_and_print "$(ts) Re-submitted $dir/$script -> jobid=$new_jobid (attempt $attempts)"
        is_any_active=true
        ;;
      COMPLETED*)
        log_and_print "$(ts) Job $jobid ($dir/$script) COMPLETED (attempt $attempts)."
        JOB_FINAL_STATES[$i]="COMPLETED"
        # Done; do not mark active
        ;;
      CANCELLED*|FAILED*|NODE_FAIL*|PREEMPTED*|OUT_OF_MEMORY*|BOOT_FAIL*|DEADLINE*|REVOKED*|SUSPENDED*)
        # Terminal but non-timeout state; we stop re-submitting as requested.
        log_and_print "$(ts) Job $jobid ($dir/$script) finished with terminal state: $term_state (attempt $attempts). No re-submit."
        JOB_FINAL_STATES[$i]="$term_state"
        if [[ "$term_state" =~ ^(FAILED|NODE_FAIL|BOOT_FAIL|OUT_OF_MEMORY)$ ]]; then
          EXIT_CODE=1
          JOB_ERRORS+=("Job $jobid ($dir/$script) failed with state: $term_state")
        fi
        ;;
      *)
        # Other terminal-ish or accounting states (e.g., COMPLETING, etc.)
        log_and_print "$(ts) Job $jobid ($dir/$script) in state: $term_state (attempt $attempts)."
        # If it's not a clear terminal OR it's something transient, keep watching.
        case "$term_state" in
          COMPLETING*|PENDING*|RUNNING*|CONFIGURING*|RESIZING*|SPECIAL_EXIT*)
            is_any_active=true
            ;;
        esac
        ;;
    esac
  done

  # Sleep before next poll if anything remains active
  if $is_any_active; then
    sleep "$SLEEP_SECS"
  fi
done

log_and_print "$(ts) All jobs reached a non-TIMEOUT terminal state. Monitor exiting."
log_and_print "$(ts) Monitor script finished. End time: $(date)"
log_and_print "Log file saved to: $LOG_FILE"

# Prepare email summary
if [[ -n "${MONITOR_EMAIL:-}" ]]; then
    # Build email body using printf for proper formatting
    EMAIL_BODY=$(cat <<EOF
Monitor Script Summary
====================

Start time: $SCRIPT_START_TIME
End time: $(date)
Log file: $LOG_FILE

Job Summary:
------------
$(for i in "${!JOB_IDS[@]}"; do
    jobid="${JOB_IDS[$i]}"
    dir="${JOB_DIRS[$i]}"
    script="${JOB_SCRIPTS[$i]}"
    attempts="${JOB_ATTEMPTS[$i]}"
    final_state="${JOB_FINAL_STATES[$i]:-UNKNOWN}"
    echo "  - Job ID: $jobid"
    echo "    Script: $dir/$script"
    echo "    Attempts: $attempts"
    echo "    Final State: $final_state"
    echo ""
done)
$(if [[ ${#JOB_ERRORS[@]} -gt 0 ]]; then
    echo "Errors Encountered:"
    echo "------------------"
    for error in "${JOB_ERRORS[@]}"; do
        echo "  - $error"
    done
    echo ""
fi)
$(if [[ $EXIT_CODE -eq 0 ]] && [[ ${#JOB_ERRORS[@]} -eq 0 ]]; then
    echo "Status: All jobs completed successfully."
else
    echo "Status: Jobs completed with errors. Please check the log file for details."
fi)
EOF
)
    
    # Determine email subject based on outcome
    if [[ $EXIT_CODE -eq 0 ]] && [[ ${#JOB_ERRORS[@]} -eq 0 ]]; then
        EMAIL_SUBJECT="Monitor: All jobs completed successfully"
    else
        EMAIL_SUBJECT="Monitor: Jobs completed with errors"
    fi
    
    # Send email
    send_email "$EMAIL_SUBJECT" "$EMAIL_BODY"
fi

# Exit with appropriate code
exit $EXIT_CODE
