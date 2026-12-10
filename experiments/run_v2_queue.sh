#!/usr/bin/env bash
# KRM review v2: every run one after another (no parallel jobs, so the times are representative),
# one log per job with start/end time; the machine is kept awake while the queue runs.
#   bash experiments/run_v2_queue.sh            # all jobs
#   bash experiments/run_v2_queue.sh e2          # only the named jobs
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONIOENCODING=utf-8
LOGS=experiments/results/logs
mkdir -p "$LOGS"
touch "$LOGS/.running"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File experiments/keep_awake.ps1 -Flag "$LOGS/.running" &
job() {
  local name="$1"; shift
  local log="$LOGS/$name.log"
  echo "START $(date '+%F %T')" > "$log"
  local t0=$(date +%s)
  "$PY" "$@" >> "$log" 2>&1
  local rc=$?
  echo "END $(date '+%F %T') rc=$rc wall_s=$(( $(date +%s) - t0 ))" >> "$log"
  echo "$name rc=$rc wall_s=$(( $(date +%s) - t0 )) end=$(date '+%F %T')" >> "$LOGS/queue.log"
}
JOBS=(
"e1_popularity|experiments/run_e1.py|--only|Popularity"
"e1_itemknn|experiments/run_e1.py|--only|ItemKNN"
"e1_als|experiments/run_e1.py|--only|ALS"
"e1_bpr|experiments/run_e1.py|--only|BPR"
"e1_tfidf|experiments/run_e1.py|--only|Content (TF-IDF)"
"e1_main|experiments/run_e1.py|--only|Запропонований метод (без LLM-переранжування)"
"e1_lambda0|experiments/run_e1.py|--only|λ = 0 (без часового згасання)"
"e1_gamma2_0|experiments/run_e1.py|--only|γ2 = 0 з фільтром"
"e1_mu1|experiments/run_e1.py|--only|μ = 1 (без MMR)"
"sens_t30|experiments/run_sensitivity.py|run|--name|t30|--t-half|30"
"sens_t90_default|experiments/run_sensitivity.py|run|--name|t90_default"
"sens_t180|experiments/run_sensitivity.py|run|--name|t180|--t-half|180"
"sens_g70_30|experiments/run_sensitivity.py|run|--name|g70_30|--gamma1|0.7|--gamma2|0.3"
"sens_g50_50|experiments/run_sensitivity.py|run|--name|g50_50|--gamma1|0.5|--gamma2|0.5"
"sens_g30_70|experiments/run_sensitivity.py|run|--name|g30_70|--gamma1|0.3|--gamma2|0.7"
"e1_tables|experiments/run_e1.py"
"sens_summarize|experiments/run_sensitivity.py|summarize"
"e2|experiments/run_e2_llm.py"
)
echo "QUEUE START $(date '+%F %T')" >> "$LOGS/queue.log"
for spec in "${JOBS[@]}"; do
  IFS="|" read -r -a a <<< "$spec"
  if [ $# -gt 0 ] && [[ ! " $* " == *" ${a[0]} "* ]]; then continue; fi
  job "${a[@]}"
done
echo "QUEUE END $(date '+%F %T')" >> "$LOGS/queue.log"
rm -f "$LOGS/.running"
