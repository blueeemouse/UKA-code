#!/usr/bin/env bash
set -u

logs=(
  /tmp/search-r1-mab-lme-20260918.log
  /tmp/search-r1-2wiki-20260918.log
  /tmp/search-r1-nq-rear-20260918.log
)

while true; do
  clear
  echo "Search-R1 serial monitor"
  date
  echo
  if pgrep -f '[r]un_search_r1_memory.py.*search_r1_mab_lme' >/dev/null; then
    echo "[RUNNING] MAB-LME"
    tail -20 "${logs[0]}"
  elif pgrep -f '[r]un_document_qa_memory.py.*search_r1_docqa_2wikimultihopqa' >/dev/null; then
    echo "[RUNNING] 2WikiMultihopQA-dev"
    tail -20 "${logs[1]}"
  elif pgrep -f '[r]un_document_qa_memory.py.*search_r1_docqa_nq_rear' >/dev/null; then
    echo "[RUNNING] NQ-REAR"
    tail -20 "${logs[2]}"
  else
    echo "[NO ACTIVE STAGE]"
    for log_path in "${logs[@]}"; do
      echo
      echo "--- ${log_path} ---"
      tail -5 "$log_path" 2>/dev/null || true
    done
  fi
  sleep 5
done
