#!/bin/bash
set -uo pipefail

label="${1:?label}"
input_len="${2:?input_len}"
output_len="${3:?output_len}"
concurrency="${4:?concurrency}"
num_prompts="${5:?num_prompts}"
warmups="${6:-5}"
detailed="${7:-0}"

root=/root/vllm035-build/campaign-20261214
result="$root/$label.json"
log="$root/$label.log"
client_timeout="${CLIENT_TIMEOUT:-150}"

mkdir -p "$root"
rm -f "$result" "$log"

export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_HOME=/opt/maca/tools/cu-bridge
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PATH=/root/vllm035-venv/bin:/opt/conda/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PYTHONPATH=/root/vLLM-metax
export USE_PRECOMPILED_KERNEL=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_PRECOMPILED=0
export VLLM_USE_PRECOMPILED_RUST=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

extra=()
if [[ "$detailed" == "1" ]]; then
  extra+=(--save-detailed)
fi

setsid \
  /root/vllm035-venv/bin/vllm bench serve \
  --backend openai \
  --base-url http://127.0.0.1:18080 \
  --endpoint /v1/completions \
  --model qwen4-35b-a3b \
  --tokenizer /root/vllm035-build/qwen4-model-compat-20261214-2005 \
  --dataset-name random \
  --random-input-len "$input_len" \
  --random-output-len "$output_len" \
  --random-range-ratio 0 \
  --num-prompts "$num_prompts" \
  --max-concurrency "$concurrency" \
  --request-rate inf \
  --num-warmups "$warmups" \
  --ignore-eos \
  --seed 42 \
  --temperature 0 \
  --disable-tqdm \
  --header Connection=close \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,90,95,99 \
  --goodput ttft:3000 tpot:25 \
  --save-result \
  "${extra[@]}" \
  --result-dir "$root" \
  --result-filename "$label.json" \
  --label "$label" \
  >"$log" 2>&1 < /dev/null &
pid=$!

deadline=$((SECONDS + client_timeout))
result_reaped=0
while true; do
  if [[ -s "$result" ]] \
    && /opt/conda/bin/python -c 'import json,sys; json.load(open(sys.argv[1]))' \
      "$result" 2>/dev/null; then
    sleep 0.2
    kill -TERM -- "-$pid" 2>/dev/null || true
    result_reaped=1
    break
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  if (( SECONDS >= deadline )); then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$pid" 2>/dev/null || true
    result_reaped=2
    break
  fi
  sleep 0.2
done

if (( result_reaped == 1 )); then
  sleep 1
  kill -KILL -- "-$pid" 2>/dev/null || true
  rc=0
elif (( result_reaped == 2 )); then
  rc=124
else
  wait "$pid"
  rc=$?
fi

if [[ ! -s "$result" ]]; then
  printf 'NO_RESULT rc=%s label=%s\n' "$rc" "$label"
  tail -80 "$log"
  exit 1
fi

/opt/conda/bin/python - "$result" "$rc" <<'PY'
import json
import sys

path, rc = sys.argv[1], int(sys.argv[2])
with open(path, encoding="utf-8") as stream:
    row = json.load(stream)

keys = (
    "label",
    "completed",
    "failed",
    "duration",
    "request_throughput",
    "request_goodput",
    "output_throughput",
    "p50_ttft_ms",
    "p95_ttft_ms",
    "p50_tpot_ms",
    "p95_tpot_ms",
    "p50_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "p50_e2el_ms",
    "p95_e2el_ms",
    "max_concurrent_requests",
)
summary = {key: row.get(key) for key in keys}
summary["client_timeout"] = rc == 124
print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
PY

if [[ "$rc" == "124" ]]; then
  printf 'VALID_RESULT_AFTER_CLIENT_TIMEOUT label=%s\n' "$label"
  exit 0
fi

exit "$rc"
