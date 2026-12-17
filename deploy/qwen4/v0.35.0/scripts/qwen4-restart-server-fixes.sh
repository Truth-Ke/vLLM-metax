#!/bin/bash
set -euo pipefail

label="${1:?label}"
max_batch_tokens="${2:?max_batch_tokens}"
max_num_seqs="${3:?max_num_seqs}"
kv_cache_dtype="${4:-auto}"
indexer_kv_dtype="${5:-bf16}"
async_scheduling="${6:-0}"
prefix_cache="${7:-1}"

root=/root/vllm035-build
model_path="$root/qwen4-model-compat-20261214-2005"
chat_template_path="${QWEN4_CHAT_TEMPLATE:-$model_path/tokenizer-compat/chat_template.jinja}"
source_root="${VLLM_METAX_SOURCE_ROOT:-/root/vLLM-metax}"
current_pid_file="$root/qwen4-current.pid"
pid_file="$root/$label.pid"
log="$root/$label.log"
ready_timeout="${READY_TIMEOUT:-1200}"

old_pid=""
for candidate_pid_file in \
  "$current_pid_file" \
  "$root/qwen4-prod-tp2-v3.pid" \
  "$root/qwen4-cand-batch4096.pid"; do
  if [[ -f "$candidate_pid_file" ]]; then
    candidate_pid="$(cat "$candidate_pid_file")"
    if kill -0 "$candidate_pid" 2>/dev/null; then
      old_pid="$candidate_pid"
      break
    fi
  fi
done

if [[ -z "$old_pid" ]]; then
  for process_dir in /proc/[0-9]*; do
    command_line="$(tr '\0' ' ' <"$process_dir/cmdline" 2>/dev/null || true)"
    if [[ "$command_line" == *"/vllm serve "* && "$command_line" == *"--port 18080"* ]]; then
      old_pid="$(basename "$process_dir")"
      break
    fi
  done
fi

if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
  old_pgid="$(ps -o pgid= -p "$old_pid" | tr -d ' ')"
  if [[ -n "$old_pgid" && "$old_pgid" != "$$" ]]; then
    kill -TERM -- "-$old_pgid" 2>/dev/null || true
  fi
fi
rm -f "$current_pid_file" "$root/qwen4-prod-tp2-v3.pid"

for _ in $(seq 1 60); do
  if ! mx-smi --show-process 2>/dev/null | grep -q 'VLLM::'; then
    break
  fi
  sleep 1
done

if mx-smi --show-process 2>/dev/null | grep -q 'VLLM::'; then
  printf 'old VLLM workers ignored TERM; sending KILL to process group %s\n' \
    "${old_pgid:-unknown}" >&2
  if [[ -n "${old_pgid:-}" && "$old_pgid" != "$$" ]]; then
    kill -KILL -- "-$old_pgid" 2>/dev/null || true
  fi
  sleep 5
fi

if mx-smi --show-process 2>/dev/null | grep -q 'VLLM::'; then
  printf 'old VLLM workers did not exit\n' >&2
  exit 2
fi

rm -f "$pid_file" "$log"

export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_HOME=/opt/maca/tools/cu-bridge
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PATH=/root/vllm035-venv/bin:/opt/conda/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PYTHONPATH="$source_root"
export USE_PRECOMPILED_KERNEL=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_PRECOMPILED=0
export VLLM_USE_PRECOMPILED_RUST=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE="${MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE:-1}"
export VLLM_METAX_QSA_NUM_WARPS="${VLLM_METAX_QSA_NUM_WARPS:-2}"
export VLLM_DISABLE_SHARED_EXPERTS_STREAM="${VLLM_DISABLE_SHARED_EXPERTS_STREAM:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_TRITON_USE_TD="${VLLM_TRITON_USE_TD:-0}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-0}"
export VLLM_METAX_QWEN4_HC_GLUE_BLOCK256="${VLLM_METAX_QWEN4_HC_GLUE_BLOCK256:-1}"
export VLLM_METAX_QWEN4_HC_GATE_BLOCK1024="${VLLM_METAX_QWEN4_HC_GATE_BLOCK1024:-1}"
export VLLM_METAX_GDN_PACKED_DECODE_BV="${VLLM_METAX_GDN_PACKED_DECODE_BV:-8}"
export VLLM_METAX_GDN_PACKED_DECODE_STAGES="${VLLM_METAX_GDN_PACKED_DECODE_STAGES:-2}"
export VLLM_METAX_GDN_FUSED_PREFILL_CONV="${VLLM_METAX_GDN_FUSED_PREFILL_CONV:-1}"
export VLLM_METAX_GDN_FUSED_PREFILL_CONV_WARPS="${VLLM_METAX_GDN_FUSED_PREFILL_CONV_WARPS:-1}"
export VLLM_METAX_GDN_FUSED_PREFILL_CONV_STAGES="${VLLM_METAX_GDN_FUSED_PREFILL_CONV_STAGES:-1}"
export VLLM_METAX_GDN_FUSED_PREFILL_CONV_SUB_M="${VLLM_METAX_GDN_FUSED_PREFILL_CONV_SUB_M:-0}"

prefix_cache_flag=--enable-prefix-caching
if [[ "$prefix_cache" == "0" ]]; then
  prefix_cache_flag=--no-enable-prefix-caching
fi

async_args=()
if [[ "$async_scheduling" == "1" ]]; then
  async_args+=(--async-scheduling)
fi

server_extra_args=()
if [[ -n "${SERVER_EXTRA_ARGS:-}" ]]; then
  read -r -a server_extra_args <<<"$SERVER_EXTRA_ARGS"
fi

chat_args=()
if [[ -n "$chat_template_path" && -f "$chat_template_path" ]]; then
  chat_args+=(--chat-template "$chat_template_path")
fi

speculative_config="${8:-${SPECULATIVE_CONFIG:-}}"
spec_args=()
if [[ -n "$speculative_config" ]]; then
  spec_args+=(--speculative-config "$speculative_config")
fi

parallel_args=()
if [[ "${ENABLE_HC_SP:-0}" == "1" ]]; then
  parallel_args+=(--enable-hc-sp)
fi
if [[ "${ENABLE_EXPERT_PARALLEL:-0}" == "1" ]]; then
  parallel_args+=(--enable-expert-parallel)
fi
if [[ -n "${ALL2ALL_BACKEND:-}" ]]; then
  parallel_args+=(--all2all-backend "$ALL2ALL_BACKEND")
fi

scheduler_args=()
if [[ -n "${LONG_PREFILL_TOKEN_THRESHOLD:-}" ]]; then
  scheduler_args+=(
    --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD"
  )
fi
if [[ "${LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE:-0}" == "1" ]]; then
  scheduler_args+=(--long-prefill-token-threshold-adaptive)
fi

started="$(date +%s.%N)"
setsid /root/vllm035-venv/bin/vllm serve \
  "$model_path" \
  --host 0.0.0.0 \
  --port 18080 \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --max-model-len 1048576 \
  --max-num-seqs "$max_num_seqs" \
  --max-num-batched-tokens "$max_batch_tokens" \
  --kv-cache-dtype "$kv_cache_dtype" \
  --attention-config.indexer_kv_dtype "$indexer_kv_dtype" \
  --gpu-memory-utilization 0.92 \
  --kv-cache-memory 13958643712 \
  "$prefix_cache_flag" \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --language-model-only \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "${parallel_args[@]}" \
  "${spec_args[@]}" \
  "${scheduler_args[@]}" \
  "${async_args[@]}" \
  "${chat_args[@]}" \
  "${server_extra_args[@]}" \
  >"$log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$pid_file"
printf '%s\n' "$pid" >"$current_pid_file"

deadline=$((SECONDS + ready_timeout))
while (( SECONDS < deadline )); do
  if ! kill -0 "$pid" 2>/dev/null; then
    printf 'server exited before ready\n' >&2
    tail -120 "$log" >&2
    exit 3
  fi
  if curl -fsS -m 2 http://127.0.0.1:18080/health >/dev/null 2>&1 \
    && curl -fsS -m 5 http://127.0.0.1:18080/v1/models >/dev/null 2>&1; then
    ended="$(date +%s.%N)"
    elapsed="$(awk -v a="$started" -v b="$ended" 'BEGIN { print b-a }')"
    printf 'READY label=%s batch_tokens=%s max_num_seqs=%s kv_cache_dtype=%s indexer_kv_dtype=%s async_scheduling=%s prefix_cache=%s startup_s=%s pid=%s\n' \
      "$label" "$max_batch_tokens" "$max_num_seqs" "$kv_cache_dtype" \
      "$indexer_kv_dtype" "$async_scheduling" "$prefix_cache" "$elapsed" "$pid"
    exit 0
  fi
  sleep 2
done

printf 'server readiness timeout\n' >&2
tail -120 "$log" >&2
kill -TERM -- "-$pid" 2>/dev/null || true
exit 4
