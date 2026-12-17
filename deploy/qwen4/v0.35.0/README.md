# Qwen4 vLLM 0.35.0 deployment assets

This directory carries the deployment-side files needed to reproduce the
validated Qwen4 serving setup on MetaX C550-PL:

- `patches/vllm-0.35.0-qwen4.patch`: cumulative patch against upstream
  `vllm-project/vllm` tag `v0.35.0` (`4cc0dd4`). It contains:
  - GDN prefill in-place writeback, MACA fused prefill convolution, adaptive
    `SUB_M`, and packed-decode `BV=8`/`num_stages=2` controls.
  - Anthropic `GET /anthropic/v1/models`, Anthropic-shaped validation errors,
    and the `reasoning_content` compatibility alias.
- `scripts/qwen4-restart-server-no-lmo.sh`: vision-enabled service launcher
  without `--language-model-only`.
- `scripts/qwen4-restart-server-fixes.sh`: text-only launcher with
  `--language-model-only`.
- `scripts/qwen4_report_regression.py`: 26-case protocol regression harness.
- `scripts/qwen4-run-bench-fast.sh`: fixed-shape OpenAI benchmark wrapper.
- `scripts/monitor_vllm_service.py`: metrics/GPU/log monitor used during the
  external load test.

## Apply the upstream vLLM patch

```bash
git clone --depth 1 --branch v0.35.0 https://github.com/vllm-project/vllm.git \
  /root/vllm-0.35.0
cd /root/vllm-0.35.0
git apply /path/to/deploy/qwen4/v0.35.0/patches/vllm-0.35.0-qwen4.patch
```

The deployed container installs this tree into `/root/vllm035-venv`.
The launchers also require the matching MetaX runtime and the Qwen4 model
compatibility directory; override the defaults with `VLLM_METAX_SOURCE_ROOT`,
`QWEN4_CHAT_TEMPLATE`, or `SERVER_EXTRA_ARGS` when the machine layout differs.

Both launchers pass the serving compatibility flags:

```text
--enable-prompt-tokens-details
--reasoning-parser qwen3
--enable-auto-tool-choice
--tool-call-parser qwen3_xml
```

## Launch

Vision mode:

```bash
READY_TIMEOUT=1200 bash scripts/qwen4-restart-server-no-lmo.sh \
  qwen4-prod-r53-vision-repfix 16384 16 auto bf16 1 1
```

Text-only mode:

```bash
READY_TIMEOUT=1200 bash scripts/qwen4-restart-server-fixes.sh \
  qwen4-prod-hc-gate1024-final-r53 16384 16 auto bf16 1 1
```

## Regression

```bash
OUT=/tmp/qwen4-report-regression-after.json \
  /root/vllm035-venv/bin/python scripts/qwen4_report_regression.py
```

The expected service checks include:

- `/anthropic/v1/models` returns Anthropic model-list JSON.
- `/v1/messages` validation errors use `invalid_request_error`.
- default thinking populates `reasoning` and `reasoning_content`, with
  `reasoning_tokens` in usage details.
- `parallel_tool_calls=false` returns at most one tool call.
- a repeated prompt reports `prompt_tokens_details.cached_tokens > 0`.
