#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def metric_value(lines, prefix):
    for line in lines:
        if line.startswith(prefix):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                return number(parts[1])
    return None


def success_value(lines, reason):
    marker = (
        'vllm:request_success_total{engine="0",'
        f'finished_reason="{reason}",model_name="qwen4-35b-a3b"' 
        "}"
    )
    return metric_value(lines, marker)


def read_metrics(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=5) as response:
            body = response.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    lines = [line for line in body.splitlines() if line and not line.startswith("#")]
    keys = {
        "running": "vllm:num_requests_running{",
        "waiting": "vllm:num_requests_waiting{",
        "kv": "vllm:kv_cache_usage_perc{",
        "prompt": "vllm:prompt_tokens_total{",
        "generation": "vllm:generation_tokens_total{",
        "ttft_count": "vllm:time_to_first_token_seconds_count{",
        "ttft_sum": "vllm:time_to_first_token_seconds_sum{",
        "tpot_count": "vllm:request_time_per_output_token_seconds_count{",
        "tpot_sum": "vllm:request_time_per_output_token_seconds_sum{",
        "e2e_count": "vllm:e2e_request_latency_seconds_count{",
        "e2e_sum": "vllm:e2e_request_latency_seconds_sum{",
        "queue_count": "vllm:request_queue_time_seconds_count{",
        "queue_sum": "vllm:request_queue_time_seconds_sum{",
    }
    data = {name: metric_value(lines, prefix) for name, prefix in keys.items()}
    for reason in ("stop", "length", "abort", "error", "repetition"):
        data["success_" + reason] = success_value(lines, reason)
    return data


def health_status(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception:
        return "ERR"


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return os.path.exists(f"/proc/{pid}")


def gpu_snapshot():
    try:
        text = subprocess.check_output(
            ["mx-smi"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
    except Exception:
        return "gpu=N/A"
    lines = text.splitlines()
    util = {}
    power = {}
    temp = {}
    memory = {}
    for line in lines:
        match = re.search(r"\|\s*(\d+)\s+MetaX\s+\S+\s.*?\|\s*(\d+)%", line)
        if match:
            util[int(match.group(1))] = match.group(2)
        match = re.search(
            r"\|\s*(\d+)W\s*/\s*\d+W\s*\|\s*(\d+)C\b.*?\|\s*(\d+)/\d+\s*MiB\s*\|",
            line,
        )
        if match:
            idx = len(power)
            power[idx] = match.group(1)
            temp[idx] = match.group(2)
            memory[idx] = match.group(3)
    if not util:
        return "gpu=N/A"
    gpu_bits = []
    for idx in sorted(util):
        gpu_bits.append(
            f"g{idx}:{util.get(idx, '?')}%/{temp.get(idx, '?')}C/"
            f"{memory.get(idx, '?')}MiB/{power.get(idx, '?')}W"
        )
    return " ".join(gpu_bits)


def delta(current, previous, key):
    if current is None or previous is None:
        return None
    value = current.get(key)
    old = previous.get(key)
    if value is None or old is None or value < old:
        return None
    return value - old


def average_delta(current, previous, sum_key, count_key):
    sum_delta = delta(current, previous, sum_key)
    count_delta = delta(current, previous, count_key)
    if sum_delta is None or not count_delta:
        return None
    return sum_delta / count_delta


def format_float(value, fmt=".1f"):
    return "N/A" if value is None else format(value, fmt)


def scan_log(path, offset):
    if not os.path.exists(path):
        return offset, 0, 0, 0, []
    size = os.path.getsize(path)
    if size < offset:
        offset = 0
    if size == offset:
        return offset, 0, 0, 0, []
    with open(path, "rb") as stream:
        stream.seek(offset)
        chunk = stream.read(size - offset)
    text = chunk.decode("utf-8", errors="replace")
    statuses = re.findall(r'HTTP/1\.1"\s+(\d{3})', text)
    non_2xx = sum(1 for status in statuses if not status.startswith("2"))
    errors = len(re.findall(r"\bERROR\b", text))
    tracebacks = len(re.findall(r"Traceback \(most recent call last\)", text))
    oom = len(re.findall(r"out of memory|\bOOM\b", text, flags=re.IGNORECASE))
    snippets = []
    for line in text.splitlines():
        if re.search(r"\bERROR\b|out of memory|\bOOM\b", line, flags=re.IGNORECASE):
            snippets.append(line[:300])
            if len(snippets) >= 3:
                break
    return size, non_2xx, errors + tracebacks, oom, snippets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--idle-samples", type=int, default=3)
    args = parser.parse_args()

    start = time.monotonic()
    log_offset = os.path.getsize(args.log) if os.path.exists(args.log) else 0
    previous = None
    previous_time = None
    seen_activity = False
    idle_streak = 0

    while True:
        now = time.monotonic()
        stamp = datetime.now().strftime("%H:%M:%S")
        health = health_status(args.url)
        alive = process_alive(args.pid)
        metrics = read_metrics(args.url)
        elapsed = None if previous_time is None else now - previous_time

        if metrics is None:
            print(f"{stamp} ALERT metrics=ERR health={health} pid_alive={alive}", flush=True)
        else:
            running = metrics.get("running")
            waiting = metrics.get("waiting")
            kv = metrics.get("kv")
            finished = 0.0
            for reason in ("stop", "length"):
                value = delta(metrics, previous, "success_" + reason)
                if value:
                    finished += value
            if previous is None or elapsed is None:
                gen_rate = prompt_rate = ttft = tpot = e2e = queue = None
            else:
                gen_delta = delta(metrics, previous, "generation")
                prompt_delta = delta(metrics, previous, "prompt")
                gen_rate = None if gen_delta is None else gen_delta / elapsed
                prompt_rate = None if prompt_delta is None else prompt_delta / elapsed
                ttft = average_delta(metrics, previous, "ttft_sum", "ttft_count")
                tpot = average_delta(metrics, previous, "tpot_sum", "tpot_count")
                e2e = average_delta(metrics, previous, "e2e_sum", "e2e_count")
                queue = average_delta(metrics, previous, "queue_sum", "queue_count")
            error_delta = 0.0
            for reason in ("abort", "error", "repetition"):
                value = delta(metrics, previous, "success_" + reason)
                if value:
                    error_delta += value
            print(
                f"{stamp} health={health} pid={'OK' if alive else 'DEAD'} "
                f"run={format_float(running, '.0f')} wait={format_float(waiting, '.0f')} "
                f"kv={format_float(kv, '.1f') if kv is None else format(kv * 100, '.1f')}% "
                f"fin_d={format_float(finished, '.0f')} "
                f"prompt_tps={format_float(prompt_rate)} "
                f"gen_tps={format_float(gen_rate)} "
                f"ttft_avg_ms={format_float(None if ttft is None else ttft * 1000)} "
                f"tpot_avg_ms={format_float(None if tpot is None else tpot * 1000, '.2f')} "
                f"e2e_avg_s={format_float(e2e, '.2f')} "
                f"queue_avg_ms={format_float(None if queue is None else queue * 1000)} "
                f"err_d={format_float(error_delta, '.0f')}",
                flush=True,
            )

        log_offset, http_bad, log_errors, oom, snippets = scan_log(args.log, log_offset)
        print(f"{stamp} {gpu_snapshot()} log_bad_http={http_bad} log_err={log_errors} oom={oom}", flush=True)
        for snippet in snippets:
            print(f"{stamp} LOG_ALERT {snippet}", flush=True)

        if metrics is not None:
            active = (metrics.get("running") or 0) + (metrics.get("waiting") or 0) > 0
            if active:
                seen_activity = True
                idle_streak = 0
            elif seen_activity:
                idle_streak += 1
            if seen_activity and idle_streak >= args.idle_samples:
                print(f"{stamp} IDLE_STOP external load appears finished", flush=True)
                break
        if not alive:
            print(f"{stamp} ALERT process_dead pid={args.pid}", flush=True)
            break
        if now - start >= args.max_seconds:
            print(f"{stamp} MAX_SECONDS_REACHED", flush=True)
            break

        previous = metrics
        previous_time = now
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
