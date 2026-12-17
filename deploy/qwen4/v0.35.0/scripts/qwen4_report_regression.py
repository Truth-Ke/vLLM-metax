#!/usr/bin/env python3
import base64
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request
import zlib


BASE = "http://127.0.0.1:18080"
MODEL = "qwen4-35b-a3b"
OUT = os.environ.get("OUT", "/tmp/qwen4-report-regression.json")


def make_red_png(size=64):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes((255, 0, 0)) * size for _ in range(size))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


IMAGE_URI = "data:image/png;base64," + base64.b64encode(make_red_png()).decode()


def request_json(method, path, payload=None, headers=None, timeout=180):
    body = None if payload is None else json.dumps(payload).encode()
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        BASE + path, data=body, headers=request_headers, method=method
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
        raw = exc.read()
    elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except Exception:
        data = None
    return {
        "status": status,
        "elapsed_ms": elapsed_ms,
        "content_type": content_type,
        "json": data,
        "text": text,
    }


def request_sse(path, payload, headers=None, max_events=8, timeout=180):
    request_headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers=request_headers,
        method="POST",
    )
    started = time.monotonic()
    events = []
    status = None
    raw_preview = ""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            current_event = None
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_text = line.split(":", 1)[1].strip()
                    if data_text == "[DONE]":
                        events.append({"event": current_event, "data": "[DONE]"})
                        break
                    try:
                        data = json.loads(data_text)
                    except Exception:
                        data = data_text
                    events.append({"event": current_event, "data": data})
                    if len(events) >= max_events:
                        break
                elif line and len(raw_preview) < 1000:
                    raw_preview += line[:300] + "\n"
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw_preview = exc.read().decode("utf-8", errors="replace")[:2000]
    elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    return {
        "status": status,
        "elapsed_ms": elapsed_ms,
        "events": events,
        "raw_preview": raw_preview,
    }


def error_shape(result):
    data = result.get("json")
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return {
                "top_keys": sorted(data.keys()),
                "error_type": error.get("type"),
                "param": error.get("param"),
                "code": error.get("code"),
                "message": str(error.get("message", ""))[:240],
            }
        return {
            "top_keys": sorted(data.keys()),
            "message": str(data.get("message", ""))[:240],
        }
    return {"raw": result.get("text", "")[:300]}


results = {}


def run(name, fn):
    try:
        results[name] = fn()
    except Exception as exc:
        results[name] = {"exception": repr(exc)}
    print(name, json.dumps(results[name], ensure_ascii=False)[:1200], flush=True)


run(
    "invalid_temperature_3",
    lambda: {
        "result": request_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "1+1"}],
                "temperature": 3,
                "max_tokens": 1,
            },
        )
    },
)


def summarize_invalid(result):
    return {
        "status": result["status"],
        "elapsed_ms": result["elapsed_ms"],
        "error": error_shape(result),
    }


for name, payload in [
    (
        "invalid_top_p_1_5",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 1.5,
            "max_tokens": 1,
        },
    ),
    (
        "invalid_n_0",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "n": 0,
            "max_tokens": 1,
        },
    ),
    (
        "invalid_max_completion_tokens_0",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 0,
        },
    ),
    (
        "invalid_missing_role",
        {"model": MODEL, "messages": [{"content": "hi"}], "max_tokens": 1},
    ),
    (
        "invalid_missing_messages",
        {"model": MODEL, "max_tokens": 1},
    ),
]:
    run(
        name,
        lambda payload=payload: summarize_invalid(
            request_json("POST", "/v1/chat/completions", payload)
        ),
    )

run(
    "invalid_n_0_stream",
    lambda: {
        "result": request_sse(
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "n": 0,
                "max_tokens": 1,
                "stream": True,
            },
            max_events=2,
        )
    },
)

for name, path, payload in [
    (
        "unknown_model_chat",
        "/v1/chat/completions",
        {
            "model": "asdfgh123",
            "messages": [{"role": "user", "content": "1+1"}],
            "max_tokens": 1,
        },
    ),
    (
        "unknown_model_completions",
        "/v1/completions",
        {"model": "asdfgh123", "prompt": "hi", "max_tokens": 1},
    ),
]:
    run(
        name,
        lambda path=path, payload=payload: summarize_invalid(
            request_json("POST", path, payload)
        ),
    )

run(
    "anthropic_models_route",
    lambda: {
        "anthropic": request_json("GET", "/anthropic/v1/models")["status"],
        "v1": request_json("GET", "/v1/models")["status"],
    },
)


def summarize_message_start(result):
    events = result.get("events", [])
    first_data = events[0]["data"] if events else None
    message = first_data.get("message", {}) if isinstance(first_data, dict) else {}
    return {
        "status": result["status"],
        "event_names": [event.get("event") for event in events],
        "first_keys": sorted(first_data.keys()) if isinstance(first_data, dict) else None,
        "message_keys": sorted(message.keys()) if isinstance(message, dict) else None,
        "stop_reason_present": "stop_reason" in message,
        "stop_sequence_present": "stop_sequence" in message,
        "first_event": first_data,
    }


run(
    "anthropic_messages_stream_first_frame",
    lambda: summarize_message_start(
        request_sse(
            "/v1/messages",
            {
                "model": MODEL,
                "max_tokens": 4,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers={
                "x-api-key": "x",
                "anthropic-version": "2023-06-01",
            },
            max_events=4,
        )
    ),
)


def summarize_messages_nonstream():
    result = request_json(
        "POST",
        "/v1/messages",
        {
            "model": MODEL,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers={"x-api-key": "x", "anthropic-version": "2023-06-01"},
    )
    data = result.get("json")
    return {
        "status": result["status"],
        "top_keys": sorted(data.keys()) if isinstance(data, dict) else None,
        "stop_reason": data.get("stop_reason") if isinstance(data, dict) else None,
        "stop_sequence": data.get("stop_sequence") if isinstance(data, dict) else None,
    }


run("anthropic_messages_nonstream", summarize_messages_nonstream)


def summarize_responses():
    result = request_json(
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": "写一篇长文",
            "max_output_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    data = result.get("json")
    return {
        "status": result["status"],
        "top_keys": sorted(data.keys()) if isinstance(data, dict) else None,
        "object": data.get("object") if isinstance(data, dict) else None,
        "status_field": data.get("status") if isinstance(data, dict) else None,
        "incomplete_details": data.get("incomplete_details") if isinstance(data, dict) else None,
        "error": error_shape(result) if result["status"] != 200 else None,
        "text": result["text"][:800] if result["status"] != 200 else None,
    }


run("responses_max_output_tokens_incomplete", summarize_responses)


def summarize_tools():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Weather in Beijing and Shanghai? Use get_weather for both cities.",
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_URI}},
                ],
            }
        ],
        "parallel_tool_calls": False,
        "tools": tools,
        "max_tokens": 96,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    result = request_json("POST", "/v1/chat/completions", payload)
    data = result.get("json")
    choice = {}
    if isinstance(data, dict) and data.get("choices"):
        choice = data["choices"][0]
    message = choice.get("message", {}) if isinstance(choice, dict) else {}
    return {
        "status": result["status"],
        "error": error_shape(result) if result["status"] != 200 else None,
        "tool_calls_len": len(message.get("tool_calls") or []),
        "tool_calls": message.get("tool_calls"),
        "content_preview": str(message.get("content", ""))[:600],
        "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
    }


run("parallel_tool_calls_false_with_image", summarize_tools)


def summarize_completions(temp):
    result = request_json(
        "POST",
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": "请用中文简短介绍你自己。",
            "max_tokens": 32,
            "temperature": temp,
        },
    )
    data = result.get("json")
    choice = data["choices"][0] if isinstance(data, dict) and data.get("choices") else {}
    return {
        "status": result["status"],
        "temperature": temp,
        "text": choice.get("text"),
        "text_len": len(choice.get("text") or ""),
        "finish_reason": choice.get("finish_reason"),
        "matched_stop": choice.get("matched_stop"),
        "usage": data.get("usage") if isinstance(data, dict) else None,
        "error": error_shape(result) if result["status"] != 200 else None,
    }


for temp in (0.01, 0.7, 1.0):
    run(f"completions_chinese_temp_{temp}", lambda temp=temp: summarize_completions(temp))


def summarize_repetition():
    outputs = {}
    for rp in (1.0, 0.05, 2.0):
        result = request_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Shanghai is"}],
                "max_tokens": 32,
                "temperature": 0.01,
                "repetition_penalty": rp,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        data = result.get("json")
        content = ""
        if isinstance(data, dict) and data.get("choices"):
            content = data["choices"][0]["message"].get("content") or ""
        outputs[str(rp)] = {
            "status": result["status"],
            "content": content[:400],
            "content_len": len(content),
            "error": error_shape(result) if result["status"] != 200 else None,
        }
    contents = [item["content"] for item in outputs.values() if item["status"] == 200]
    return {
        "outputs": outputs,
        "all_same": len(set(contents)) <= 1,
        "distinct_outputs": len(set(contents)),
    }


run("repetition_penalty_effect", summarize_repetition)


def summarize_thinking(kwargs):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "9.11 和 9.9 谁大？只回答谁更大。"}
        ],
        "max_tokens": 64,
        "temperature": 0,
    }
    if kwargs is not None:
        payload["chat_template_kwargs"] = kwargs
    result = request_json("POST", "/v1/chat/completions", payload)
    data = result.get("json")
    message = {}
    finish_reason = None
    if isinstance(data, dict) and data.get("choices"):
        choice = data["choices"][0]
        message = choice.get("message", {})
        finish_reason = choice.get("finish_reason")
    content = str(message.get("content", ""))
    return {
        "status": result["status"],
        "kwargs": kwargs,
        "prompt_tokens": data.get("usage", {}).get("prompt_tokens")
        if isinstance(data, dict)
        else None,
        "completion_tokens": data.get("usage", {}).get("completion_tokens")
        if isinstance(data, dict)
        else None,
        "message_keys": sorted(message.keys()),
        "reasoning_present": bool(message.get("reasoning") or message.get("reasoning_content")),
        "content_preview": content[:500],
        "finish_reason": finish_reason,
        "error": error_shape(result) if result["status"] != 200 else None,
    }


for label, kwargs in [
    ("thinking_default", None),
    ("thinking_enable_true", {"enable_thinking": True}),
    ("thinking_enable_false", {"enable_thinking": False}),
    ("thinking_legacy_key_true", {"thinking": True}),
]:
    run(label, lambda kwargs=kwargs: summarize_thinking(kwargs))


def summarize_return_token_ids():
    result = request_sse(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": True,
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        max_events=4,
    )
    return {
        "status": result["status"],
        "event_count": len(result.get("events", [])),
        "event_names": [event.get("event") for event in result.get("events", [])],
        "first_event_keys": sorted(result["events"][0]["data"].keys())
        if result.get("events") and isinstance(result["events"][0]["data"], dict)
        else None,
        "raw_preview": result.get("raw_preview", "")[:800],
    }


run("return_token_ids_stream", summarize_return_token_ids)


def summarize_determinism():
    outputs = []
    for _ in range(2):
        result = request_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "随机写一句话"}],
                "temperature": 0,
                "top_k": 1,
                "max_tokens": 32,
            },
        )
        data = result.get("json")
        content = ""
        if isinstance(data, dict) and data.get("choices"):
            content = data["choices"][0]["message"].get("content") or ""
        outputs.append({"status": result["status"], "content": content[:500]})
    return {
        "outputs": outputs,
        "same": outputs[0]["content"] == outputs[1]["content"],
    }


run("determinism_temperature0_topk1", summarize_determinism)


def summarize_prefix_cache():
    nonce = str(time.time_ns())
    long_prefix = (
        f"Unique test prefix {nonce}. "
        + ("The quick brown fox jumps over the lazy dog. " * 120)
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": long_prefix + " Reply with one word: ok"}
        ],
        "max_tokens": 1,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    first = request_json("POST", "/v1/chat/completions", payload)
    second = request_json("POST", "/v1/chat/completions", payload)
    out = {}
    for label, result in (("first", first), ("second", second)):
        data = result.get("json")
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        out[label] = {
            "status": result["status"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "prompt_tokens_details": usage.get("prompt_tokens_details"),
            "error": error_shape(result) if result["status"] != 200 else None,
        }
    return out


run("prefix_cache_usage_fields", summarize_prefix_cache)


def summarize_chinese_chat_stream():
    result = request_sse(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "请用中文简短回答：春天适合做什么？"}
            ],
            "max_tokens": 32,
            "temperature": 0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        max_events=80,
    )
    chunks = []
    for event in result.get("events", []):
        data = event.get("data")
        if not isinstance(data, dict):
            continue
        if data.get("choices"):
            delta = data["choices"][0].get("delta", {})
            content = delta.get("content")
            if content:
                chunks.append(content)
    content = "".join(chunks)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", content))
    return {
        "status": result["status"],
        "content": content[:800],
        "cjk_chars": cjk,
        "events": len(result.get("events", [])),
    }


run("chinese_user_prompt_stream", summarize_chinese_chat_stream)

with open(OUT, "w", encoding="utf-8") as stream:
    json.dump(results, stream, ensure_ascii=False, indent=2)
print("WROTE", OUT, flush=True)
