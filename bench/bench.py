#!/usr/bin/env python3
"""Quick speed and sanity check of an OpenAI-compatible chat endpoint (stdlib only, about 1-2 minutes).

Usage:
  python3 bench.py BASE_URL MODEL LABEL [--api-key KEY] [--thinking-off JSON]

  BASE_URL      e.g. http://127.0.0.1:8080 or http://127.0.0.1:8080/v1
  --thinking-off  JSON merged into each request to switch thinking off. The default
                  '{"chat_template_kwargs": {"reasoning_effort": "off"}}' fits Qwen 4; DeepSeek V4.1 uses
                  '{"chat_template_kwargs": {"thinking": false}}'. Use '{}' for models without thinking.

c1: 3 sequential streamed answers (Czech text, Python code, Slovak e-mail), max_tokens 384.
c8: 8 parallel streamed answers, max_tokens 256, after a warm-up batch of 8 (catches kernel JIT for batched shapes).
Decode tok/s is a client-side estimate: (completion tokens - 1) / (last chunk time - first chunk time).
"bad_chars" is a simple count of CJK/Hangul/Cyrillic characters, not a language check. "empty_answers" counts
successful answers with fewer than 20 visible characters. Failed requests have null timings and are excluded from
throughput; c8 throughput is marked partial when any worker failed.
Prints one JSON line.
"""
import argparse, json, re, statistics, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("base_url"); ap.add_argument("model"); ap.add_argument("label")
ap.add_argument("--api-key", default=None)
ap.add_argument("--thinking-off", default='{"chat_template_kwargs": {"reasoning_effort": "off"}}')
args = ap.parse_args()
BASE = args.base_url.rstrip("/")
URL = BASE + ("/chat/completions" if BASE.endswith("/v1") else "/v1/chat/completions")
try:
    THINKING_OFF = json.loads(args.thinking_off)
except ValueError:
    ap.error("--thinking-off must be valid JSON")
if not isinstance(THINKING_OFF, dict):
    ap.error("--thinking-off must be a JSON object")
HEADERS = {"Content-Type": "application/json"}
if args.api_key:
    HEADERS["Authorization"] = "Bearer " + args.api_key

P = ["Napiš podrobný článek o tom, jak malá firma přechází z papírových faktur na elektronické. Piš česky, v odstavcích.",
     "Write a Python module that parses a CSV of invoices, validates fields and prints a summary per customer. Include docstrings.",
     "Napíš po slovensky formálny e-mail zákazníkovi, ktorý sa sťažuje na oneskorenú dodávku tovaru, a navrhni riešenie.",
     "Vysvětli česky rozdíl mezi zálohováním a archivací dat a uveď příklady použití ve firmě.",
     "Shrň česky hlavní body, na které si dát pozor při smlouvě o dodávce IT služeb.",
     "Write a SQL schema for a ticketing system with users, tickets, comments and SLA, then explain the indexes.",
     "Napíš po slovensky návod pre používateľa, ako si nastaviť dvojfaktorové overenie pri e-mailovom účte.",
     "Navrhni česky osnovu školení o bezpečném používání AI asistenta pro zaměstnance."]
BAD = re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ]")
CITY = "Testville-42"  # synthetic place name for the tool-call check


def chat(prompt, max_tokens, extra=None):
    """One streamed request. Returns a dict; 'error' is set when the request failed or the stream was incomplete."""
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "stream": True, "stream_options": {"include_usage": True}}
    body.update(THINKING_OFF)
    body.update(extra or {})
    out = {"ttft": None, "tok": None, "decode": None, "text": "", "reasoning": "", "tools": {}, "finish": None,
           "error": None, "server_error": None}
    want_tools = bool((extra or {}).get("tools"))
    t0 = time.monotonic(); first = last = None; done = False
    try:
        req = urllib.request.Request(URL, json.dumps(body).encode(), HEADERS)
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                d = json.loads(data)
                if d.get("error"):
                    out["server_error"] = str(d["error"])[:200]
                if d.get("usage"):
                    out["tok"] = d["usage"].get("completion_tokens")
                for c in d.get("choices", []):
                    delta = c.get("delta", {})
                    got = False
                    if delta.get("content"):
                        out["text"] += delta["content"]; got = True
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        out["reasoning"] += rc; got = True
                    for tc in delta.get("tool_calls") or []:
                        slot = out["tools"].setdefault(tc.get("index", 0), {"name": "", "arguments": "", "id": "", "type": ""})
                        slot["id"] += tc.get("id") or ""
                        slot["type"] = tc.get("type") or slot["type"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        if want_tools and fn.get("arguments"):
                            got = True
                    if c.get("finish_reason"):
                        if out["finish"] and out["finish"] != c["finish_reason"]:
                            out["server_error"] = f"conflicting finish_reason {out['finish']} / {c['finish_reason']}"
                        out["finish"] = c["finish_reason"]
                    if got:
                        now = time.monotonic(); first = first or now; last = now
    except Exception as e:  # network error, HTTP error, bad JSON
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    tok = out["tok"]
    if out["server_error"]:
        out["error"] = "server error in stream: " + out["server_error"]
    elif out["finish"] not in ("stop", "length", "tool_calls"):
        out["error"] = f"bad finish_reason: {out['finish']}" if out["finish"] else "incomplete stream"
    elif not done:
        out["error"] = "incomplete stream"
    elif not isinstance(tok, int) or isinstance(tok, bool) or tok < 0:
        out["error"] = "missing or invalid completion_tokens in usage (server must support stream_options.include_usage)"
    elif first is None or tok == 0:
        out["error"] = "no generated content"
    if out["error"]:
        out["tok"] = None
        return out
    if first is not None:
        out["ttft"] = round(first - t0, 3)
        if out["tok"] and out["tok"] > 1 and last > first:
            out["decode"] = round((out["tok"] - 1) / (last - first), 1)
    return out


def parallel(prompts, max_tokens):
    res = [None] * len(prompts)

    def run(i):
        res[i] = chat(prompts[i], max_tokens)
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    t0 = time.monotonic()
    [t.start() for t in th]; [t.join() for t in th]
    return res, time.monotonic() - t0


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


result = {"label": args.label, "model": args.model}
warm = [chat("Ahoj", 16), chat("Napiš jednu větu o počasí.", 64)]
c1 = [chat(p, 384) for p in P[:3]]
result["c1_decode"] = [x["decode"] for x in c1]
result["c1_ttft"] = [x["ttft"] for x in c1]
warm8, _ = parallel(P, 32)
c8, wall = parallel(P, 256)
ok8 = [x for x in c8 if not x["error"]]
result["c8_aggregate"] = round(sum(x["tok"] for x in ok8) / wall, 1) if ok8 else None
result["c8_partial"] = len(ok8) < len(c8)
result["c8_per_stream_median"] = med(x["decode"] for x in ok8)
result["c8_ttft_max"] = max((x["ttft"] for x in ok8 if x["ttft"] is not None), default=None)
answers = c1 + c8
result["bad_chars"] = sum(len(BAD.findall(x["text"])) for x in answers if not x["error"])
result["empty_answers"] = sum(1 for x in answers if not x["error"] and len(x["text"].strip()) < 20)
result["errors"] = {"warmup": sum(1 for x in warm + warm8 if x["error"]), "c1": sum(1 for x in c1 if x["error"]),
                    "c8": sum(1 for x in c8 if x["error"])}
first_error = next((x["error"] for x in warm + c1 + warm8 + c8 if x["error"]), None)
if first_error:
    result["first_error"] = first_error

tool = chat(f"Jaké je teď počasí v obci {CITY}?", 200, {"tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Aktuální počasí", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]})
def call_ok(call):
    try:
        arguments = json.loads(call["arguments"])
    except ValueError:
        return False
    return (call["name"] == "get_weather" and call["id"] and call["type"] in ("", "function") and isinstance(arguments, dict)
            and arguments.get("city") == CITY)


calls = list(tool["tools"].values())
tool_ok = (not tool["error"] and tool["finish"] == "tool_calls" and len(calls) > 0 and all(call_ok(c) for c in calls))
result["tool_call_ok"] = tool_ok
if tool["error"]:
    result["tool_call_error"] = tool["error"]
result["sample"] = c1[0]["text"][:160]
print(json.dumps(result, ensure_ascii=False))
