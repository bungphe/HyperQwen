"""How the bench/ scripts reach the server: the key, the URL, the model, the request, the stream and /metrics.

Every script runs as `python bench/<script>.py`, which puts bench/ on sys.path, so `import harness` needs no
path setup. Stdlib only: the scripts run on the venv's bare Python.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def client_key():
    """resolve_client_key in resolve_api_key.sh: OPENAI_API_KEY, else VLLM_API_KEY, else api_key.txt, else
    "EMPTY" (a server that bound no key ignores it). test_harness.py runs both and compares."""
    for name in ("OPENAI_API_KEY", "VLLM_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    path = os.path.join(REPO, "api_key.txt")
    if os.path.isfile(path):
        with open(path, newline="") as f:
            return f.read().rstrip("\n")
    return "EMPTY"


def base_url():
    """The server root: VLLM_API if set, else http://127.0.0.1:${PORT:-18020}. A trailing /v1 on VLLM_API is
    dropped, because five scripts documented VLLM_API with it."""
    api = os.environ.get("VLLM_API", "").rstrip("/")
    if api:
        return api.removesuffix("/v1")
    return "http://127.0.0.1:" + os.environ.get("PORT", "18020")


def model():
    """VLLM_MODEL if set, else the first id the server lists on /v1/models. vLLM serves a request that names no
    model with that same model, so the scripts' payloads leave it out and only `vllm bench serve` needs this."""
    if os.environ.get("VLLM_MODEL"):
        return os.environ["VLLM_MODEL"]
    with urllib.request.urlopen(request("/v1/models"), timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def request(path, payload=None, extra_headers=None):
    """A request to base_url() + path with the key; a payload makes it a JSON POST, naming VLLM_MODEL if set and
    the payload names no model. extra_headers allows callers to attach X-Client or Accept without altering defaults."""
    headers = {"Authorization": "Bearer " + client_key()}
    if extra_headers:
        headers.update(extra_headers)
    data = None
    if payload is not None:
        if os.environ.get("VLLM_MODEL"):
            payload = {"model": os.environ["VLLM_MODEL"], **payload}
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    return urllib.request.Request(base_url() + path, data=data, headers=headers)


def post(path, payload, timeout=1200):
    """JSON POST to base_url() + path; returns the decoded JSON body."""
    with urllib.request.urlopen(request(path, payload), timeout=timeout) as r:
        return json.load(r)


def stream(path, payload, timeout=1800, extra_headers=None):
    """POST a streaming request and yield each SSE data frame, decoded, until [DONE]. Lines that are not data
    (the blank separators, a `: keep-alive` comment) are skipped. EOF before [DONE] is a failed request,
    even if some tokens or usage arrived. An error frame is a failure even when followed by [DONE].
    The caller times the frames itself."""
    hdrs = {"Accept": "text/event-stream"}
    if extra_headers:
        hdrs.update(extra_headers)
    with urllib.request.urlopen(request(path, payload, extra_headers=hdrs), timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                return
            frame = json.loads(body)
            if isinstance(frame, dict) and "error" in frame:
                error = frame["error"]
                detail = error.get("message", error) if isinstance(error, dict) else error
                raise ConnectionError(f"SSE request failed: {detail}")
            yield frame
    raise ConnectionError("SSE stream closed before [DONE]; response is incomplete")


def samples(timeout=30):
    """GET /metrics as a list of (name, labels, value), one per sample line. labels is the raw "{...}" text,
    "" when the line has none. Label values may hold spaces, so the labels end at the last "}"."""
    with urllib.request.urlopen(request("/metrics"), timeout=timeout) as r:
        text = r.read().decode()
    out = []
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        brace, space = line.find("{"), line.find(" ")
        if 0 <= brace < space:
            end = line.rindex("}") + 1
            name, labels, rest = line[:brace], line[brace:end], line[end:]
        else:
            name, labels, rest = line[:space], "", line[space:]
        out.append((name, labels, float(rest.split()[0])))
    return out


def metrics(*names, timeout=30):
    """{name: value summed over its label sets, so over engines} for each of names present on /metrics. Names
    match exactly, so a counter's <name>_created line never adds to <name>_total."""
    out = {}
    for name, _, value in samples(timeout):
        if name in names:
            out[name] = out.get(name, 0.0) + value
    return out


SPEC = ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_total")
SPEC_FULL = SPEC + ("vllm:spec_decode_num_draft_tokens_total",)


def spec():
    """(drafts, accepted tokens) so far. Over a window, tokens/step is 1 + accepted delta / drafts delta."""
    m = metrics(*SPEC)
    return m.get(SPEC[0], 0.0), m.get(SPEC[1], 0.0)


def spec_full(metrics_url=None, timeout=30):
    """(drafts, accepted tokens, drafted tokens) from /metrics (or an explicit metrics_url such as :18020/metrics)."""
    if metrics_url:
        with urllib.request.urlopen(urllib.request.Request(metrics_url, headers={"Authorization": "Bearer " + client_key()}), timeout=timeout) as r:
            text = r.read().decode()
        vals = {}
        for line in text.splitlines():
            if not line or line[0] == "#":
                continue
            brace, space = line.find("{"), line.find(" ")
            name = line[:brace] if 0 <= brace < space else line[:space]
            if name in SPEC_FULL:
                rest = line[line.rindex("}") + 1:] if 0 <= brace < space else line[space:]
                vals[name] = vals.get(name, 0.0) + float(rest.split()[0])
    else:
        vals = metrics(*SPEC_FULL, timeout=timeout)
    return vals.get(SPEC_FULL[0], 0.0), vals.get(SPEC_FULL[1], 0.0), vals.get(SPEC_FULL[2], 0.0)


def spec_delta(before, after):
    """Diff two spec_full() tuples into drafts/accepted/drafted counts, acceptance_rate and tokens_per_step."""
    drafts = max(0.0, after[0] - before[0])
    accepted = max(0.0, after[1] - before[1])
    drafted = max(0.0, after[2] - before[2])
    return {
        "drafts": drafts,
        "accepted": accepted,
        "drafted": drafted,
        "acceptance_rate": (accepted / drafted) if drafted > 0 else None,
        "tokens_per_step": (1.0 + accepted / drafts) if drafts > 0 else None,
    }


def request_identity(payload):
    """Canonical request for greedy parity SHA-256: drops model id and normalizes random tool_call_id values."""
    body = json.loads(json.dumps(payload))
    body.pop("model", None)
    ids = {}
    for msg in body.get("messages", []):
        for call in msg.get("tool_calls") or []:
            cid = call.get("id")
            if cid is not None:
                call["id"] = ids.setdefault(cid, f"tool_{len(ids)}")
        tid = msg.get("tool_call_id")
        if tid is not None:
            msg["tool_call_id"] = ids.setdefault(tid, f"tool_{len(ids)}")
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def stream_chat_metrics(path, payload, timeout=1800, token_counter=None, extra_headers=None):
    """Stream /v1/chat/completions and measure semantic TTFT, uncached prefill_tok_s, and stable-prefix decode_tok_s.

    Ignores empty/keep-alive chunks and transport-only tool_call metadata deltas when timing TTFT.
    Never derives decode_tok_s from SSE chunk counts or mixed reasoning/tool streams.
    """
    req_payload = {**payload, "stream": True}
    req_payload.setdefault("stream_options", {"include_usage": True})
    content_parts, reasoning_parts, tool_calls = [], [], {}
    usage, finish_reason = {}, None
    first_t = last_t = first_payload_content = None
    n_content = n_reasoning = n_tool_deltas = n_tool_meta = 0
    multiple_choices = False
    t0 = time.perf_counter()
    for frame in stream(path, req_payload, timeout=timeout, extra_headers=extra_headers):
        if frame.get("usage"):
            usage = frame["usage"]
        choices = frame.get("choices") or []
        if len(choices) > 1 or any(ch.get("index", 0) != 0 for ch in choices):
            multiple_choices = True
        for ch in choices:
            delta = ch.get("delta") or {}
            got = False
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                reasoning_parts.append(reasoning)
                n_reasoning += 1
                got = True
            if delta.get("content"):
                content_parts.append(delta["content"])
                n_content += 1
                got = True
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", len(tool_calls))
                slot = tool_calls.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                if tc.get("id") and not slot["id"]:
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    args_val = fn["arguments"]
                    slot["arguments"] += args_val if isinstance(args_val, str) else json.dumps(args_val)
                if fn.get("name") or fn.get("arguments"):
                    n_tool_deltas += 1
                    got = True
                else:
                    n_tool_meta += 1
            if got:
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                    first_payload_content = delta.get("content") or ""
                last_t = now
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
    t_end = time.perf_counter()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    ttft_s = (first_t - t0) if first_t is not None else None
    prefill_tok_s = None
    if pt is not None and ttft_s and ttft_s > 0:
        uncached = pt - (cached or 0)
        if uncached > 0:
            prefill_tok_s = uncached / ttft_s
    decode_tok_s = None
    decode_reason = None
    duration = (last_t - first_t) if first_t is not None and last_t is not None and last_t > first_t else None
    if tool_calls or n_tool_deltas:
        decode_reason = "tool_call_stream_excluded"
    elif reasoning or n_reasoning:
        decode_reason = "reasoning_stream_excluded"
    elif multiple_choices:
        decode_reason = "multiple_choices_excluded"
    elif token_counter is None:
        decode_reason = "token_counter_required"
    elif not first_payload_content:
        decode_reason = "first_content_payload_unavailable"
    elif n_content < 2 or duration is None:
        decode_reason = "single_content_payload"
    else:
        full_ids = token_counter(content)
        first_ids = token_counter(first_payload_content)
        if content.startswith(first_payload_content) and full_ids[:len(first_ids)] == first_ids and len(full_ids) > len(first_ids):
            decode_tok_s = (len(full_ids) - len(first_ids)) / duration
        else:
            decode_reason = "unstable_first_payload_prefix"
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": ttft_s,
        "total_s": t_end - t0,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "decode_unavailable_reason": decode_reason,
        "n_content_deltas": n_content,
        "n_reasoning_deltas": n_reasoning,
        "n_tool_deltas": n_tool_deltas,
        "n_tool_metadata_deltas": n_tool_meta,
    }


if __name__ == "__main__":
    # The bash scripts call `python3 bench/harness.py spec` for "drafts accepted" and `model` for the name to
    # give `vllm bench serve`. With no server, or a reply they cannot read, they print nothing on stdout, as
    # `curl -s` did, and one line on stderr instead of a traceback.
    commands = {"spec": lambda: print(*spec()), "model": lambda: print(model())}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: harness.py spec|model")
    try:
        commands[sys.argv[1]]()
    except (OSError, ValueError, LookupError) as e:
        sys.exit(f"harness.py {sys.argv[1]}: {e}")
