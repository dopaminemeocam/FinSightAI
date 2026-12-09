"""
llm_client.py - Minimal OpenAI-compatible chat client shared by steps 8, 10 and 10-vision.

Uses only urllib (no extra dependency). Features: retry on 429/5xx, drops optional parameters the
server rejects (400/422), JSON extraction from fenced replies, image attachments (base64 JPEG) and an
on-disk response cache so re-runs do not spend quota.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Provider presets (the model name can be overridden with --model)
PROVIDERS = {
    "openrouter": dict(base_url="https://openrouter.ai/api/v1",
                       model="openai/gpt-oss-20b",   # the :free variant was removed; this one is paid (cheap)
                       key_env="OPENROUTER_API_KEY", reasoning_style="openrouter"),
    "groq":       dict(base_url="https://api.groq.com/openai/v1",
                       model="openai/gpt-oss-20b",
                       key_env="GROQ_API_KEY", reasoning_style="openai"),
    "ollama":     dict(base_url="http://localhost:11434/v1",
                       model="gpt-oss:20b",
                       key_env=None, reasoning_style="openai"),
    "custom":     dict(base_url=None, model=None, key_env="LLM_API_KEY",
                       reasoning_style="openai"),
}


class LLMError(RuntimeError):
    pass


class LLMTooLarge(LLMError):
    """429 'Request too large' (one request exceeds the per-minute token limit): retrying is useless, split it."""


class LLMFatal(LLMError):
    """Configuration error (bad key, unknown model...): stop the whole run instead of retrying."""


class LLMRateLimited(LLMFatal):
    """Rate limited with a wait that is too long (e.g. daily token quota used up): stop and re-run later (cached)."""


def rate_limit_kind(body: str) -> str:
    """Name of the limit reported in a Groq 429 message, e.g. 'tokens per day (TPD)'. Empty if not recognised."""
    m = re.search(r"on (requests|tokens|output tokens|input tokens) per (minute|day|hour|second)(?: \((\w+)\))?",
                  body or "")
    return f"{m.group(1)} per {m.group(2)}" + (f" ({m.group(3)})" if m.group(3) else "") if m else ""


def extract_json(text: str):
    """Parse a JSON object from a model reply, tolerating ```json fences and text around the object."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise ValueError("no json")


class LLM:
    def __init__(self, base_url, model, api_key, reasoning_effort="low",
                 reasoning_style="openai", max_tokens=8000, timeout=180,
                 max_retries=6, sleep=0.0, cache_dir=None, max_wait=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key = model, api_key
        self.reasoning_effort, self.reasoning_style = reasoning_effort, reasoning_style
        self.max_tokens, self.timeout = max_tokens, timeout
        self.max_retries, self.sleep = max_retries, sleep
        # a 429 asking to wait longer than this stops the run (default 600 s; env LLM_MAX_WAIT_SECONDS)
        self.max_wait = float(max_wait if max_wait is not None else os.environ.get("LLM_MAX_WAIT_SECONDS", 600))
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.drop = set()          # optional parameters the server rejected -> never send again
        self.n_calls = self.n_cached = 0

    def _payload(self, messages):
        p = {"model": self.model, "messages": messages,
             "temperature": 0, "max_tokens": self.max_tokens}
        if "response_format" not in self.drop:
            p["response_format"] = {"type": "json_object"}
        if self.reasoning_effort and "reasoning" not in self.drop:
            if self.reasoning_style == "openrouter":
                p["reasoning"] = {"effort": self.reasoning_effort}
            else:
                p["reasoning_effort"] = self.reasoning_effort
        return p

    def _post(self, payload):
        # Cloudflare (Groq...) blocks the default "Python-urllib" User-Agent -> HTTP 403 code 1010
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "User-Agent": "Mozilla/5.0 (compatible; step10-llm-cleanup/1.0)"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _chat_raw(self, messages):
        """One call with retry on 429/5xx; drops optional parameters when the server answers 400/422."""
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post(self._payload(messages))
                self.n_calls += 1
                return data
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:500]
                last = f"HTTP {e.code}: {body}"
                if e.code in (400, 422):
                    if "response_format" not in self.drop:
                        self.drop.add("response_format"); continue
                    if "reasoning" not in self.drop:
                        self.drop.add("reasoning"); continue
                    raise LLMError(last)
                if e.code == 429 and "Request too large" in body:
                    raise LLMTooLarge(last)
                if e.code in (401, 402, 403, 404):
                    raise LLMFatal(f"{last}\n -> check the API key / model name (--model) / provider credit"
                                   + ("\n   (403 code 1010 = Cloudflare blocked the client; try another network "
                                      "or turn off the VPN)" if "1010" in body else ""))
                if e.code in (429, 500, 502, 503, 504):
                    wait = e.headers.get("Retry-After")
                    wait = float(wait) if wait and wait.replace(".", "", 1).isdigit() \
                        else min(60, 5 * (2 ** attempt))
                    kind = rate_limit_kind(body)
                    if wait > self.max_wait:
                        raise LLMRateLimited(
                            f"{last[:300]}\n -> the provider asks to wait {wait / 60:.0f} min"
                            + (f" (limit: {kind})" if kind else "")
                            + ". Stopping instead of waiting. Finished calls are cached: re-run the same command "
                              "after that time (or switch model / upgrade the plan) to resume where it stopped.")
                    print(f"    [LLM] {e.code}" + (f" ({kind})" if kind else "")
                          + f" - waiting {wait:.0f}s before retrying ({attempt + 1}/{self.max_retries})",
                          file=sys.stderr)
                    time.sleep(wait); continue
                raise LLMError(last)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(min(30, 3 * (attempt + 1)))
        raise LLMError(f"Out of retries. Last error: {last}")

    def chat_json(self, system, user, json_retries=2, images=None):
        """Send one chat request and return the parsed JSON object. images: list[bytes] (JPEG)."""
        h = hashlib.sha256()
        h.update(json.dumps([self.model, system, user], ensure_ascii=False).encode())
        for im in images or []:
            h.update(im)
        cf = self.cache_dir / f"{h.hexdigest()[:24]}.json" if self.cache_dir else None
        if cf and cf.exists():
            self.n_cached += 1
            return json.loads(cf.read_text(encoding="utf-8"))

        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(im).decode()}}
                for im in images]
        else:
            content = user
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for attempt in range(json_retries + 1):
            data = self._chat_raw(messages)
            ch = (data.get("choices") or [{}])[0]
            text = ((ch.get("message") or {}).get("content") or "").strip()
            if not text:
                hint = ("empty content"
                        + (" (finish_reason=length: reasoning used up all tokens -> raise --max-tokens "
                           "or lower --chunk-rows)" if ch.get("finish_reason") == "length" else ""))
                if attempt == json_retries:
                    raise LLMError(hint)
                continue
            try:
                obj = extract_json(text)
                if cf:
                    cf.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
                if self.sleep:
                    time.sleep(self.sleep)
                return obj
            except ValueError:
                messages = messages[:2] + [
                    {"role": "assistant", "content": text[:2000]},
                    {"role": "user", "content": "That was not valid JSON. Reply with ONLY the JSON object."}]
        raise LLMError("the LLM did not return valid JSON after several attempts")


def build_llm(args, out_dir) -> LLM:
    """Create an LLM from argparse options (--provider/--model/--base-url/--api-key/...)."""
    preset = PROVIDERS[args.provider]
    base_url = args.base_url or os.environ.get("LLM_BASE_URL") or preset["base_url"]
    model = args.model or os.environ.get("LLM_MODEL") or preset["model"]
    key = args.api_key or (os.environ.get(preset["key_env"]) if preset["key_env"] else None) \
        or os.environ.get("LLM_API_KEY")
    if not base_url or not model:
        sys.exit("Missing --base-url / --model (or use --provider openrouter|groq|ollama)")
    if args.provider != "ollama" and not key:
        sys.exit(f"Missing API key: set the environment variable {preset['key_env']} or pass --api-key")
    return LLM(base_url, model, key,
               reasoning_effort=None if args.reasoning_effort in ("", "none") else args.reasoning_effort,
               reasoning_style=preset["reasoning_style"], max_tokens=args.max_tokens,
               max_retries=args.max_retries, sleep=args.sleep,
               cache_dir=None if args.no_cache else Path(out_dir) / "_llm_cache")
