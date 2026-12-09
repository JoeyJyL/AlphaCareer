"""LLM access for every stage (agents of Eq. 1, Sec. 4.2; extractor, consolidator and verifier, Sec. 5.2-5.3).

`LLM` is a stdlib client for the /v1/chat/completions endpoint of vLLM (OpenAI-compatible): one user
message, temperature 0.2, thinking disabled (Sec. 6.2, Implementation), the max_tokens of each stage,
retries with backoff and an optional JSONL disk cache keyed by sha256(model, prompt, temperature,
max_tokens). Any callable prompt -> str can stand in for it (the tests use a scripted mock).
"""
import functools
import hashlib
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_TOKENS = {"agent": 8000, "extract": 3000, "consolidate": 4000, "verify": 400}


def pmap(fn, items, workers=16):
    """Order-preserving parallel map (thread pool)."""
    items = list(items)
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        return list(ex.map(fn, items))


class LLM:
    def __init__(self, url, model, temperature=0.2, max_tokens=4000, cache=None, retries=4, timeout=900,
                 api_key="EMPTY"):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.retries, self.timeout, self.api_key = retries, timeout, api_key
        self.cache_file, self._cache, self._lock = Path(cache) if cache else None, {}, threading.Lock()
        if self.cache_file and self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._cache.setdefault(row["key"], row["text"])

    def for_stage(self, stage):
        """This client as a prompt -> str callable with the stage's max_tokens."""
        return functools.partial(self, max_tokens=MAX_TOKENS[stage])

    def __call__(self, prompt, max_tokens=None):
        max_tokens = max_tokens or self.max_tokens
        key = hashlib.sha256(json.dumps([self.model, prompt, self.temperature, max_tokens]).encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": self.temperature, "max_tokens": max_tokens,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    text = json.load(r)["choices"][0]["message"]["content"] or ""
                break
            except (OSError, ValueError, KeyError, IndexError, TypeError) as e:  # network, HTTP, bad reply
                if attempt == self.retries - 1:
                    raise RuntimeError(f"LLM call failed after {self.retries} attempts: {e}") from e
                time.sleep(min(2 ** (attempt + 1), 30))
        with self._lock:
            if key not in self._cache and self.cache_file:
                with self.cache_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "text": text}) + "\n")
            return self._cache.setdefault(key, text)


def parse_json(text, expect="object"):
    """The outermost JSON object (or array) of a reply, after removing <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).split("</think>")[-1]
    text = re.sub(r"^\s*```[\w-]*\s*$", "", text, flags=re.M)
    lo, hi, kind = ("{", "}", dict) if expect == "object" else ("[", "]", list)
    i, j = text.find(lo), text.rfind(hi)
    if i < 0 or j < i:
        return None
    for s in (text[i:j + 1], re.sub(r",\s*([}\]])", r"\1", text[i:j + 1])):
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        return obj if isinstance(obj, kind) else None
    return None
