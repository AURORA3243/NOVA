import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


def parse_provider_spec(spec: str) -> tuple[str, str]:
    """Parses 'provider:model' specs (e.g. 'openai:gpt-3.5-turbo', 'anthropic:claude-3-haiku-20240307', 'ollama:qwen2.5:0.5b', 'hf:...')."""
    clean = (spec or "").strip()
    if ":" not in clean:
        raise ValueError(f"Provider spec must be '<provider>:<model>', got {spec!r}")
    provider, model = clean.split(":", 1)
    provider = provider.lower().strip()
    model = model.strip()
    if provider not in ("openai", "anthropic", "ollama", "hf") or not model:
        raise ValueError(f"Unsupported provider spec: {spec!r}")
    return provider, model


class ExternalModelBackend:
    """
    Lightweight, zero-extra-dependency adapter wrapping legacy/external LLM APIs and local runners
    so NOVA-3's Z3 Gatekeeper, GoT DAG backtracking, Strict Consensus, and bwrap sandbox govern any model.
    """

    def __init__(
        self,
        provider_spec: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 90,
    ) -> None:
        self.spec = provider_spec
        self.provider, self.model_name = parse_provider_spec(provider_spec)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self._hf_engine: Any = None

    def _post_json(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"{self.provider} HTTP {exc.code}: {body}") from exc

    def _load_hf_engine(self) -> Any:
        if self._hf_engine is None:
            from nova_gpu_brain import NovaSmartEngine

            self._hf_engine = NovaSmartEngine(model_id=self.model_name)
        return self._hf_engine

    def generate_messages(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 240,
        temperature: float = 0.0,
    ) -> str:
        """Dispatches chat messages to openai / anthropic / ollama / hf and returns raw assistant text."""
        if self.provider == "openai":
            key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not set for openai backend.")
            base = (self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            data = self._post_json(
                f"{base}/chat/completions",
                {"Authorization": f"Bearer {key}"},
                {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            )
            return data["choices"][0]["message"]["content"].strip()

        if self.provider == "anthropic":
            key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set for anthropic backend.")
            base = (self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1").rstrip("/")
            sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
            chat_msgs = [m for m in messages if m.get("role") != "system"]
            payload: Dict[str, Any] = {
                "model": self.model_name,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": chat_msgs,
            }
            if sys_parts:
                payload["system"] = "\n\n".join(sys_parts)
            data = self._post_json(
                f"{base}/messages",
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
                payload,
            )
            blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            return "\n".join(blocks).strip()

        if self.provider == "ollama":
            base = (self.base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
            data = self._post_json(
                f"{base}/api/chat",
                {},
                {
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": temperature},
                },
            )
            return data.get("message", {}).get("content", "").strip()

        # hf:<model_id> via Split-VRAM NovaSmartEngine
        engine = self._load_hf_engine()
        reply, _ = engine.generate_fast(messages, max_tokens=max_tokens)
        return reply
