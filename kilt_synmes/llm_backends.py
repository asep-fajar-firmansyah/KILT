"""Chat backends used by the SynMeS annotation stage."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List


class TransformersChat:
    """Hugging Face text-generation backend, as used by ToT4ES."""

    def __init__(self, model_id: str, device_map: str = "auto", seed: int | None = None):
        import torch
        from transformers import pipeline

        self._torch = torch
        self.model_id = model_id
        self.seed = seed
        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            tokenizer=model_id,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
        self.tokenizer = self.pipe.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        n: int = 1,
    ) -> List[str]:
        if self.seed is not None:
            self._torch.manual_seed(self.seed)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        do_sample = temperature > 0.0
        prompts = [prompt] * n if (n > 1 and do_sample) else [prompt]
        outputs = self.pipe(
            prompts,
            max_new_tokens=max_new_tokens,
            min_new_tokens=1,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=self.tokenizer.eos_token_id,
            return_full_text=False,
            batch_size=len(prompts),
        )
        texts = [item[0]["generated_text"].strip() for item in outputs]
        while len(texts) < n:
            texts.append(texts[-1])
        return texts[:n]

    def describe(self) -> str:
        devices = {str(parameter.device) for parameter in self.pipe.model.parameters()}
        return f"transformers on {', '.join(sorted(devices))}"

    def __repr__(self) -> str:
        return f"TransformersChat(model={self.model_id})"


class OllamaChat:
    """Ollama `/api/chat` backend for locally served models."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:11434",
        seed: int | None = None,
        timeout: float = 300.0,
        options: Dict[str, object] | None = None,
    ):
        scheme = urllib.parse.urlparse(base_url).scheme
        if scheme not in ("http", "https"):
            raise ValueError(f"Ollama base URL must be http(s): {base_url}")
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.timeout = timeout
        self.options = dict(options or {})

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        n: int = 1,
    ) -> List[str]:
        outputs = []
        for offset in range(n):
            options = {"temperature": temperature, "num_predict": max_new_tokens, **self.options}
            if self.seed is not None:
                options["seed"] = self.seed + offset
            payload = {
                "model": self.model_id,
                "messages": messages,
                "stream": False,
                "options": options,
            }
            request = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Ollama request failed ({error.code}) for model '{self.model_id}' "
                    f"at {self.base_url}: {detail or error.reason}. "
                    "Check `ollama list` and pull the model if it is missing."
                ) from error
            except urllib.error.URLError as error:
                raise RuntimeError(
                    f"Cannot reach the Ollama server at {self.base_url}: {error.reason}. "
                    "Start it with `ollama serve` or set --ollama-url."
                ) from error
            outputs.append(body.get("message", {}).get("content", "").strip())
        return outputs

    def _get(self, path: str) -> dict:
        request = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def describe(self) -> str:
        """Report server version and where the model is currently resident."""
        try:
            version = self._get("/api/version").get("version", "unknown")
        except (urllib.error.URLError, OSError, ValueError) as error:
            return f"unreachable at {self.base_url} ({error})"

        placement = "not loaded yet"
        try:
            for model in self._get("/api/ps").get("models", []):
                if model.get("name", "").startswith(self.model_id):
                    total = model.get("size", 0)
                    vram = model.get("size_vram", 0)
                    share = round(100 * vram / total) if total else 0
                    placement = f"{share}% GPU / {100 - share}% CPU, {vram / 1e9:.1f} GB VRAM"
                    break
        except (urllib.error.URLError, OSError, ValueError):
            placement = "unknown"
        return f"ollama {version} at {self.base_url}, {placement}"

    def __repr__(self) -> str:
        return f"OllamaChat(model={self.model_id}, base_url={self.base_url})"


class VLLMChat:
    """Chat through a vLLM OpenAI-compatible API."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:8000/v1",
        seed: int | None = None,
        timeout: float = 300.0,
    ):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"vLLM base URL must be http(s): {base_url}")
        if not model_id:
            raise ValueError("vLLM model ID must not be empty")
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.seed = seed
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        n: int = 1,
    ) -> List[str]:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_new_tokens,
            "n": n,
            "stream": False,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("VLLM_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"vLLM request failed ({error.code}) for model '{self.model_id}' "
                f"at {self.base_url}: {detail or error.reason}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Cannot reach the vLLM server at {self.base_url}: {error.reason}"
            ) from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("Invalid JSON in vLLM chat completion response") from error
        try:
            choices = body["choices"]
            texts = [choice["message"]["content"] for choice in choices]
        except (KeyError, TypeError) as error:
            raise RuntimeError("Invalid vLLM chat completion response") from error
        if len(texts) != n or not all(isinstance(text, str) for text in texts):
            raise RuntimeError(f"vLLM returned invalid chat choices; expected {n} text responses")
        return [text.strip() for text in texts]

    def describe(self) -> str:
        return f"vLLM at {self.base_url}"


def build_backend(
    spec: str,
    seed: int | None = None,
    ollama_url: str = "http://localhost:11434",
    ollama_options: Dict[str, object] | None = None,
    vllm_url: str = "http://localhost:8000/v1",
):
    """Build a chat backend from `heuristic`, `ollama:`, `vllm:`, or `hf:`."""
    if spec == "heuristic":
        return None
    if spec.startswith("ollama:"):
        return OllamaChat(
            spec[len("ollama:") :], base_url=ollama_url, seed=seed, options=ollama_options
        )
    if spec.startswith("vllm:"):
        return VLLMChat(spec[len("vllm:") :], base_url=vllm_url, seed=seed)
    model_id = spec[len("hf:") :] if spec.startswith("hf:") else spec
    return TransformersChat(model_id, seed=seed)
