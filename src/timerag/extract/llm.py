"""The only place that talks to a language model. Every reply is saved on disk."""

import hashlib
import json
import urllib.request
from pathlib import Path

from pydantic import BaseModel


class LLM:
    def __init__(self, settings: dict, cache_folder: Path):
        self.settings = settings
        self.cache_folder = cache_folder

    def _request_body(self, prompt: str, schema: type[BaseModel], options: dict) -> dict:
        return {
            "model": self.settings["model"],
            "messages": [{"role": "user", "content": prompt}],
            "format": schema.model_json_schema(),  # Ollama forces the reply into this shape
            "stream": False,
            "options": {
                "temperature": self.settings["temperature"],
                "num_ctx": self.settings["num_ctx"],
                "num_predict": self.settings["max_reply_tokens"],
                **options,
            },
        }

    def _send(self, body: dict) -> str:
        request = urllib.request.Request(
            self.settings["url"],
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.settings["timeout_seconds"]) as reply:
            return json.load(reply)["message"]["content"]

    def ask(self, prompt: str, schema: type[BaseModel], **options) -> BaseModel:
        """Return the reply as `schema`. Raises ValueError if the reply does not fit it.

        `options` can replace Ollama settings for one question, e.g. temperature and seed.
        """
        body = self._request_body(prompt, schema, options)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cache_file = self.cache_folder / f"{key}.json"
        if cache_file.exists():
            reply = json.loads(cache_file.read_text())["reply"]
        else:
            reply = self._send(body)
            self.cache_folder.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"request": body, "reply": reply}, indent=1))
        return schema.model_validate_json(reply)
