"""Turns text into numbers (an embedding) with Ollama. Every embedding is saved on disk."""

import hashlib
import json
import urllib.request
from pathlib import Path


class Embedder:
    def __init__(self, settings: dict, cache_folder: Path):
        self.settings = settings
        self.cache_folder = cache_folder
        self.loaded: dict[str, list[float]] = {}  # read from disk once, then kept in memory

    def _send(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.settings["model"], "input": texts}
        request = urllib.request.Request(
            self.settings["url"],
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.settings["timeout_seconds"]) as reply:
            return json.load(reply)["embeddings"]

    def _cache_file(self, text: str) -> Path:
        key = hashlib.sha256(json.dumps([self.settings["model"], text]).encode()).hexdigest()
        return self.cache_folder / f"{key}.json"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Only texts that are not on disk yet are sent, all in one request."""
        missing = [text for text in dict.fromkeys(texts) if text not in self.loaded]
        new = [text for text in missing if not self._cache_file(text).exists()]
        if new:
            vectors = self._send(new)
            self.cache_folder.mkdir(parents=True, exist_ok=True)
            for text, vector in zip(new, vectors, strict=True):
                self._cache_file(text).write_text(json.dumps(vector))
        for text in missing:
            self.loaded[text] = json.loads(self._cache_file(text).read_text())
        return [self.loaded[text] for text in texts]

    # The model was trained with a label in front of each text, so both kinds need theirs.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.settings["document_label"] + text for text in texts])

    def embed_question(self, text: str) -> list[float]:
        return self._embed([self.settings["question_label"] + text])[0]
