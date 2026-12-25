"""Reads config.toml from the project folder."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config.toml"


def load_config() -> dict:
    return tomllib.loads(CONFIG_FILE.read_text())


def folder(config: dict, name: str) -> Path:
    return ROOT / config["paths"][name]
