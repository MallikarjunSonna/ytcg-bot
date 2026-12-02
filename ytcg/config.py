from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHANNEL = "cosmos"  # the original English channel: config.yaml alone, no overlay


def _merge(base: dict, over: dict) -> dict:
    """Deep-merge `over` into `base`: nested dicts merge, everything else (lists too) is replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path = ROOT / "config.yaml", channel: str | None = None) -> dict:
    """config.yaml, plus channels/<channel>.yaml merged on top for any other channel."""
    load_dotenv(ROOT / ".env")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if channel and channel != DEFAULT_CHANNEL:
        overlay = ROOT / "channels" / f"{channel}.yaml"
        if not overlay.exists():
            raise SystemExit(f"Unknown channel '{channel}': {overlay} not found")
        with open(overlay, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    cfg["channel"]["id"] = channel or DEFAULT_CHANNEL
    return cfg


def resolve(p: str) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(p)
    return path if path.is_absolute() else ROOT / path
