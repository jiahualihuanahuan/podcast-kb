#!/usr/bin/env python3
"""
Unified configuration loader and validator for podcast-kb.

Reads config.yaml (or path from PODCAST_KB_CONFIG) and applies explicit
environment variable overrides. Fails fast with ConfigError on missing or
invalid settings rather than silently assuming undecided rules.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")
VALID_LLM_API_TYPES = ("ollama", "openai")


class ConfigError(ValueError):
    """Raised when config.yaml or environment overrides are invalid."""


def _validate_cron_expr(expr: str, field_name: str, allow_empty: bool = False) -> str:
    expr = (expr or "").strip()
    if not expr:
        if allow_empty:
            return ""
        raise ConfigError(f"Missing required cron expression for '{field_name}'.")
    parts = expr.split()
    if len(parts) != 5:
        raise ConfigError(
            f"Invalid 5-field cron expression for '{field_name}': {expr!r} "
            "(expected 'minute hour day month day_of_week', e.g. '0 8 * * *')."
        )
    return expr


def _resolve_path(raw: str, base_dir: Path) -> str:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load, override with env vars, and validate the YAML configuration."""
    path_str = str(config_path) if config_path else os.getenv("PODCAST_KB_CONFIG", str(DEFAULT_CONFIG_PATH))
    cfg_file = Path(path_str).expanduser().resolve()
    if not cfg_file.exists():
        raise ConfigError(
            f"Configuration file not found: {cfg_file}. "
            "Create config.yaml or set PODCAST_KB_CONFIG."
        )

    try:
        raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"Failed to parse YAML config {cfg_file}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {cfg_file} must be a YAML mapping.")

    required_sections = ("paths", "whisper", "llm", "embeddings", "digest", "rollup", "clustering", "feedback", "schedule", "server")
    missing = [s for s in required_sections if s not in raw]
    if missing:
        raise ConfigError(f"Config {cfg_file} is missing required section(s): {', '.join(missing)}")

    cfg: Dict[str, Any] = dict(raw)
    base_dir = cfg_file.parent

    # --- Environment variable overrides ---
    paths = dict(cfg["paths"])
    if os.getenv("PODCAST_MEDIA_DIR"):
        paths["media_dir"] = os.environ["PODCAST_MEDIA_DIR"]
    if os.getenv("PODCAST_OUTPUT_DIR"):
        paths["output_dir"] = os.environ["PODCAST_OUTPUT_DIR"]
    if os.getenv("PODCAST_DB"):
        paths["db_path"] = os.environ["PODCAST_DB"]
    paths["output_dir"] = _resolve_path(paths["output_dir"], base_dir)
    paths["db_path"] = _resolve_path(paths["db_path"], base_dir)
    cfg["paths"] = paths

    whisper = dict(cfg["whisper"])
    if os.getenv("WHISPER_URL"):
        whisper["url"] = os.environ["WHISPER_URL"]
    if os.getenv("WHISPER_UNLOAD_CMD") is not None:
        whisper["unload_cmd"] = os.environ["WHISPER_UNLOAD_CMD"]
    elif "unload_cmd" not in whisper:
        whisper["unload_cmd"] = ""
    exts = whisper.get("media_exts") or [".mp4", ".mkv", ".webm", ".mov"]
    whisper["media_exts"] = tuple(str(e).lower() for e in exts)
    cfg["whisper"] = whisper

    llm = dict(cfg["llm"])
    if os.getenv("LLM_API_TYPE"):
        llm["api_type"] = os.environ["LLM_API_TYPE"].strip().lower()
    for env_key in ("LLM_BASE_URL", "QWEN_ENDPOINT", "OLLAMA_URL"):
        if os.getenv(env_key):
            llm["base_url"] = os.environ[env_key].strip()
            break
    for env_key in ("LLM_MODEL", "QWEN_MODEL", "OLLAMA_MODEL"):
        if os.getenv(env_key):
            llm["model"] = os.environ[env_key].strip()
            break
    if os.getenv("LLM_API_KEY") is not None:
        llm["api_key"] = os.environ["LLM_API_KEY"]

    api_type = str(llm.get("api_type", "")).strip().lower()
    if api_type not in VALID_LLM_API_TYPES:
        raise ConfigError(
            f"Invalid llm.api_type: {api_type!r}. Must be one of {VALID_LLM_API_TYPES}."
        )
    llm["api_type"] = api_type
    llm["base_url"] = str(llm.get("base_url", "")).rstrip("/")
    if not llm["base_url"]:
        raise ConfigError("llm.base_url must be a non-empty URL.")
    if not llm.get("model"):
        raise ConfigError("llm.model must be non-empty.")
    llm["temperature"] = float(llm.get("temperature", 0.3))
    llm["num_ctx"] = int(llm.get("num_ctx", 131072))
    llm["timeout_sec"] = int(llm.get("timeout_sec", 600))
    cfg["llm"] = llm

    embeddings = dict(cfg["embeddings"])
    if os.getenv("EMBED_MODEL"):
        embeddings["model"] = os.environ["EMBED_MODEL"]
    if os.getenv("CHUNK_MIN_CHARS"):
        embeddings["chunk_min_chars"] = int(os.environ["CHUNK_MIN_CHARS"])
    if os.getenv("CHUNK_MAX_CHARS"):
        embeddings["chunk_max_chars"] = int(os.environ["CHUNK_MAX_CHARS"])
    embeddings["chunk_min_chars"] = int(embeddings.get("chunk_min_chars", 500))
    embeddings["chunk_max_chars"] = int(embeddings.get("chunk_max_chars", 800))
    if embeddings["chunk_min_chars"] <= 0 or embeddings["chunk_min_chars"] > embeddings["chunk_max_chars"]:
        raise ConfigError("embeddings.chunk_min_chars must be > 0 and <= embeddings.chunk_max_chars.")
    cfg["embeddings"] = embeddings

    # interest_tags: single source of truth is digest_config.yaml (DIGEST_CONFIG_PATH overrides).
    if "interest_tags" in cfg:
        raise ConfigError(
            f"interest_tags must not be defined in {cfg_file}; edit interest_tags in digest_config.yaml instead."
        )
    tags_file = Path(os.getenv("DIGEST_CONFIG_PATH") or (base_dir / "digest_config.yaml"))
    if not tags_file.is_file():
        raise ConfigError(f"Interest tags file not found: {tags_file} (set DIGEST_CONFIG_PATH or add digest_config.yaml).")
    try:
        tags_raw = yaml.safe_load(tags_file.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise ConfigError(f"Failed to parse YAML config {tags_file}: {exc}") from exc
    tags = tags_raw.get("interest_tags") if isinstance(tags_raw, dict) else None
    if not isinstance(tags, list) or not tags:
        raise ConfigError(f"interest_tags must be a non-empty list in {tags_file}.")
    seen_ids = set()
    normalized_tags: List[Dict[str, Any]] = []
    for idx, tag in enumerate(tags):
        if not isinstance(tag, dict) or not tag.get("id") or not tag.get("label"):
            raise ConfigError(f"interest_tags[{idx}] in {tags_file} must include 'id' and 'label'.")
        tid = str(tag["id"]).strip()
        if tid in seen_ids:
            raise ConfigError(f"Duplicate interest tag id: {tid!r}")
        seen_ids.add(tid)
        normalized_tags.append({
            "id": tid,
            "label": str(tag["label"]).strip(),
            "label_zh": str(tag.get("label_zh") or tag["label"]).strip(),
            "description": str(tag.get("description") or "").strip(),
            "keywords": [str(k).strip() for k in (tag.get("keywords") or []) if str(k).strip()],
        })
    cfg["interest_tags"] = normalized_tags
    cfg["_interest_tags_path"] = str(tags_file)

    schedule = dict(cfg["schedule"])
    if os.getenv("TZ"):
        schedule["timezone"] = os.environ["TZ"]
    if os.getenv("DAILY_DIGEST_CRON"):
        schedule["daily_digest_cron"] = os.environ["DAILY_DIGEST_CRON"]
    if os.getenv("WEEKLY_ROLLUP_CRON"):
        schedule["weekly_rollup_cron"] = os.environ["WEEKLY_ROLLUP_CRON"]
    if os.getenv("CLUSTER_REFRESH_CRON"):
        schedule["cluster_refresh_cron"] = os.environ["CLUSTER_REFRESH_CRON"]
    if os.getenv("INGEST_CRON") is not None:
        schedule["ingest_cron"] = os.environ["INGEST_CRON"]

    schedule["timezone"] = str(schedule.get("timezone") or "America/Toronto").strip()
    schedule["daily_digest_cron"] = _validate_cron_expr(schedule.get("daily_digest_cron", ""), "schedule.daily_digest_cron")
    schedule["weekly_rollup_cron"] = _validate_cron_expr(schedule.get("weekly_rollup_cron", ""), "schedule.weekly_rollup_cron")
    schedule["cluster_refresh_cron"] = _validate_cron_expr(schedule.get("cluster_refresh_cron", ""), "schedule.cluster_refresh_cron")
    schedule["ingest_cron"] = _validate_cron_expr(schedule.get("ingest_cron", ""), "schedule.ingest_cron", allow_empty=True)
    cfg["schedule"] = schedule

    server = dict(cfg["server"])
    if os.getenv("PODCAST_KB_HOST"):
        server["host"] = os.environ["PODCAST_KB_HOST"]
    if os.getenv("PODCAST_KB_PORT"):
        server["port"] = int(os.environ["PODCAST_KB_PORT"])
    server["port"] = int(server.get("port", 8086))
    if not (1 <= server["port"] <= 65535):
        raise ConfigError(f"Invalid server.port: {server['port']}. Must be 1..65535.")
    cfg["server"] = server

    fb = dict(cfg["feedback"])
    fb["base_weight"] = float(fb.get("base_weight", 1.0))
    fb["useful_step"] = float(fb.get("useful_step", 0.15))
    fb["not_useful_step"] = float(fb.get("not_useful_step", 0.20))
    fb["min_weight"] = float(fb.get("min_weight", 0.4))
    fb["max_weight"] = float(fb.get("max_weight", 2.0))
    if fb["min_weight"] <= 0 or fb["min_weight"] > fb["max_weight"]:
        raise ConfigError("feedback.min_weight must be > 0 and <= feedback.max_weight.")
    cfg["feedback"] = fb

    digest = dict(cfg["digest"])
    digest["target_words"] = int(digest.get("target_words", 300))
    digest["max_items"] = int(digest.get("max_items", 6))
    digest["min_relevance_score"] = float(digest.get("min_relevance_score", 0.12))
    digest["lookback_days"] = int(digest.get("lookback_days", 7))
    raw_in_ctx = digest.get("raw_in_context", False)
    if os.getenv("RAW_IN_CONTEXT") is not None:
        val = os.environ["RAW_IN_CONTEXT"].strip().lower()
        if val in ("1", "true", "yes", "on"):
            raw_in_ctx = True
        elif val in ("0", "false", "no", "off"):
            raw_in_ctx = False
        else:
            raise ConfigError(f"Invalid RAW_IN_CONTEXT value: {os.environ['RAW_IN_CONTEXT']!r}. Expected true or false.")
    digest["raw_in_context"] = bool(raw_in_ctx)
    cfg["digest"] = digest

    rollup = dict(cfg["rollup"])
    rollup["min_episodes_per_topic"] = int(rollup.get("min_episodes_per_topic", 2))
    rollup["lookback_days"] = int(rollup.get("lookback_days", 30))
    cfg["rollup"] = rollup

    clustering = dict(cfg["clustering"])
    clustering["umap_n_neighbors"] = int(clustering.get("umap_n_neighbors", 15))
    clustering["umap_min_dist"] = float(clustering.get("umap_min_dist", 0.1))
    clustering["hdbscan_min_cluster_size"] = int(clustering.get("hdbscan_min_cluster_size", 5))
    clustering["fallback_n_clusters"] = int(clustering.get("fallback_n_clusters", 8))
    clustering["random_state"] = int(clustering.get("random_state", 42))
    cfg["clustering"] = clustering

    cfg["_config_path"] = str(cfg_file)
    return cfg
