"""Tests for the Coder main line: transcribe_missing.sh, podcast_kb.py stack roles,
and docker-compose.yml orchestration."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "transcribe_missing.sh"

SRT_BODY = "1\\n00:00:00,000 --> 00:00:02,000\\nhello world from the fake whisper server\\n\\n"


def _fake_bin(tmp_path: Path, curl_exit: int = 0) -> Path:
    """Create a fake curl that records its args and writes an SRT to the -o target."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    curl = bindir / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" >> "$FAKE_CURL_LOG"\n'
        'out=""\n'
        'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then out="$2"; fi; shift; done\n'
        f"printf '%b' '{SRT_BODY}' > \"$out\"\n"
        f"exit {curl_exit}\n",
        encoding="utf-8",
    )
    curl.chmod(curl.stat().st_mode | stat.S_IEXEC)
    return bindir


def _run_script(media, bindir, log: Path, extra_env: dict | None = None):
    env = dict(os.environ)
    env["PODCAST_MEDIA_DIR"] = str(media)
    env["WHISPER_URL"] = "http://127.0.0.1:9/asr"
    env["FAKE_CURL_LOG"] = str(log)
    env.pop("WHISPER_BASE_URL", None)
    if bindir is not None:
        env["PATH"] = f"{bindir}:{env['PATH']}"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)


def test_transcribe_script_find_curl_and_skip_existing(tmp_path: Path):
    media = tmp_path / "media"
    (media / "sub").mkdir(parents=True)
    (media / "a.mp4").write_bytes(b"video")
    (media / "sub" / "b.MKV").write_bytes(b"video")
    (media / "c.webm").write_bytes(b"video")
    (media / "c.srt").write_text("existing", encoding="utf-8")
    (media / "d.mov").write_bytes(b"video")
    (media / "d.srt").write_text("", encoding="utf-8")  # empty srt -> re-transcribe
    (media / "notes.txt").write_text("not media", encoding="utf-8")
    log = tmp_path / "curl.log"
    res = _run_script(media, _fake_bin(tmp_path), log)
    assert res.returncode == 0, res.stderr
    assert (media / "a.srt").read_text().startswith("1\n")
    assert (media / "sub" / "b.srt").exists()
    assert (media / "c.srt").read_text() == "existing"
    assert (media / "d.srt").stat().st_size > 0
    calls = log.read_text()
    assert "encode=true&task=transcribe&vad_filter=true&output=srt" in calls
    assert calls.count("-X") == 3  # a, b, d only
    assert not list(media.rglob("*.tmp"))


def test_transcribe_script_missing_media_dir_fails_clearly(tmp_path: Path):
    res = _run_script(tmp_path / "does-not-exist", None, tmp_path / "curl.log")
    assert res.returncode == 1
    assert "media directory not found" in res.stderr


def test_transcribe_script_curl_failure_is_reported(tmp_path: Path):
    media = tmp_path / "media"
    media.mkdir()
    (media / "a.mp4").write_bytes(b"video")
    res = _run_script(media, _fake_bin(tmp_path, curl_exit=22), tmp_path / "curl.log")
    assert res.returncode == 2
    assert "transcription failed" in res.stderr
    assert not (media / "a.srt").exists()
    assert not (media / "a.srt.tmp").exists()


def test_transcribe_script_accepts_whisper_base_url_alias(tmp_path: Path):
    media = tmp_path / "media"
    media.mkdir()
    (media / "a.mp4").write_bytes(b"video")
    log = tmp_path / "curl.log"
    res = _run_script(media, _fake_bin(tmp_path), log, {"WHISPER_URL": "", "WHISPER_BASE_URL": "http://127.0.0.1:9/asr?output=srt"})
    assert res.returncode == 0, res.stderr
    calls = log.read_text()
    assert "http://127.0.0.1:9/asr?output=srt" in calls
    assert "output=srt?encode" not in calls


def test_transcribe_script_has_no_transcoding():
    text = SCRIPT.read_text(encoding="utf-8").lower()
    code = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    assert not any("ffmpeg" in ln for ln in code)
    assert any(ln.startswith("find ") for ln in code)
    assert "|" in text
    assert "curl -fss -x post" in text


def _kb(args, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    return subprocess.run([sys.executable, str(REPO / "podcast_kb.py"), *args], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


def test_stack_dry_run_roles(tmp_path: Path):
    env = {"PODCAST_OUTPUT_DIR": str(tmp_path), "PODCAST_DB": str(tmp_path / "kb.sqlite")}
    out = _kb(["stack", "--role", "transcriber", "--dry-run"], env)
    assert out.returncode == 0, out.stderr
    assert "cron='20 * * * *'" in out.stdout
    out = _kb(["stack", "--role", "digest", "--dry-run"], env)
    assert out.returncode == 0, out.stderr
    assert "daily_digest" in out.stdout
    out = _kb(["stack", "--role", "cluster", "--dry-run"], env)
    assert out.returncode == 0, out.stderr
    assert "cluster_refresh" in out.stdout and "weekly_rollup" in out.stdout


def test_stack_invalid_cron_and_bool_fail_clearly(tmp_path: Path):
    env = {"PODCAST_OUTPUT_DIR": str(tmp_path), "PODCAST_DB": str(tmp_path / "kb.sqlite")}
    out = _kb(["stack", "--role", "transcriber", "--dry-run"], {**env, "TRANSCRIBE_CRON": "not a cron"})
    assert out.returncode == 1
    assert "Invalid cron" in out.stderr
    out = _kb(["stack", "--role", "transcriber", "--dry-run"], {**env, "TRANSCRIBE_RUN_ON_START": "maybe"})
    assert out.returncode == 1
    assert "Invalid TRANSCRIBE_RUN_ON_START" in out.stderr


def test_transcribe_missing_media_dir_exits_nonzero(tmp_path: Path):
    out = _kb(["transcribe"], {"PODCAST_MEDIA_DIR": str(tmp_path / "nope"),
                               "PODCAST_OUTPUT_DIR": str(tmp_path), "PODCAST_DB": str(tmp_path / "kb.sqlite")})
    assert out.returncode == 1
    assert "Media directory not found" in out.stderr


def test_failed_summary_is_not_written_and_is_retried(tmp_path: Path, monkeypatch):
    import podcast_kb

    media = tmp_path / "media"
    media.mkdir()
    (media / "ep1.srt").write_text(
        "1\n00:00:00,000 --> 00:00:05,000\n" + ("covered call ETF income discussion " * 20) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    monkeypatch.setitem(podcast_kb.APP_CONFIG["paths"], "media_dir", str(media))
    monkeypatch.setitem(podcast_kb.APP_CONFIG["paths"], "output_dir", str(out_dir))

    monkeypatch.setattr(podcast_kb, "llm_generate", lambda *a, **k: "")
    with pytest.raises(podcast_kb.StageError):
        podcast_kb.summarize_only()
    assert not (out_dir / "ep1.md").exists()
    assert (out_dir / "transcripts" / "ep1.txt").exists()  # Layer 2 kept

    monkeypatch.setattr(podcast_kb, "llm_generate", lambda *a, **k: "# Title\n\n## 核心观点\nok\n")
    podcast_kb.summarize_only()
    assert (out_dir / "ep1.md").exists()


def _compose() -> dict:
    return yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))


def test_compose_defines_all_services_with_shared_sqlite_volume():
    services = _compose()["services"]
    assert {"transcriber", "digest", "cluster", "ui"} <= set(services)
    assert "podcast-kb-scheduler" not in services  # would duplicate digest/cluster cron jobs
    for name in ("transcriber", "digest", "cluster", "ui"):
        vols = services[name]["volumes"]
        assert any("/data/kb_output" in v for v in vols), name
        env = services[name]["environment"]
        # Coder-Digest's block names the shared DB via PODCAST_KB_DB
        db = env.get("PODCAST_DB") or env.get("PODCAST_KB_DB")
        assert db == "/data/kb_output/podcast_kb.sqlite", name
    assert services["transcriber"]["command"][-1] == "transcriber"
    media = [v for v in services["transcriber"]["volumes"] if v.endswith(":/media")]
    assert media and not media[0].endswith(":ro")
    assert services["ui"]["ports"]


def test_compose_blocks_are_marked_and_config_validates():
    text = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
    for tag in ("CODER-DIGEST", "CODER-CLUSTER", "CODER-UI"):
        assert f"BEGIN {tag}" in text and f"END {tag}" in text
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker CLI not installed")
    res = subprocess.run([docker, "compose", "-f", str(REPO / "docker-compose.yml"), "config", "-q"],
                         cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_no_lan_ip_or_secrets_in_owned_files():
    for rel in ("docker-compose.yml", ".env.example", "Dockerfile", "transcribe_missing.sh", "podcast_kb.py"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "192.168." not in text, rel


def test_cluster_map_path_aligned_between_cluster_and_ui():
    services = _compose()["services"]
    expected = "${CLUSTER_MAP_PATH:-/data/kb_output/clusters/cluster_map.json}"
    cluster_path = services["cluster"]["environment"]["CLUSTER_MAP_PATH"]
    ui_path = services["ui"]["environment"]["CLUSTER_MAP_PATH"]
    assert cluster_path == ui_path == expected
    # cluster code default (when CLUSTER_MAP_PATH unset) is <output_dir>/clusters/cluster_map.json
    src = (REPO / "umap_hdbscan.py").read_text(encoding="utf-8")
    assert '"clusters" / "cluster_map.json"' in src


def test_interest_tags_single_source_is_digest_config():
    cfg_yaml = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    assert "interest_tags" not in cfg_yaml
    digest_yaml = yaml.safe_load((REPO / "digest_config.yaml").read_text(encoding="utf-8"))
    assert digest_yaml["interest_tags"]
    from config_loader import load_config

    cfg = load_config()
    assert [t["id"] for t in cfg["interest_tags"]] == [t["id"] for t in digest_yaml["interest_tags"]]
    assert Path(cfg["_interest_tags_path"]).name == "digest_config.yaml"
    from ui.data_loaders import load_interest_tags

    assert set(load_interest_tags()) == {t["id"] for t in digest_yaml["interest_tags"]}


def test_interest_tags_in_config_yaml_is_rejected(tmp_path: Path):
    from config_loader import ConfigError, load_config

    bad = tmp_path / "config.yaml"
    bad.write_text(
        (REPO / "config.yaml").read_text(encoding="utf-8") + '\ninterest_tags:\n  - id: x\n    label: X\n',
        encoding="utf-8",
    )
    (tmp_path / "digest_config.yaml").write_text((REPO / "digest_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ConfigError, match="digest_config.yaml"):
        load_config(bad)


def test_services_reading_tags_have_digest_config():
    services = _compose()["services"]
    for name in ("transcriber", "digest", "cluster", "ui"):
        vols = services[name]["volumes"]
        assert any("digest_config.yaml" in v for v in vols), name
    for dockerfile in ("Dockerfile", "Dockerfile.cluster", "Dockerfile.digest"):
        assert "digest_config.yaml" in (REPO / dockerfile).read_text(encoding="utf-8"), dockerfile
