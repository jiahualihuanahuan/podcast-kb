# Podcast Knowledge Base & Daily Learning Pipeline

本地播客知识库与每日自动学习管道（面向 `/mnt/data/docker/jellyfin/videos` 媒体目录）。整个栈由 Docker Compose 定义，`docker compose up -d --build` 一键启动，无需手动起容器或脚本。

**核心流程（严禁 ffmpeg 转码，视频直传本地 Whisper ASR）：**
1. **Layer 1（原始字幕备份）**：`transcribe_missing.sh` 使用 `find | curl` 将缺失 `.srt` 的视频（`.mp4/.mkv/.webm/.mov`）直传本地 Whisper ASR，保留完整带时间戳的 `.srt`。
2. **Layer 2（去时间戳纯文本）**：剥离 SRT 序号与时间戳行，保存为 `<stem>.txt`（`kb_output/transcripts/`，可写时也保存在 `.srt` 同目录），并写入 SQLite `episodes.full_text`。
3. **Layer 3（结构化摘要）**：本地 Qwen（Ollama 或 OpenAI 兼容端点）生成结构化 Markdown 摘要，含核心观点、关键数据、产品与策略、嘉宾观点与身份、跟进问题，以及 `[KEY_DATA]` / `[STRATEGY]` / `[QUOTE]` 标签，并用 `## <主题名>` 标记主题边界。
4. **按主题边界切块（500–800 字符）**：按 `## ` 小节切块并嵌入，写入 SQLite `chunks`。
5. **每日中文简报 + 每周跨集汇总 + UMAP/HDBSCAN 聚类 + 反馈加权**：默认 `RAW_IN_CONTEXT=false`，只把结构化摘要与标签送入 Qwen。

---

## 1. 项目结构 (Project Structure)

```text
podcast-kb/
├── docker-compose.yml           # 四服务编排：transcriber / digest / cluster / ui
├── .env.example                 # 部署环境变量模板（端口、绑定 IP、端点、cron、目录）
├── config.yaml                  # 管道配置（路径、LLM、切块、聚类、反馈权重、cron）
├── digest_config.yaml           # 兴趣标签唯一来源（interest_tags）+ 每日简报参数与 cron
├── podcast_kb.py                # 转写/摘要/入库 CLI，及 transcriber 服务的 stack 角色
├── transcribe_missing.sh        # find | curl Whisper 转写脚本（无 ffmpeg）
├── digest.py                    # 每日中文学习简报（digest 服务）
├── umap_hdbscan.py              # 增量嵌入 + UMAP/HDBSCAN 聚类地图（cluster 服务）
├── weekly_rollup.py             # 每周跨集主题共识汇总（cluster 服务）
├── cluster_entrypoint.sh        # cluster 服务入口（schedule / cluster / rollup / run-once）
├── ui/                          # Northyard 风格 FastAPI UI 与反馈 API（ui 服务）
├── config_loader.py, db.py, llm_client.py, learning_pipeline.py
├── Dockerfile, Dockerfile.digest, Dockerfile.cluster, ui/Dockerfile
└── tests/                       # pytest 单元测试
```

遗留文件 `web.py`、`scheduler.py`、`static/`、`process_new_srts.sh` 仅供本地手动使用，compose 栈不再启动它们。

---

## 2. 一键启动 (Running with Docker Compose)

### 2.1 宿主机前置检查 (Homelab prerequisites)

```bash
ollama pull nomic-embed-text     # cluster 服务的嵌入模型（Ollama）
ollama pull qwen3.5:9b           # 摘要 / 简报 / 汇总使用的 Qwen 模型
ss -ltnp | grep :8086            # 部署前确认宿主机 8086 端口未被占用
```

宿主机还需运行 Whisper ASR（默认端口 9000）。

### 2.2 准备环境变量

```bash
cp .env.example .env
# 按需编辑 .env（媒体目录、端点、HOST_BIND_IP 等）
```

- 容器通过 `host.docker.internal` 访问宿主机服务：Ollama 默认 `http://host.docker.internal:11434`，Whisper 默认 `http://host.docker.internal:9000/asr`。
- 可用 `OLLAMA_BASE_URL` / `WHISPER_BASE_URL` 覆盖（也兼容 `LLM_BASE_URL` / `WHISPER_URL`）。
- 仓库不包含任何 LAN IP 或密钥；`.env` 已被 `.gitignore` 忽略。

### 2.3 启动

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f transcriber
```

| 服务 | 作用 | 镜像 | 调度（America/Toronto） | 宿主机端口 |
|---|---|---|---|---|
| `transcriber` | `transcribe_missing.sh` 转写 → 摘要（`.txt` + `.md`）→ 写入 SQLite | `Dockerfile` | 启动时运行一次，之后 `TRANSCRIBE_CRON`（默认每小时 :20） | 无 |
| `digest` | `digest.py --daemon` 每日中文学习简报 | `Dockerfile.digest` | `DAILY_DIGEST_CRON`（默认每天 08:00） | 无 |
| `cluster` | `umap_hdbscan.py` 聚类地图 + `weekly_rollup.py` 每周汇总 | `Dockerfile.cluster` | 启动时聚类一次；聚类周日 08:30，汇总周日 09:00 | 无 |
| `ui` | FastAPI UI：每日简报、聚类地图、有用/无用反馈写入 SQLite | `ui/Dockerfile` | 常驻 | `${HOST_BIND_IP:-127.0.0.1}:8086` |

**共享数据**：四个服务都挂载 `${PODCAST_OUTPUT_HOST_DIR:-./kb_output}` → `/data/kb_output`，共享 SQLite `/data/kb_output/podcast_kb.sqlite`（WAL 模式）。`transcriber` 另外以读写方式挂载媒体目录 `${PODCAST_MEDIA_HOST_DIR:-./media}` → `/media`（`.env.example` 中设为 `/mnt/data/docker/jellyfin/videos`），因为 `.srt` 写在视频旁边。

**聚类地图路径**：`cluster` 写出、`ui` 读取同一个文件 `CLUSTER_MAP_PATH=/data/kb_output/clusters/cluster_map.json`。

手动单次执行：

```bash
docker compose run --rm digest python3 digest.py --once
docker compose run --rm cluster cluster
docker compose run --rm cluster rollup --days 7
```

---

## 3. Cron 时间配置 (Cron Schedule Configuration)

默认时区 `America/Toronto`，均为标准 5 段 crontab（`分 时 日 月 周`）。在 `.env` 中覆盖：

| 变量 | 默认值 | 服务 |
|---|---|---|
| `TRANSCRIBE_CRON` | `20 * * * *` | `transcriber` |
| `DAILY_DIGEST_CRON` | `0 8 * * *` | `digest`（也可改 `digest_config.yaml` 的 `schedule.cron`，会自动重新调度） |
| `CLUSTER_REFRESH_CRON` | `30 8 * * 0` | `cluster` |
| `WEEKLY_ROLLUP_CRON` | `0 9 * * 0` | `cluster` |
| `TZ` | `America/Toronto` | 全部 |

---

## 4. 兴趣标签在哪改 (Where to Edit Interest Tags)

兴趣标签只有一个来源：**`digest_config.yaml`** 的 `interest_tags:`。`digest`、`cluster`、`transcriber` 与 `ui` 都从这里读取；`config.yaml` 不再包含 `interest_tags`，若在其中定义会直接报错。

```yaml
interest_tags:
  - id: "covered_calls"
    label: "covered calls"
    label_zh: "备兑看涨期权"
    description: "备兑看涨期权、期权收益型 ETF..."
    keywords: ["covered call", "备兑", "JEPI"]
```

默认 6 个标签：`covered_calls`、`reits`、`etfs`、`retirement_tax`、`china_a_shares`、`market_structure`。`digest_config.yaml` 以只读方式挂载进容器，修改后重启对应服务即可生效。

其他参数在 `config.yaml`：`digest.raw_in_context`、`embeddings.chunk_min_chars/chunk_max_chars`、`feedback.*`。

---

## 5. UI 地址 (Web UI Address)

- **默认地址**：`http://127.0.0.1:8086`（端口 `8086` 已登记为 `podcast-kb-ui`）。
- 端口可用 `.env` 的 `UI_PORT` 修改。
- **Cloudflare Tunnel**：cloudflared 以容器方式运行，需在 `.env` 中把 `HOST_BIND_IP` 设为宿主机局域网 IP，然后重新 `docker compose up -d`。

页面包含：今日学习简报、UMAP/HDBSCAN 主题聚类地图、兴趣标签与反馈权重，以及 👍有用 / 👎无用 按钮。

---

## 6. 反馈 API 用法 (Feedback API)

反馈写入共享 SQLite，用于加权后续主题选择。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | Northyard 风格页面 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/api/digest/today` | 今日（或 `?date=YYYY-MM-DD`）简报、投票与权重 |
| `GET` | `/api/clusters` | UMAP/HDBSCAN 聚类地图与簇摘要 |
| `POST` | `/api/feedback` | 写入 `useful` / `not_useful` 反馈 |
| `GET` | `/api/feedback` | 查询近期反馈 |
| `GET` | `/api/weights` | 当前主题权重 |

```bash
# 对今日简报条目提交「有用」反馈
curl -X POST http://127.0.0.1:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"target_type":"digest_item","target_id":"1","topic_ids":["reits","etfs"],"vote":"useful"}'

# 对主题聚类提交「无用」反馈
curl -X POST http://127.0.0.1:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"target_type":"cluster","target_id":"2","topic_ids":["cluster:2"],"vote":"not_useful"}'

curl http://127.0.0.1:8086/api/weights
```

权重：`raw = base_weight + useful_step * U - not_useful_step * N`（默认 `1.0 + 0.15 * U - 0.20 * N`），截断到 `[0.4, 2.0]`。

---

## 7. 数据库 Schema 与测试 (Database Schema & Tests)

数据库默认 `kb_output/podcast_kb.sqlite`（WAL）。主要表：

| 表名 | 说明 |
|---|---|
| `episodes` | 单期节目：结构化摘要、去时间戳纯文本、来源路径 |
| `chunks` | 按 `## ` 主题边界切分的 500–800 字符切片及嵌入 |
| `episode_tags` | 摘要中的 `[KEY_DATA]` / `[STRATEGY]` / `[QUOTE]` 标签 |
| `daily_digests`, `digest_items` | 每日简报及其条目 |
| `digest_processed_episodes`, `digest_processed_items` | 已评估节目，避免重复推送 |
| `topic_rollups` | 每周跨集主题汇总 |
| `chunk_clusters`, `cluster_runs` | 聚类地图与运行记录 |
| `feedback`, `ui_feedback`, `topic_weights` | 反馈记录与主题权重 |

```bash
pytest -v
docker compose config
```
