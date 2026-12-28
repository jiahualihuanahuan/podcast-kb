# Podcast Knowledge Base & Daily Learning Pipeline

本地播客知识库与每日自动学习管道（面向 `/mnt/data/docker/jellyfin/videos` 媒体目录）。

**核心流程（严禁 ffmpeg 转码，视频直传本地 Whisper ASR）：**
1. **Layer 1（原始字幕备份）**：`transcribe_missing.sh` 使用 `find | curl` 将缺失 `.srt` 的视频（`.mp4/.mkv/.webm/.mov`）直传本地 Whisper ASR，保留完整带时间戳的 `.srt`。
2. **Layer 2（去时间戳纯文本）**：自动剥离 SRT 序号与时间戳行，保存为 `<stem>.txt`（`kb_output/transcripts/` 以及可写时与 `.srt` 同目录），并写入 SQLite `episodes.full_text` 供按需检索。
3. **Layer 3（结构化摘要 + 同步主题切块）**：调用本地 Qwen（支持 Ollama 与 vLLM OpenAI 兼容端点）生成结构化 Markdown 摘要，包含五大核心部分（核心观点、关键数据、提到的具体产品与策略、嘉宾观点与身份标记、值得跟进的问题）、内联标签 `[KEY_DATA]` / `[STRATEGY]` / `[QUOTE]`，并用二级标题 `## <主题名>` 标记主题边界。
4. **按主题边界切块嵌入（500–800 字符）**：已彻底移除旧的固定大小（12K / 词窗口）切块逻辑；改为按 `## ` 主题小节切块，超出 800 字符时在段落/句末边界平滑拆分并保留小节标题前缀；将 **小节标题 + 正文** 一并送入 Embedding 模型，同时在 SQLite `chunks.section_title` 中保存标题。
5. **每日中文学习简报 + 每周跨期主题汇总 + UMAP/HDBSCAN 聚类 + 反馈加权闭环**：默认 `RAW_IN_CONTEXT=false`，每日简报与跨期汇总只把结构化摘要和提取的 `[KEY_DATA]` / `[STRATEGY]` / `[QUOTE]` 标签送入 Qwen，不塞入冗长原始转写。

---

## 1. 项目结构 (Project Structure)

```text
podcast-kb/
├── config.yaml                  # 单一可编辑配置文件（兴趣标签、cron、LLM、切块与权重参数）
├── .env.example                 # 环境变量模板（端口、绑定 IP、LLM/Whisper 地址、RAW_IN_CONTEXT）
├── config_loader.py             # 配置加载与严格校验（缺失/非法配置直接报错）
├── db.py                        # SQLite 连接管理与增量表结构迁移
├── llm_client.py                # 统一本地 Qwen 客户端（支持 Ollama 与 OpenAI/vLLM）
├── learning_pipeline.py         # 核心管道：标签提取、主题切块、语义过滤、每日简报、跨期汇总、UMAP/HDBSCAN 聚类、反馈权重
├── podcast_kb.py                # CLI 主入口与转写/摘要/入库/检索逻辑
├── web.py                       # FastAPI Web UI 与 JSON API 服务
├── scheduler.py                 # APScheduler 定时任务服务（每日简报、每周聚类与跨期汇总）
├── static/
│   └── index.html               # Northyard 风格学习看板（简报、交互式聚类地图、跨期汇总、反馈按钮）
├── transcribe_missing.sh        # 原始 find | curl Whisper 转写脚本（无 ffmpeg）
├── process_new_srts.sh          # Cron 辅助脚本
├── Dockerfile                   # 容器镜像（不含 ffmpeg）
├── docker-compose.yml           # Web UI + Scheduler 双服务编排
├── requirements.txt             # Python 依赖
└── tests/
    └── test_learning_pipeline.py # pytest 单元测试套件
```

---

## 2. 如何 `docker compose up` (Running with Docker Compose)

### 2.1 准备环境变量

```bash
cp .env.example .env
# 按需编辑 .env（例如配置宿主机媒体目录、LLM 端点、或对外暴露时的 HOST_BIND_IP）
```

> **安全说明**：仓库中不包含任何硬编码 LAN IP 或密钥。`.env` 已在 `.gitignore` 中忽略。容器内默认通过 `http://host.docker.internal:11434` 访问宿主机 Ollama/Qwen，通过 `http://host.docker.internal:9000/asr` 访问 Whisper ASR。若使用 vLLM（OpenAI 兼容接口），只需在 `.env` 中设置：
>
> ```env
> LLM_API_TYPE=openai
> LLM_BASE_URL=http://host.docker.internal:8001
> LLM_MODEL=qwen3.5-9b
> ```

### 2.2 启动服务（Web UI + 定时调度器）

```bash
docker compose up -d --build
```

查看运行状态与日志：

```bash
docker compose ps
docker compose logs -f podcast-kb-scheduler
docker compose logs -f podcast-kb-web
```

### 2.3 手动运行 CLI 命令（本地或容器内）

```bash
# 1) 仅转写缺失 .srt 的视频（严格使用 find | curl，无 ffmpeg）
python3 podcast_kb.py transcribe

# 2) 去时间戳保存 .txt + 生成结构化 Markdown 摘要
python3 podcast_kb.py summarize

# 3) 按 ## 主题边界切块（500-800 字符）+ 嵌入并写入 SQLite
python3 podcast_kb.py digest

# 4) 立即生成今日 ~300 字中文学习简报
python3 podcast_kb.py daily-digest

# 5) 立即生成本周跨期主题汇总
python3 podcast_kb.py rollup

# 6) 立即刷新 UMAP + HDBSCAN 2D 主题聚类地图
python3 podcast_kb.py cluster

# 7) 本地直接启动 FastAPI UI
python3 podcast_kb.py serve
```

---

## 3. Cron 时间配置 (Cron Schedule Configuration)

所有定时任务均由 `podcast-kb-scheduler`（`scheduler.py`）按配置的时区执行，默认时区为 `America/Toronto`。

在 **`config.yaml`** 的 `schedule:` 段落中修改（标准 5 段 crontab 格式：`分 时 日 月 周`）：

```yaml
schedule:
  timezone: "America/Toronto"
  daily_digest_cron: "0 8 * * *"      # 每天 08:00 America/Toronto 运行每日学习简报
  cluster_refresh_cron: "30 8 * * 0"  # 每周日 08:30 刷新 UMAP + HDBSCAN 聚类
  weekly_rollup_cron: "0 9 * * 0"     # 每周日 09:00 运行跨期主题共识汇总
  ingest_cron: ""                     # 可选：如设为 "20 * * * *" 则自动执行 process
```

也可以在 `.env` 中覆盖，无需改动 `config.yaml`：
- `TZ=America/Toronto`
- `DAILY_DIGEST_CRON="0 8 * * *"`
- `CLUSTER_REFRESH_CRON="30 8 * * 0"`
- `WEEKLY_ROLLUP_CRON="0 9 * * 0"`
- `INGEST_CRON=""`

验证 cron 配置是否合法（不阻塞）：

```bash
python3 scheduler.py --dry-run
```

---

## 4. 兴趣标签在哪改 (Where to Edit Interest Tags)

所有兴趣标签集中在 **`config.yaml`** 的 `interest_tags:` 列表里，无需修改任何 Python 代码：

```yaml
interest_tags:
  - id: "covered_calls"
    label: "Covered Calls"
    label_zh: "备兑看涨期权"
    description: "Covered call options, option income ETFs, yield enhancement..."
    keywords:
      - "covered call"
      - "备兑"
      - "JEPI"
```

默认已内置 6 个核心标签：
1. `covered_calls`（备兑看涨期权）
2. `reits`（房地产信托）
3. `etfs`（指数与收益型 ETF）
4. `retirement_tax`（退休规划与税务）
5. `china_a_shares`（中国 A 股）
6. `market_structure`（市场结构与流动性）

其他关键参数也在同一个 `config.yaml` 中维护：
- `digest.raw_in_context: false`（环境变量 `RAW_IN_CONTEXT=false`）：默认关闭，不将原始转写塞入简报/汇总上下文。
- `embeddings.chunk_min_chars: 500` / `chunk_max_chars: 800`：主题小节切块目标长度区间。
- `feedback.*`：有用/无用投票对应的权重步长与上下限（默认 `[0.4, 2.0]`）。

---

## 5. UI 地址 (Web UI Address)

- **默认地址**：`http://127.0.0.1:8086`
- **端口说明**：默认选用 **`8086`**（已避开 homelab 常用端口 8080/8081/8085/8088/8089/8090/8096/8098/8099/9000/11434；可在 `config.yaml` 的 `server.port` 或 `.env` 的 `PODCAST_KB_PORT` 修改）。
- 若需通过宿主机 Cloudflare Tunnel 暴露，请在 `.env` 中将 `HOST_BIND_IP` 设为宿主机局域网 IP 后重启 `docker compose up -d`。

UI 页面包含四个核心模块：
1. **今日学习简报 (Daily Digest)**：~300 字中文简报、来源文件名、匹配标签、一句话「为什么重要」、历史日期切换，以及每条的 👍有用 / 👎无用 反馈按钮。
2. **主题聚类地图 (Topic Cluster Map)**：基于 `GET /api/clusters` 渲染的纯 SVG 交互式 2D 散点图（零外网 CDN 依赖，内网离线可用），悬停查看节目标题、主题小节标题 (`## ...`)、文件名与正文片段，点击图例筛选聚类。
3. **每周跨期主题汇总 (Weekly Topic Rollups)**：展示跨期共识、分歧/前提与来源文件名。
4. **兴趣标签与反馈权重 (Tag Weights)**：实时显示各标签的有用/无用票数与当前加权倍数。

---

## 6. 反馈 API 用法 (Feedback API & CLI Usage)

每次提交反馈都会写入 SQLite `feedback` 表，并立即重算 `topic_weights`，直接影响后续每日简报的语义排序权重。

### 6.1 提交反馈：`POST /api/feedback`

```bash
# 标记简报条目 #1 为“有用”（提升其匹配标签权重）
curl -X POST http://127.0.0.1:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"digest_item_id": 1, "vote": "useful", "note": "REITs FFO 分析很扎实"}'

# 标记简报条目 #2 为“无用”（下调其匹配标签权重）
curl -X POST http://127.0.0.1:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"digest_item_id": 2, "vote": "not_useful"}'
```

### 6.2 查询当前标签权重：`GET /api/feedback/weights`

```bash
curl http://127.0.0.1:8086/api/feedback/weights
```

### 6.3 CLI 提交与查看反馈

```bash
python3 podcast_kb.py feedback --item-id 1 --vote useful --note "高信息密度"
python3 podcast_kb.py weights
```

### 6.4 全部 API 端点一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | Northyard 风格学习看板 HTML |
| `GET` | `/api/health` | 健康检查、数据库统计与当前 cron/LLM 配置 |
| `GET` | `/api/digest/latest` | 最新一期每日简报与条目列表 |
| `GET` | `/api/digests?limit=14` | 历史简报列表 |
| `GET` | `/api/digests/{digest_id}` | 指定 ID 简报详情 |
| `GET` | `/api/clusters` | UMAP + HDBSCAN 主题聚类 2D JSON 地图 |
| `GET` | `/api/rollups?limit=20` | 每周跨期主题汇总 |
| `POST` | `/api/feedback` | 提交 `useful` / `not_useful` 反馈并更新权重 |
| `GET` | `/api/feedback/weights` | 获取所有兴趣标签当前反馈权重 |
| `GET` | `/api/config/tags` | 获取已配置的兴趣标签 |
| `POST` | `/api/jobs/daily-digest` | 手动触发一次每日简报 |
| `POST` | `/api/jobs/rollup` | 手动触发一次跨期汇总 |
| `POST` | `/api/jobs/cluster` | 手动触发一次聚类刷新 |

---

## 7. 数据库 Schema 说明 (Database Schema)

数据库文件默认位于 `kb_output/podcast_kb.sqlite`（SQLite WAL 模式），`db.py` 启动时自动执行幂等建表与增量列迁移，完全兼容旧库：

| 表名 | 主要字段 | 说明 |
|---|---|---|
| `episodes` | `id`, `filename` (UNIQUE), `title`, `summary`, `full_text`, `processed_at`, `source_path`, `plain_text_path`, `summary_tags_json` | 单期节目记录：同时保存结构化摘要、去时间戳纯文本（Layer 2）、纯文本文件路径及提取的标签 JSON |
| `chunks` | `id`, `episode_id`, `chunk_index`, `section_title`, `text`, `embedding` (BLOB) | 按 `## ` 主题边界切分的 500–800 字符知识块；`text` 与 `embedding` 均包含小节标题 + 正文 |
| `episode_tags` | `id`, `episode_id`, `tag_type` (`KEY_DATA`/`STRATEGY`/`QUOTE`), `content`, `created_at` | 从结构化摘要中提取的内联标签明细，便于按类型检索与喂入每日简报 |
| `daily_digests` | `id`, `digest_date`, `created_at`, `brief_zh`, `item_count`, `episode_ids_json`, `model_used` | 每日 ~300 字中文学习简报主表 |
| `digest_items` | `id`, `digest_id`, `episode_id`, `filename`, `title`, `matched_tags_json`, `relevance_score`, `why_it_matters`, `snippet`, `created_at` | 每日简报中的单条入选节目（含来源文件名、匹配标签、相关度与一句话「为什么重要」） |
| `digest_processed_episodes` | `episode_id` (PK), `first_digest_id`, `included`, `processed_at` | 记录已被每日简报评估/处理过的节目，避免次日重复推送 |
| `topic_rollups` | `id`, `week_label`, `topic_id`, `topic_label`, `episode_count`, `source_filenames_json`, `consensus_summary`, `disagreements`, `created_at`, `model_used` | 每周跨期主题汇总（多期共识、分歧/前提与来源文件名） |
| `chunk_clusters` | `chunk_id` (PK), `episode_id`, `filename`, `title`, `section_title`, `x`, `y`, `cluster_id`, `cluster_label`, `snippet`, `method`, `updated_at` | UMAP + HDBSCAN（或确定性 SVD + K-Means 回退）生成的 2D 主题聚类地图 |
| `feedback` | `id`, `digest_item_id`, `topic_id`, `vote` (`useful`/`not_useful`), `note`, `created_at` | 用户对简报条目的有用/无用反馈记录 |
| `topic_weights` | `topic_id` (PK), `useful_count`, `not_useful_count`, `weight`, `updated_at` | 按标签汇总的反馈权重缓存，直接用于后续每日简报的语义加权排序 |

---

## 运行单元测试

```bash
pytest -v
```

---

## 每日学习简报服务 (Coder-Digest: Daily Digest Scheduler)

每日学习简报由独立脚本 `digest.py` 生成，所有可调参数集中在单一可编辑配置文件 **`digest_config.yaml`**：

- `interest_tags`：兴趣标签（默认 covered calls、REITs、ETFs、retirement/tax、China A-shares、market structure），用于 Qwen 语义过滤。
- `schedule.cron` / `schedule.timezone`：默认 `"0 8 * * *"` 与 `America/Toronto`。scheduler 会监听配置文件改动并自动重新调度。
- `qwen`：本地 Qwen 端点（`api_type: ollama` 或 `openai` 即 OpenAI 兼容 `/v1/chat/completions`）、模型与超时。
- `paths` / `digest`：数据库路径、Markdown 输出目录、约 300 字目标长度、回看天数、最多条目数等。

环境变量可覆盖配置：`DIGEST_CONFIG_PATH`、`PODCAST_KB_DB`（或 `PODCAST_DB`）、`DIGEST_OUTPUT_DIR`（或 `PODCAST_OUTPUT_DIR`）、`QWEN_API_BASE`（或 `LLM_BASE_URL`）、`QWEN_API_TYPE`（或 `LLM_API_TYPE`）、`QWEN_MODEL`（或 `LLM_MODEL`）、`DAILY_DIGEST_CRON`、`TZ`。请勿把密钥或局域网 IP 写进仓库文件，放在 `.env` 中。

### 运行方式

`docker compose up -d --build` 会启动 compose 中的 `digest` 服务（镜像 `Dockerfile.digest`），容器内执行 `python3 digest.py --daemon`，按 `digest_config.yaml` 的 cron 每天定时生成简报。该服务不暴露宿主机端口。

手动运行（本地或容器内）：

```bash
python3 digest.py --once          # 立即执行一次简报
python3 digest.py --dry-run       # 只做语义过滤并打印结果，不写库、不标记已处理
python3 digest.py --daemon       # 按配置文件中的 cron 常驻运行
python3 digest.py --check-config # 校验配置并打印 cron、时区与标签
pytest -v tests/test_digest.py   # 简报单元测试
```

### 处理流程与存储

1. 从 SQLite `episodes` 读取最近 `lookback_days` 天内、尚未被简报评估过的节目（结构化摘要）。
2. 调用本地 Qwen 做语义分类，返回 JSON；若 Qwen 不可用或返回无法解析，则回退到关键词匹配。
3. 对匹配的节目调用 Qwen 生成约 300 字中文简报，正文包含来源文件名，末尾附一行 `为什么重要：...`。
4. 结果写入 `daily_digests`（兼容原有 `brief_zh` 字段，并补充 `content_zh`、`matched_tags`、`source_files`、`why_it_matters`、`status`），条目写入 `digest_items`，已评估节目记录在 `digest_processed_items` 与 `digest_processed_episodes`，保证不重复处理。可选输出 Markdown 到 `kb_output/digests/`。
5. 没有新节目或没有匹配节目时正常结束，不写入空简报。

---

## 8. 独立 FastAPI UI 与 SQLite 反馈加权服务 (`podcast-kb-ui`)

`podcast-kb-ui` 是面向日常阅读与主题反馈的独立 FastAPI 服务（Northyard 编辑风格，支持亮/暗色切换、零外网 CDN 依赖），可直接读取每日简报（SQLite / JSON / Markdown）与 UMAP+HDBSCAN 主题聚类图（JSON / SQLite），并通过反馈 API 将「有用 / 无用」信号写入共享 SQLite 以加权未来主题选择。

### 8.1 访问地址与端口

- **默认地址**：`http://localhost:8086`（端口 `8086` 已登记于 `/workspace/homelab-research/ports.md`）
- **Docker Compose 一键启动**：
  ```bash
  docker compose up -d
  ```
- **本地开发启动**：
  ```bash
  uvicorn ui.app:app --host 0.0.0.0 --port 8086
  ```

### 8.2 关键环境变量

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `HOST_BIND_IP` | `127.0.0.1` | 宿主机监听地址（默认仅本机；经 Cloudflare Tunnel 暴露时在 `.env` 中设为宿主机局域网 IP） |
| `UI_PORT` | `8086` | UI 服务端口 |
| `DATA_DIR` / `PODCAST_OUTPUT_DIR` | `./kb_output` | 共享数据目录 |
| `FEEDBACK_DB_PATH` / `PODCAST_DB` | `<DATA_DIR>/podcast_kb.sqlite` | 共享 SQLite 数据库路径（WAL 模式） |
| `DIGEST_DIR` / `DIGEST_PATH` | `<DATA_DIR>/digests` | 每日简报目录或单个简报文件（支持 JSON 与 Markdown） |
| `CLUSTERS_DIR` / `CLUSTERS_JSON_PATH` | `<DATA_DIR>/clusters` | UMAP/HDBSCAN 主题聚类 JSON 目录或文件路径 |
| `FEEDBACK_HALF_LIFE_DAYS` | `0` | 可选时间衰减半衰期（天，`0` 表示不衰减） |
| `FEEDBACK_PRIOR_STRENGTH` | `0` | 可选贝叶斯平滑先验强度（`0` 表示使用基础线性步长） |

### 8.3 反馈 API 用法

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | Northyard 风格前端页面（今日简报 + 交互式主题聚类图 + 权重面板） |
| `GET` | `/health` | 服务与数据库健康检查 |
| `GET` | `/api/digest/today` | 获取今日（或 `?date=YYYY-MM-DD` / 最近一期）简报、投票计数与主题权重 |
| `GET` | `/api/clusters` | 获取 UMAP/HDBSCAN 2D 主题聚类图、簇摘要与聚类权重 |
| `POST` | `/api/feedback` | 写入 `useful` / `not_useful` 反馈信号并返回更新后的计数与权重 |
| `GET` | `/api/feedback` | 查询近期反馈记录（支持 `target_type`、`topic_id`、`vote`、`limit` 过滤） |
| `GET` | `/api/weights` | 获取基于 SQLite 反馈信号计算的未来主题选择权重 |

```bash
# 1) 对今日简报条目提交「有用」反馈
curl -X POST http://localhost:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"target_type":"digest_item","target_id":"1","topic_ids":["reits","etfs"],"vote":"useful","title":"REITs 现金流拆解"}'

# 2) 对主题聚类提交「无用」反馈
curl -X POST http://localhost:8086/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"target_type":"cluster","target_id":"2","topic_ids":["cluster:2"],"vote":"not_useful","title":"短线噪音"}'

# 3) 查询当前主题选择权重
curl http://localhost:8086/api/weights

# 4) 查询近期反馈记录
curl "http://localhost:8086/api/feedback?vote=useful&limit=20"
```

### 8.4 反馈信号如何加权未来主题选择

- 对已存在于主管道 `digest_items` 表的条目投票会直接写入 `feedback` 表；对文件简报条目、聚类或主题的投票写入增量表 `ui_feedback`，并同步刷新 `topic_weights` 缓存表。
- 权重计算公式（可在 `config.yaml` 或环境变量中调整）：
  - `raw = base_weight + useful_step * U - not_useful_step * N`（默认 `1.0 + 0.15 * U - 0.20 * N`）
  - 开启 `FEEDBACK_HALF_LIFE_DAYS > 0` 时按指数半衰期衰减旧信号；开启 `FEEDBACK_PRIOR_STRENGTH > 0` 时按贝叶斯先验收缩向基准 `1.0`。
  - 最终结果截断到 `[min_weight, max_weight]`（默认 `[0.4, 2.0]`）。
- 简报或聚类管道可直接导入 Python 辅助函数读取实时权重：
  ```python
  from ui.feedback_store import topic_weight_map

  weights = topic_weight_map("./kb_output/podcast_kb.sqlite")
  ```

---

## 主题聚类与每周跨集汇总（Cluster & Weekly Rollup）

本模块由 `umap_hdbscan.py`、`weekly_rollup.py` 与独立容器 `podcast-kb-cluster`（`Dockerfile.cluster`）组成，与现有 SQLite 数据库及 FastAPI UI（`/api/clusters`、`/api/rollups`）完全对齐，无需暴露额外 HTTP 端口。

### 1. 增量切片向量化与 UMAP + HDBSCAN 聚类（`umap_hdbscan.py`）

- **输入**：读取 `chunks` 表中按小节标题切分的 500–800 字主题切片（`section_title` + `text`）。
- **增量 Embedding**：通过附加表 `chunk_embedding_meta` 记录每个切片的 SHA-256 `content_hash`，仅对缺失或内容变更的切片调用向量模型，结果以 `float32` BLOB 写入 `chunks.embedding`（保留已有预计算向量，不重复计算）。
- **可配置向量后端（环境变量）**：
  - `EMBEDDING_BACKEND`：`ollama`（默认，优先 `/api/embed` 并兼容 `/api/embeddings`）、`openai`（`/v1/embeddings`）或 `sentence_transformers`
  - `EMBEDDING_MODEL`：向量模型名（Ollama 默认 `nomic-embed-text`）
  - `OLLAMA_BASE_URL` / `EMBEDDING_BASE_URL`：服务地址（默认 `http://host.docker.internal:11434`）
- **聚类与小样本保护**：样本数 `>= 6` 时运行 `UMAP(2D) + HDBSCAN`（自动裁剪 `n_neighbors` / `min_cluster_size`）；`0 / 1 / 2..5` 切片时安全降级（`none` / `single_point` / `svd_kmeans_fallback`），绝不崩溃。
- **输出**：
  - SQLite 表 `chunk_clusters`（直接供 `GET /api/clusters` 渲染）及审计表 `cluster_runs`
  - JSON 地图文件 `${CLUSTER_MAP_PATH:-./kb_output/clusters/cluster_map.json}`（含 `clusters` 摘要、关键词、质心坐标与全部 2D `points`）

### 2. 每周跨集主题共识汇总（`weekly_rollup.py`）

- **聚合逻辑**：按 `chunk_clusters` 发现的主题聚类分组，统计最近 N 天（默认 `--days 7`）跨多期节目（默认 `--min-episodes 2`）的切片，调用可配置 LLM 输出简体中文多集共识、关键要点与分歧/前提。
- **离线回退**：LLM 不可达或指定 `--offline-fallback` 时自动启用中文抽取式汇总，保证任务不中断。
- **输出**：
  - SQLite 表 `topic_rollups`（`topic_id` 为 `cluster_<id>`，直接供 `GET /api/rollups` 展示）
  - Markdown 与 JSON 报告：`kb_output/rollups/weekly_cluster_rollup_<YYYY-Www>.md` 与 `.json`

### 3. Docker Compose 与命令行用法

```bash
# 随整个栈一键启动（自动按 cron 刷新聚类并每周生成跨集汇总）
docker compose up -d

# 手动单次执行增量向量化 + 聚类
docker compose run --rm cluster cluster

# 手动单次执行近 7 天跨集主题汇总
docker compose run --rm cluster rollup --days 7

# 本地单测
.venv/bin/pytest -v tests/test_clustering.py tests/test_weekly_rollup.py
```
