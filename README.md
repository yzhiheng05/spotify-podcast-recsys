# 基于数据挖掘的 Spotify 播客分析与内容推荐系统

本科毕业设计项目。数据源为 Kaggle *Top Spotify Podcast Episodes (Daily Updated)*，
研究窗口 2025-10-11 至 2026-07-27，六个英语市场：us / gb / ca / au / nz / ie。

## 项目状态

当前进度、已冻结数字、下一步任务与不能动的东西，见 **[PROGRESS.md](PROGRESS.md)**。
新开对话请先读 `PROGRESS.md` 与 `docs/实验协议.md`。

## 环境

- Python 3.12（`/opt/homebrew/bin/python3.12`）
- MySQL 26.x（Homebrew）
- Node 26.x（前端）

## 快速开始

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 数据事实核对（只读，不写数据库）
python -m src.podcast.facts --csv data/raw/top_podcasts.csv

# MySQL 建库建表
brew services start mysql
cp .env.example .env   # 填写数据库密码与 root 密码
python scripts/init_db.py

# 全量入库（约 1 分钟）
python -m src.podcast.ingest --csv data/raw/top_podcasts.csv

# 最小竖切：TF-IDF → Top10
python scripts/smoke_tfidf.py

# 阶段 3 需要的一次性 NLTK 数据（stopwords / wordnet / omw-1.4 / POS tagger）
python scripts/setup_nltk.py

# 阶段 3：构建并冻结语料（全量，不扫描）
python scripts/build_corpus.py --run-id 20261201-stage3-<hash> --skip-scan
```

## 阶段 5：原型系统（MySQL 查询层 + Flask API + Vue3/ECharts）

```bash
# 1. 追加阶段 5 汇总表（幂等）
source .venv/bin/activate
python scripts/init_db.py

# 2. 从冻结 artifacts 装载（只读，幂等；约 20 秒）
python scripts/load_stage5.py --check-only        # 只校验
python scripts/load_stage5.py                     # 全量
# 快速起前端时可先跳过 146 万行主题权重：
# python scripts/load_stage5.py --skip-episode-topics

# 3. 启动 API（macOS 避开 5000，使用 5001）
#    任意单集相似推荐需要读取冻结矩阵，--warm-similarity 可预加载（约 0.5 秒）
python scripts/run_api.py --env-file .env --artifacts-dir artifacts --warm-similarity

# 4. 启动前端（另开终端）
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173

# 5. 验收
python -m pytest -q
python scripts/smoke_stage5.py --env-file .env --artifacts-dir artifacts
npm run build
```

API 端点：`/api/health`、`/api/overview`、`/api/charts/filters`、`/api/charts`、
`/api/markets`、`/api/markets/<region>`、`/api/episodes/<uri>`、`/api/topics`、
`/api/topics/<model>/<topic_id>`、`/api/seeds`、`/api/similar`、`/api/recommend`、
`/api/evaluation`。

`/api/similar?episode_uri=<uri>&scheme=A&top_k=10` 对任意可推荐单集给出相似 Top10：
10 个冻结种子返回冻结实验结果，其他单集现算并标注“演示推荐，未参与人工评测”。
每条结果还带 `explain`：共同 TF-IDF 关键词与共同 LDA/NMF 主题；解释只用于展示，
不参与排序，也不改变冻结 Top10 与分数。该接口需要 `artifacts/` 下的冻结矩阵；
artifacts 缺失时只影响这一个接口，其他页面照常工作。
API 根路径 `http://127.0.0.1:5001/` 返回端点索引；网页入口是
`http://127.0.0.1:5173`，健康检查是 `http://127.0.0.1:5001/api/health`。
详细口径、错误约定与 worktree 注意事项见 `docs/阶段5运行说明.md`。

## 目录

- `src/podcast/`：数据、分析、文本、推荐、评价、API
- `data/`：原始数据与中间产物（不入 git）
- `artifacts/<run_id>/`：每次运行的冻结产物
- `docs/实验协议.md`：实验口径，冻结后只读
- `docs/阶段5运行说明.md`：原型系统的装载、API、前端与验收说明
- `frontend/`：Vite + Vue3 + ECharts（不含 Element Plus）
- `thesis/`：论文初稿与图表
