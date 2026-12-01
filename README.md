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

## 目录

- `src/podcast/`：数据、分析、文本、推荐、评价、API
- `data/`：原始数据与中间产物（不入 git）
- `artifacts/<run_id>/`：每次运行的冻结产物
- `docs/实验协议.md`：实验口径，冻结后只读
- `frontend/`：Vite + Vue3 + ECharts
- `thesis/`：论文初稿与图表
