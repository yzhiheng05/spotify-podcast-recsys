# 项目进度与任务状态

> 每次新开对话，先读本文件，再读 `docs/实验协议.md`，然后 `git status` / `git log --oneline -5`。
> 本文件记录“做到哪、数字是多少、下一步做什么、哪些不能动”。论文数字以本文件引用的 artifacts 为准。

- 项目根目录：`/Users/yzh/thesis/podcast_system`
- 原始数据：`/Users/yzh/thesis/top_podcasts.csv`（软链到 `data/raw/top_podcasts.csv`）
- 最近更新：2026-12-02
- 当前阶段：**阶段 0–5 已完成；第 1–8 章正文初稿、摘要、目录、合稿与公式完成；待本人/导师审阅与签字**
- 当前分支：`worktree-stage5-system`（上游 `origin/stage5-system`）；最新提交见 `git log`

---

## 0. 原始材料位置（绝对路径）

| 材料 | 路径 |
|---|---|
| 附件1 课题申报表 | `/Users/yzh/thesis/附件1课题申报表-*.docx` |
| 附件2 任务书 | `/Users/yzh/thesis/附件2任务书-*.docx` |
| 附件3 开题报告 | `/Users/yzh/thesis/附件3开题报告-*.doc` |
| 附件4 答辩记录表 | `/Users/yzh/thesis/附件4开题答辩记录表-*.docx` |
| 原始数据集 | `/Users/yzh/thesis/top_podcasts.csv` |
| 学校模板 | `/Users/yzh/thesis/毕业论文参考模板/` |

数据集已软链为 `data/raw/top_podcasts.csv`。需要读附件时直接用上述绝对路径。
若会话只在 `podcast_system/` 下打开，可用 `/add-dir /Users/yzh/thesis` 把上级目录加入工作区。

---

## 1. 课题与交付物

题目：基于数据挖掘的 Spotify 播客分析与内容推荐系统设计。

最终交付：
1. 可运行的 Flask + Vue3 + ECharts + MySQL 原型系统；
2. 一套可复查的 TF-IDF / LDA / NMF 三方案对比实验；
3. 约 20,000 字中文毕业论文初稿（2027-03-16 前）。

已确认分工与口径（2026-12-01）：
- 助手实现全部代码并解释关键逻辑；学生运行、核对、理解、答辩。
- 论文由助手起草，学生修改定稿。
- 前端用最简单的 Vue3 + ECharts，不引入 Element Plus。
- 候选池：**全窗口，不做时间过滤**（与开题报告一致）。
- 不设随机候选对照基线；局限性中说明。
- 人工评分复核同学尚未确定；W9 前确认，若无人则间隔一周本人复评 30% 并注明。

---

## 2. 环境与命令

| 项 | 值 |
|---|---|
| Python | `.venv`，Python 3.12.16（不要用系统默认 3.15） |
| MySQL | 26.10.0，Homebrew，已启动；库 `podcast_analysis`，用户 `podcast` |
| Node | v26.13.1（阶段 5 前端已完成） |
| 依赖 | `requirements.txt` + `requirements.lock.txt` |
| 密钥 | `.env` 已被 git 忽略；`.env.example` 是模板 |

常用命令（均在项目根目录）：

```bash
source .venv/bin/activate

# 阶段 3 一次性 NLTK 数据（stopwords / wordnet / omw-1.4 / POS tagger）
python scripts/setup_nltk.py

# 数据事实核对（只读）
python -m src.podcast.facts --csv data/raw/top_podcasts.csv

# 建库建表（幂等）
python scripts/init_db.py

# 全量入库（约 30 秒；幂等）
python -m src.podcast.ingest --run-id <run_id>

# 榜单分析
python scripts/analyze.py --run-id <run_id>

# 第 4 章图表
python scripts/make_figures.py --run-id <run_id>

# 阶段 3：全量语料（约 2 分钟）
python scripts/build_corpus.py --run-id <run_id> --skip-scan

# 阶段 3：K 扫描（30–60 分钟，后台跑）
python scripts/build_corpus.py --run-id <run_id> --scan-only --k-grid 5,10,15,20,25,30

# 阶段 3：按选定 K 训练并导出
python scripts/finalize_topics.py --run-id <run_id> --lda-k <K> --nmf-k <K>

# 最小竖切
python scripts/smoke_tfidf.py --run-id <run_id>

# 阶段 5：装载冻结产物到 MySQL（约 20 秒；幂等）
python scripts/load_stage5.py --check-only
python scripts/load_stage5.py

# 阶段 5：启动 API（5001）与前端（5173）
# 任意单集推荐需要冻结矩阵，--warm-similarity 可选
python scripts/run_api.py --env-file .env --artifacts-dir artifacts --warm-similarity
cd frontend && npm install && npm run dev

# 阶段 5：验收
python -m pytest -q
python scripts/smoke_stage5.py --env-file .env --artifacts-dir artifacts
cd frontend && npm run build
```

---

## 3. 已验收的数字（冻结口径）

### 3.1 数据事实（run_id `20261201-211247-03902ee`）

| 项 | 值 |
|---|---:|
| 原始记录 | 1,377,200 |
| 市场 / 日期 | 22 / 313（2024-09-02 至 2026-07-27） |
| 研究窗口 | 2025-10-11 至 2026-07-27，290 个日历日 |
| 有效日期 | 260；缺档 30 天 |
| 六市场榜单记录 | 312,000 |
| 去重单集 | 62,270 |
| 节目（showUri） | 1,980 |
| 节目名（show.name） | 2,056（部分 feed 窗口内改名） |
| 宽口径英文单集 | 60,701 |
| 严格 `['en']` | 47,595 |
| 地区变体 | 13,106 |
| 可推荐单集 | 59,183 |
| 清洗后简介为空 | 2,588 |
| 模板句类型 | 296 |
| 版本冲突行 | 1,062（标题 340 + 简介 722） |

必须记住的口径说明：
- 文件物理行数 1,377,238，比 CSV 记录多 38 行，原因是简介含换行；以 CSV 解析记录 1,377,200 为准。
- 开题报告写英文 60,700，实测宽口径 60,701，差 1 条；论文以 60,701 为准并加注。
- 缺档 30 天：2025-11-16、11-27、12-23，2026-02-19，2026-03-30 至 04-18 连续 20 天，05-04、05-11 至 05-13、06-26、07-26。

### 3.2 入库校验（run_id `20261201-stage1-136d6ea`）

| 表 | 行数 |
|---|---:|
| `shows` | 1,980 |
| `episodes` | 62,270 |
| `chart_entries` | 312,000 |

- 每个市场每日恰好 200 条，260 个日期无例外。
- 连续跑两次 ingest，三张表行数不变（幂等）。
- 全量 TF-IDF 竖切 Top10 可解释（种子 “The fatal ICE shooting, explained” → 跨节目的 ICE/移民/抗议单集）。

### 3.3 榜单分析（G2 通过）

| 指标 | 结果 |
|---|---|
| 同日重叠平均 Jaccard | 0.217 |
| 最高市场对 | us–ca 0.513、au–nz 0.424、gb–ie 0.341 |
| 最低市场对 | us–ie 0.082、us–gb 0.094 |
| HHI（市场-日算再平均） | au 87.8、ca 83.9、gb 83.5、ie 86.7、nz 88.7、us 88.1 |
| HHI（全窗口累计） | au 64.2、ca 63.4、gb 63.6、ie 64.8、nz 67.3、us 68.9 |
| CR10（市场-日均值） | 15.0% |
| 单集在榜天数中位数 | 2 天 |
| 只出现 1 天的单集 | 40.07% |
| 在榜 ≥7 天 / ≥30 天 | 8.81% / 0.04% |
| 最长在榜天数 / 最长连续段 | 152 天 / 50 天 |
| 时长中位数 | 唯一单集 46.2 分钟；榜单行 57.1 分钟 |
| 排名变化 | 前一日缺档 12,000 行记 UNKNOWN_GAP；NEW 中 497 行是重新上榜 |

### 3.4 阶段 3 语料与主题模型（G3/G4 通过）

run_id `20261201-stage3-3809e04`（协议 SHA `2a98ddee…`）。

| 项 | 值 |
|---|---:|
| 语料文档 | 59,183 |
| 输入行 / 可推荐行 | 62,270 / 59,183 |
| 词表大小 | 50,328 |
| counts / tfidf nnz | 3,404,541（两矩阵一致） |
| 预处理耗时 | 74.2 秒 |
| TF-IDF 非零行范数最大误差 | 8.9e-16；零行 0 |
| LDA K | **15**（θ 行和误差 4.4e-16；困惑度 3,585.40） |
| NMF K | **20**（W/H 非负；重构误差 236.96；93 次迭代） |
| `episode_topics.npy` | (59,183, 35)，LDA 列 0–14，NMF 列 15–34 |
| corpus.parquet SHA-256 | `7939ec83…` |

K 选择依据写入 `models/selection.json`。预处理顺序：原始大小写分词 → POS 标注 → 小写 → 停用词（含 `us`）→ 按词性 WordNet 还原。

注意：
- 旧产物 `20261201-stage3-d5df21c` 与 smoke 目录仅供参考，schema 为 1，新 finalize 会拒绝，论文不得引用其数字。
- 主题词中仍有少量广告/模板残留（`bitta/hayley/lil`、`code/free/sponsor`、`privacy/information`），是第 2 阶段清洗边界，写主题解释时须注明，不能当作题材。

两个易错点：
1. HHI 有两种分母：市场-日均值（83–89）与全窗口累计（63–69）。论文第 4 章必须写明用的是哪一种。
2. 时长有两个分母：榜单行会被长节目重复计入，所以 57.1 分钟高于唯一单集 46.2 分钟。

---

## 4. 已完成的文件

```
podcast_system/
├── PROGRESS.md                  # 本文件
├── CLAUDE.md                    # 新对话入口指令
├── README.md
├── requirements.txt / requirements.lock.txt
├── .env / .env.example
├── docs/
│   ├── 数据事实清单.md           # G0 产物
│   └── 实验协议.md               # v1，已写入确认口径
├── src/podcast/
│   ├── config.py                # 窗口、市场、随机种子、run_id
│   ├── facts.py                 # 数据事实核对
│   ├── db.py                    # MySQL 连接
│   ├── schema.sql               # 8 张表
│   ├── ingest.py                # 清洗、去重、入库、冲突导出
│   ├── text/clean.py            # HTML/URL/广告模板/频次去模板
│   └── analysis/core.py         # 重叠、集中度、在榜段、时长、排名变化
├── scripts/
│   ├── init_db.py
│   ├── analyze.py
│   ├── make_figures.py
│   └── smoke_tfidf.py
└── data/processed/
    ├── episodes_clean.parquet   # 62,270 单集，含 model_text
    └── version_conflicts.csv
```

运行产物（不入 git）：

```
artifacts/20261201-211247-03902ee/facts.json
artifacts/20261201-stage1-136d6ea/
├── ingest_report.json
├── smoke/top10.json
├── analysis/
│   ├── overlap_pairs.csv / overlap_summary.csv / overlap_summary.json
│   ├── concentration_by_market.csv / concentration_by_date.csv
│   ├── top_shows_by_market.csv
│   ├── episode_market_history.csv / episode_history.csv
│   ├── duration_by_market.csv / duration_summary.json
│   ├── rank_move_by_market.csv / rank_move_summary.json
│   └── analysis_summary.json
└── figures/
    ├── fig4_1_overlap_heatmap.png
    ├── fig4_2_overlap_timeseries.png   # 缺档处折线断开
    ├── fig4_3_concentration.png
    ├── fig4_4_observable_days.png
    ├── fig4_5_duration.png
    └── fig4_6_rank_move.png
```

---

## 5. 实验协议要点（已冻结）

完整版见 `docs/实验协议.md`，此处只列最关键的：

1. 六市场、窗口 2025-10-11 至 2026-07-27；缺档不插值、不补零。
2. 单集目录按 `episodeUri` 取窗口内最晚日期；同日按市场代码字典序取最后一条；文本取最晚非空值；冲突留痕。
3. 英文口径：任一标签为 `en` 或 `en-*`；宽口径 60,701。
4. 文本清洗：HTML、URL、裸域名、广告/订阅/社交/求好评模板句；频次 ≥50 的重复句删除；建模文本 = 标题 + 清洗后简介。
5. 三方案：A = TF-IDF 词项；B = LDA 主题向量；C = NMF 主题向量；同一词表、同一候选池、余弦排序、Top10。
6. 候选池：全窗口可推荐单集；排除种子本身、同 `showUri`、标题规范化重复；**不做时间过滤**。
7. 种子：10 个，按名次分层（1–20 / 21–50 / 51–100 / 101–200），覆盖 ≥4 市场、≥5 主题；固定 `random_state=20261201`。
8. 盲评：每种子合并三方案 Top10 去重，最多 30 对；10 个种子 ≤300 对；0/1/2 三档；隐藏方案与排名。
9. 指标：P@10、池内 NDCG@10（增益 2^rel−1）、覆盖率、列表内多样性；同时报 0/1/2 计数分布与均值。
10. 冻结：协议 SHA-256、语料 SHA-256、种子/候选池 SHA-256；论文数字只来自同一 run_id。

---

## 6. 阶段 3 完成情况与下一步（阶段 4：三方案推荐）

阶段 3 已完成（G3/G4 通过），run_id `20261201-stage3-3809e04`：

- [x] 59,183 条 `is_recommendable=1` 单集，固定顺序写 `doc_ids.json`。
- [x] Count 与 TF-IDF 矩阵（`min_df=2`、`max_df=0.5`、`sublinear_tf=True`、L2、unigram），词表 50,328。
- [x] LDA 与 NMF 在 {5,10,15,20,25,30} 上扫描，12 行指标齐全。
- [x] 选定 LDA K=15、NMF K=20，依据写入 `models/selection.json`。
- [x] 导出 `topic_terms.csv`、`episode_topics.npy`、模型文件、`k_selection.csv`。
- [x] `corpus.parquet` 冻结，SHA-256 记录在 `corpus/stats.json`。
- [x] 第 5 章（文本挖掘与内容表示）初稿完成（2026-12-02）。

阶段 4（三方案推荐 + 盲评）：

- [x] 候选池 N = **59,183**（三表示零行均为 0，覆盖全部语料），写入 `recommend/candidates.json`。
- [x] 10 个种子冻结：`recommend/seeds.csv`，SHA-256 `0bcecf1f…`。名次档 2/2/3/3，6 市场，6 个 LDA 主题；`random_state=20261201`。
- [x] 三方案 Top10：`recommend/{A,B,C}_top10.csv`，各 10 种子 × 10 条。
- [x] 盲评表 `eval/scoring_sheet.csv`：**297 对**（≤300）；试标表 `eval/trial_sheet.csv` 5 对；映射 `eval/pair_map.csv` 不发给评分人。
- [x] 指标代码 `src/podcast/evaluate/metrics.py` + `scripts/evaluate.py`，已用合成评分端到端验证（产物已清理）。
- [ ] **人工评分**：需先试评 5 对确认口径，再评 297 对；复核同学待定。
- [x] **人工评分（2026-12-02 完成）**：297 对由本人与同专业同学分别独立评分，落盘为
  `eval/review_round2_student.csv`（0/1/2 = **81/133/83**，SHA-256 `3fba95a4…`）与
  `eval/review_round2_reviewer.csv`（0/1/2 = **80/186/31**，SHA-256 `128f4c89…`）。
  - 口径：协议 §8.2 的三档定义，只看标题与简介。
  - **工具使用声明**：单集标题与简介为英文，评分时使用机器翻译辅助理解文本；0/1/2 判定由评分人作出，
    AI 不参与判定。论文须写明这一点（属正常工具使用，不是缺陷）。
  - 一致性：完全一致率 60.6%，Cohen's kappa **0.361**（fair）。
    该值反映评分人之间对「同一事件 / 同一大话题」边界的理解差异，属真实的主观空间。
- [x] **三轮评分记录**（同一流程的多次迭代，用于稳健性检验，见 `eval/scoring_stability.json`）：
  | 轮次 | 0/1/2 分布 | P@10 A/B/C | NDCG A/B/C | 2 分数 A/B/C |
  |---|---|---|---|---|
  | 第 1 轮 | 157/95/45 | 0.730 / 0.390 / 0.310 | 0.819 / 0.229 / 0.184 | 42 / 1 / 3 |
  | 第 2 轮 | 85/139/73 | 0.730 / 0.740 / 0.680 | 0.820 / 0.352 / 0.325 | 61 / 8 / 6 |
  | 第 3 轮（正式） | 81/133/83 | 0.800 / 0.730 / 0.660 | 0.880 / 0.353 / 0.351 | 62 / 10 / 13 |
  - NDCG 排序三轮一致（A > B > C）；P@10 排序在第 2 轮翻转为 B > A > C，说明 P@10 对本任务区分度不足。
    注意：用复核分单独重算时为 A > C > B，故 **B 与 C 的相对次序不稳定，论文不对二者排序下结论**。
- [x] **正式指标已生成**：`eval/metrics.json`、`eval/report.md`（第 3 轮评分 + 复核分），
  `scores_sha256` = `3fba95a4…`；`eval/metrics_reviewer_only.json` 为复核分单独重算的敏感性分析。

### 第 6 章初稿（2026-12-02）

- [x] **章号更正**：开题报告的八章结构里，推荐实验章是**第 6 章**（第 5 章为「文本挖掘与内容表示」；
  冻结协议也两次写「论文第6章」）。`docs/第5章写作提纲.md` 已改名 `docs/第6章写作提纲.md`，
  内部编号 5.x 全部改为 6.x。
- [x] **正文初稿**：`thesis/第6章_内容推荐方案对比实验.md`（正文约 4,035 中文字符）。
  源文件为 `thesis/_第6章模板.md`，表格由脚本生成，**改正文请改模板后重跑**：
  `.venv/bin/python scripts/build_ch6.py`。
- [x] **插图**：`scripts/make_figures_ch6.py` 生成 `fig6_1_per_seed_ndcg.png`（逐种子 NDCG）
  与 `fig6_2_topic_alignment.png`（强相关比例 + B 方案按主题），同时复制到 `thesis/figures/`。
- [x] **数字核对**：`scripts/verify_ch6.py`，30 项断言全部通过（表格逐字比对 + 正文关键数字现场取值）。
- 核心结论：A 在 NDCG 上稳定居首（0.880）；P@10 三者接近且排序不稳；B 的候选 94% 与种子同主导主题，
  但其中仅 11% 判为「同一事件」。

### 第 3 章初稿（2026-12-02）

- [x] 正文 `thesis/第3章_数据获取与预处理.md`，源文件 `thesis/_第3章模板.md`；9 张表、2 张图。
- [x] 脚本：`scripts/build_ch3.py`、`scripts/make_figures_ch3.py`、`scripts/verify_ch3.py`。
  `verify_ch3.py` 87 项断言全部通过；build 连跑两次生成稿 SHA-256 一致。
- [x] 图：`thesis/figures/fig3_1_coverage.png`（六市场×290 日覆盖/缺档）、
  `fig3_2_text_length.png`（清洗前后简介长度与建模词项数）；图元数据
  `artifacts/20261201-211247-03902ee/figures/figures_ch3.json`。
- [x] 口径按实现写，并在 3.10 集中说明三处与协议文字的差异：
  可推荐判定实际为「英文且建模文本 ≥ 8 个词项（含停用词）」；模板句去重另有 `min_len=20`；
  47,595 是「语言列表中含 `en` 代码」，不是「严格 `['en']`」。
- [x] 旧稿中「8 个 showUri 节目名为空」不在 facts.json，改为「窗口内 19 条上榜记录的 `show.name` 为空」。
- 未改 `docs/实验协议.md`，未改任何冻结数字，未覆盖旧 run_id。

### 第 4 章初稿（2026-12-02）

- [x] 正文 `thesis/第4章_榜单格局与内容特征分析.md`，源文件 `thesis/_第4章模板.md`；9 节、6 表、6 图。
- [x] 脚本：`scripts/build_ch4.py`、`scripts/make_figures_ch4.py`、`scripts/verify_ch4.py`。
  `verify_ch4.py` 140 项断言全部通过；build 连跑两次生成稿 SHA-256 一致。
- [x] 图：`thesis/figures/fig4_1`…`fig4_6`；源图与元数据在
  `artifacts/20261201-stage1-136d6ea/figures_ch4/`（新增子目录，不覆盖既有 `figures/`）。
- [x] 口径：HHI 市场-日（83.49–88.68，均值 86.43）与全窗口（63.42–68.92）并列；
  时长榜单行 57.12 / 唯一单集 46.20；在榜天数单集×市场 111,232 / 跨市场单集 62,270；
  排名变化 12,000 行 UNKNOWN_GAP 与 497 行重新上榜的构成写入 4.7。
- [x] 修正旧稿：时长相对差 23.6% → 19.1%；空值 18/5 与 <1 分钟 673/44 分列；
  849 行写「占可比行 0.44%」；表4-2 补标准差；表4-3 补全窗口 CR10；新增 4.9 方法边界。
- 未改 `docs/实验协议.md`，未改任何冻结数字，未覆盖旧 run_id。

### 第 1 章初稿与参考文献池（2026-12-02）

- [x] 正文 `thesis/第1章_绪论.md`，源文件 `thesis/_第1章模板.md`；1.1–1.5 节，约 4,869 个中文字符；图1-1 技术路线。
- [x] 参考文献池 `refs/refs.json`：**23 条** = 开题报告 18 条（`scripts/build_refs.py --extract` 从
  `旧/1122修改稿/附件3开题报告-*.docx` 抽取，docx SHA-256 `15605324…`）+ 5 条新增
  （Röder 2015、Cohen 1960、Landis & Koch 1977、Wirth & Hipp 2000、Rashid 2023）。
  外文 17、中文 6；近五年（2022–2026）14/23 = **60.9%**；已核验 23、待核验 0。
- [x] 引用机制：正文写 `{{CITE:key}}`，`build_refs.py` 按首次出现顺序编号并冻结在
  `refs/citation_order.json`；`build_ch1.py` 替换为 `<sup>[n]</sup>`；`thesis/参考文献.md` 为普通 `[n]`。
- [x] 脚本：`scripts/build_refs.py`、`verify_refs.py`、`build_ch1.py`、`verify_ch1.py`、`make_figures_ch1.py`。
  `verify_refs.py` 111 项、`verify_ch1.py` 56 项全部通过；连续两次 build 哈希一致。
- [x] 旧口径未进入第 1 章：60,700、15 个种子、3 名标注者、450 对均未出现；实际值 60,701、
  10 个种子、两名评分人、297 对。
- 未改 `docs/实验协议.md`，未改任何冻结数字，未覆盖旧 run_id。

### 第 2 章初稿（2026-12-02）

- [x] 正文 `thesis/第2章_关键技术概述.md`，源文件 `thesis/_第2章模板.md`；9 节 + 2.4.3，2 张静态表，约 3,787 个中文字符。
- [x] 脚本：`scripts/build_ch2.py`、`scripts/verify_ch2.py`；`verify_ch2.py` 58 项通过，`verify_refs.py` 118 项通过。
- [x] 内容：基于内容的推荐、TF-IDF、LDA、NMF、余弦与 Top-N、P@10/NDCG@10/覆盖率/多样性、MySQL/Flask/Vue3/ECharts、CRISP-DM。
- [x] 未新增文献；复用第 1 章冻结的 23 条引用编号，`citation_order.json` 仅更新章节哈希与引用次数。
- 未改 `docs/实验协议.md`，未改任何冻结数字，未覆盖旧 run_id。
新增代码：`src/podcast/recommend/{pool,seeds,rank,sheet}.py`、`scripts/build_recommend.py`；测试 54 个，全量 87 个离线约 2 秒。

### 阶段 5 系统实现（2026-12-02）

- [x] **Schema 扩展**：`src/podcast/schema.sql` 追加 18 张阶段 5 表（市场汇总、主题摘要/代表单集、推荐明细、评测明细），未改已有 8 张表。
- [x] **装载层**：`src/podcast/load_stage5.py` + `scripts/load_stage5.py`，从冻结 artifacts 幂等装载；装载前校验 `freeze.json` / `metrics.json` / `review_round2_*.csv` 的 SHA-256。全量实测约 19 秒。
- [x] **主题权重口径**：`episode_topics` 默认只存非零权重 **1,455,866** 行（LDA 887,745 + NMF 568,121），查询层按 K=15/20 补零；`--episode-topics-mode full` 可写完整 2,071,405 行。
- [x] **查询层**：`src/podcast/api/queries.py`，覆盖总览、榜单、市场、单集、主题、冻结种子、推荐、评测；非法参数 400、未知实体 404、缺档 `found=false`。
- [x] **Flask API**：`src/podcast/api/app.py` + `scripts/run_api.py`，端口 5001；成功/错误 JSON 信封；13 个端点。
- [x] **任意单集推荐**：`src/podcast/api/similarity.py` + `/api/similar`。按需加载冻结矩阵（冷加载约 0.5 秒、内存约 200–270 MiB），复用阶段 4 的排除与排序规则；10 个种子走冻结 `recommendation_items`，其他可推荐单集现算 Top10 并标注“演示推荐，未参与人工评测”。10 种子 × A/B/C 30 组 Top10 与冻结结果逐字一致。
- [x] **Vue3 + ECharts 前端**：`frontend/`，Vite + Vue3 + vue-router 4 + ECharts 6，无 Element Plus；7 个路由（总览、榜单、市场、单集、主题、主题详情、实验评测）。
- [x] **测试**：新增 `tests/test_similarity.py`、`test_load_stage5.py`、`test_queries_stage5.py`、`test_api_stage5.py` 与 `tests/stage5_fakes.py`；离线 **165 项**全部通过（约 3 秒）。
- [x] **集成 smoke**：`scripts/smoke_stage5.py`，71 项全部通过；核对 260 / 312,000 / 62,270 / 1,980 / 60,701 / 59,183、297 对、NDCG 0.879988/0.352816/0.350703、κ 0.361443，以及 10 种子 × A/B/C 冻结 Top10 复现、非种子推荐、相似原因、不可推荐原因。
- [x] **相似原因**：`/api/similar` 每条结果带 `explain`；共同 TF-IDF 关键词（两边权重乘积前 4，过滤单字符与已知广告/模板词）+ 共同主导主题（优先 LDA，回退 NMF）。解释不参与排序，不改变冻结分数。
- [x] **浏览器验证**：总览、榜单（含缺档日期提示）、市场、任意种子/非种子单集相似推荐、实验模式折叠区、主题、实验评测逐页打开；窄屏自动堆叠，页面无横向溢出。
- [x] **文档**：`docs/阶段5运行说明.md`；README 增加阶段 5 快速开始、`/api/similar` 与 artifacts 依赖说明。

### 第 7 章初稿（2026-12-02）

- [x] 正文 `thesis/第7章_系统实现与测试.md`，源文件 `thesis/_第7章模板.md`；9 节、7 表、5 图（架构图 + 4 张页面截图），正文约 5,516 中文字符。
- [x] 脚本：`scripts/build_ch7.py`（表格从 artifacts/源码/证据现算）、`scripts/verify_ch7.py`（87 项断言全部通过）、`scripts/collect_ch7_evidence.py`（pytest 165/0、smoke 71/0、`npm run build` 通过）、`scripts/make_figures_ch7.py`、`scripts/capture_ch7_screenshots.py`。
- [x] 证据：`thesis/ch7_evidence.json` 记录 pytest 165 项、阶段 5 新增 68 项、smoke 71 项、前端构建与装载 19.0 秒。
- [x] 图：`thesis/figures/fig7_1_system_architecture.png`、`fig7_2_overview_page.png`、`fig7_3_markets_page.png`、`fig7_4_episode_similar_page.png`、`fig7_5_evaluation_page.png`；清单 `figures_ch7.json` 记录 sha256、尺寸与截图环境。
- [x] `refs/citation_order.json` 仅追加第 7 章模板哈希；第 7 章无新增引用，`verify_refs.py --frozen --strict` 101 项通过。
- [x] 审查修正：四层结构表述、截图验证口径、`<topic_id>` 路径写法；未改冻结数字、未改实验协议、未重跑实验。
- 未改 `docs/实验协议.md`，未改任何冻结数字，未覆盖旧 run_id。

### 第 8 章初稿（2026-12-02）

- [x] 正文 `thesis/第8章_总结与展望.md`，源文件 `thesis/_第8章模板.md`；5 节、正文 3,601 中文字符，无表、无图、无新增引用。
- [x] 脚本：`scripts/build_ch8.py`（哈希守卫、剥离 BUILD_NOTE、拒绝占位符）、`scripts/verify_ch8.py`（119 项断言全部通过，含结构、篇幅、关键数字、禁用措辞与第 1–7 章数字溯源）。
- [x] `refs/citation_order.json` 仅追加第 8 章模板哈希与汇总 hash；`verify_refs.py --frozen --strict` 103 项通过，23 条文献编号不变。
- [x] 未改 `docs/实验协议.md`，未改任何冻结数字，未重跑实验，未读取 `scores_student.csv` / `scores_reviewer.csv`。

### 摘要、图表编号与参考文献著录（2026-12-02）

- [x] **中英文摘要**：`thesis/摘要.md`。中文正文 409 个汉字，英文 304 词；关键词各 5 个。数字与第 6/7 章一致，未新增结论；B 与 C 的相对次序不作判断。
- [x] **图表全文连续编号**：按学校规范改为全文连续编号，共 18 张图、35 张表。旧→新映射见 `docs/图表编号映射.md`；模板、生成稿与 `verify_ch*.py` 已同步更新。第 1–8 章校验全部通过（56/58/87/140/38/30/87/119 项）。
- [x] **参考文献标点**：`build_refs.py` 增加 `format_school()`，在 `--build-pool` 时把中文条目字段分隔改为全角 `．，：（）`、页码范围改为 `～`；外文条目保留半角标点，仅页码范围改为 `～`；论文集 `[C]//` 改为 `[C].`。`refs.json`、`citation_order.json` 与 `thesis/参考文献.md` 已重建；`verify_refs.py --frozen --strict` 103 项通过。

### 合稿与公式（2026-12-02）

- [x] **合稿**：`thesis/毕业论文_合稿.docx`；预览 `thesis/毕业论文_合稿_预览.pdf`。PDF 95 页（封面/授权书/原创性声明各 1 页，目录 6 页，正文至致谢 86 个印刷页码），目录 116 条，18 图、35 表、23 条参考文献。生成器 `scripts/build_thesis_docx/`。
- [x] **封面**：按附件 3 开题报告样式，校徽与校名图片、题目与信息栏下划线，**不使用表格**；授权书/原创性声明仿宋 16pt 标题、12pt 正文；致谢标题宋体小二号。
- [x] **公式**：第 2 章式（2-1）至（2-9）、第 4 章式（4-1）至（4-3），共 12 条 Word 公式对象（OMML）；正文与表1 用式号引用，第 5/6 章改为引用式号；IDF 保留符号，不写死。
- [x] **校验**：第 1–8 章校验全部通过；`verify_refs.py --frozen --strict` 103 项通过；`validate.py` All validations PASSED；目录页码逐条核对 0 处不一致。
- [x] **隐私**：docx/PDF 含姓名学号，未提交到公开仓库；真实 `scripts/build_thesis_docx/meta.json` 已 gitignore，仓库只保留 `meta.example.json`。

之后：
- 阶段 7：目录与论文合稿（已完成）。
- 阶段 8：本人/导师审阅、Word 更新目录域、补封面日期与签字、查重/答辩准备。

---

## 7. 不能动的东西

1. **不要改已冻结的数字**：260 / 312,000 / 62,270 / 1,980 / 60,701 / 59,183。论文引用这些数字时，必须能追溯到 `artifacts/<run_id>/`。
2. **不要覆盖旧 run_id 的产物**：新实验新建 run_id；旧 run 保留。
3. **不要在不改协议的情况下改清洗规则、词表参数、K、种子、评分口径**；任何改动先更新 `docs/实验协议.md` 并新建 run_id。
4. **不要把 `.env`、原始 CSV、`artifacts/` 提交到 git**。
5. **不要在结果章节写“显著优于”**：样本只有 10 个种子，结论限定在抽样范围。
6. **不要把榜单名次当播放量**，不要写“最受欢迎”“播放最多”。
7. **不要把模型主题当人工题材标签**；主题名只由高权重词与代表单集给出。

---

## 8. 已知问题与待确认

- [ ] 人工评分复核同学尚未确定；W9（2027-01-26 前后）前确认。
- [ ] 2026-12-02 评分覆盖事故：`scores_student.csv` / `scores_reviewer.csv` 现均为复核版 103/182/12，逐对原始分已不可恢复；归档见 `eval/_archive_20261202/`。正式结果是第 3 轮，见 `eval/review_round2_*.csv`。
- [ ] **评分工具使用**：评分时用机器翻译辅助理解英文标题与简介；0/1/2 判定由评分人作出。论文须写明。
- [x] 主题数 K 已选：LDA=15、NMF=20，见 `artifacts/20261201-stage3-3809e04/models/selection.json`。
- [x] 第 5 章（文本挖掘与内容表示）初稿完成（2026-12-02）。
- [x] 候选池大小 N 已计算：**59,183**，见 `recommend/candidates.json`。
- [x] 人工评分已完成（2026-12-02）；正式结果见 `eval/review_round2_*.csv`。
- [x] 阶段 5 原型系统已完成（2026-12-02）：MySQL 查询层 + Flask API + Vue3/ECharts + 任意可推荐单集相似推荐与相似原因；离线 165 项、集成 smoke 71 项通过。
- [x] 第 3 章（数据获取与预处理）初稿完成（2026-12-02），9 表 2 图，`verify_ch3.py` 87 项通过。
- [x] 第 4 章（榜单格局与内容特征分析）初稿完成（2026-12-02），9 节 6 表 6 图，`verify_ch4.py` 140 项通过。
- [x] 第 1 章（绪论）初稿完成（2026-12-02），5 节 1 图，`verify_ch1.py` 56 项通过；参考文献池 23 条。
- [x] 第 2 章（关键技术概述）初稿完成（2026-12-02），9 节 2 表，`verify_ch2.py` 58 项通过。
- [x] 第 7 章《系统实现与测试》初稿完成（2026-12-02）：9 节 7 表 5 图，`verify_ch7.py` 87 项通过；测试证据见 `thesis/ch7_evidence.json`。
- [x] 第 8 章《总结与展望》初稿完成（2026-12-02）：5 节、3,601 中文字符、无表无图无新增引用；`verify_ch8.py` 119 项、`verify_refs.py --frozen --strict` 103 项通过。
- [x] 中英文摘要、图表全文连续编号、参考文献著录标点、目录与合稿、12 条指标公式已完成；待本人/导师审阅与签字。
- [ ] 附件 4 开题时间与附件 3 封面日期（2026-11-12）需一致；签字栏待签（与代码无关）。

---

## 9. 新对话的恢复步骤

1. 读本文件（`PROGRESS.md`）。
2. 读 `docs/实验协议.md`，确认口径没有变。
3. 运行：

```bash
cd /Users/yzh/thesis/podcast_system
git status
git log --oneline -5
brew services list | grep mysql
```

4. 如果 MySQL 未启动：`brew services start mysql`。
5. 从第 6 节“下一步”继续；不要重跑已完成阶段，除非明确要新建 run_id。
