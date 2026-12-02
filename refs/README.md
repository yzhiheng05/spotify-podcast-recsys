# 参考文献池与引用编号

本目录保存论文的参考文献池与引用编号映射。

## 文件

| 文件 | 说明 |
|---|---|
| `ref_keys.json` | 开题报告旧编号 → 语义 key 的一次性映射，只用于抽取，不参与论文编号 |
| `additions.json` | 开题报告之外的 5 条文献（Röder 2015、Cohen 1960、Landis & Koch 1977、Wirth & Hipp 2000、Rashid 2023） |
| `refs_extracted.json` | 从最终版开题报告 docx 抽取的 18 条原始条目；由 `build_refs.py --extract` 生成 |
| `refs.json` | 23 条文献池；由 `build_refs.py --build-pool` 生成，含 `raw`、`gbt_body` 与核验状态 |
| `citation_order.json` | 按正文首次出现顺序冻结的编号；不要手工编辑 |
| `../thesis/参考文献.md` | 由 `build_refs.py` 生成的参考文献表 |

## 引用写法

正文模板只写引用键，不写数字：

```markdown
单篇：{{CITE:lda2003}}
多篇：{{CITE:salton1988,lda2003}}
```

`build_refs.py` 按章号升序、章内首次出现顺序分配编号；`build_ch1.py` 把键替换为
`<sup>[n]</sup>`。参考文献表使用普通 `[n]`，不加上标。

## 常用命令

```bash
# 重新抽取 18 条（不覆盖 refs.json）
.venv/bin/python scripts/build_refs.py --extract

# 合并 additions.json 并生成 refs.json
.venv/bin/python scripts/build_refs.py --build-pool

# 校验文献池
.venv/bin/python scripts/build_refs.py --check-pool

# 首次编号 / 后续追加
.venv/bin/python scripts/build_refs.py --init-order
.venv/bin/python scripts/build_refs.py --frozen

# 校验引用与参考文献表
.venv/bin/python scripts/verify_refs.py --frozen --strict --recheck-docx
```

## 冻结规则

- `--init-order` 首次生成编号。
- 后续加引用只用 `--frozen`：已冻结 key 的编号不变，新 key 追加到末尾。
- 只有确实需要把新 key 插入已有章节中间时，才用 `--renumber`，并人工检查第 1 章编号是否变化。
- 不要在正文模板里手写 `[n]`；`verify_refs.py` 会检查。

## 统计口径

- 近五年窗口固定为 **2022–2026**；当前 14/23 = 60.9%。
- 外文 17 条、中文 6 条；总数 23 条。
- `verification.status` 为 `pending` 的条目在 `--strict` 下会阻止通过。

## 注意

- 作者姓名只由脚本从 docx 或 `additions.json` 写入，不要从终端输出手抄。
- `--recheck-docx` 会在进程内重新抽取 18 条，与 `refs.json` 的 `raw` 逐字比较。
- 新增文献时，先补 `additions.json` 的 `key`、`gbt_body`、`year`、`lang`、`type` 与
  `verification`，再跑 `--build-pool` 和 `--check-pool`。
