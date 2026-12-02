# 论文合稿生成器

把 `thesis/摘要.md`、`thesis/第1章…` 到 `thesis/第8章…`、`thesis/参考文献.md` 合稿为
学校《毕业论文（设计）写作与排版打印规范》要求的 `.docx`。

## 输入与输出

- 输入：`thesis/摘要.md`、`thesis/第1章_绪论.md` … `thesis/第8章_总结与展望.md`、`thesis/参考文献.md`
- 封面信息：本目录 `meta.json`（姓名、学号、专业班级、指导教师、教学单位、题目、日期）
- 首次使用：复制 `meta.example.json` 为 `meta.json` 并填入个人信息；`meta.json` 已被 `.gitignore` 忽略，不会提交到仓库。
- 封面校徽与校名图片：`assets/cover_logo.png`（取自学校模板 `附件6-1`）。
- 输出：`thesis/毕业论文_合稿.docx`

## 依赖

- Node.js 18+；在本目录运行 `npm install`
- Python 3.12（项目 `.venv`），需要 Pillow；`make_toc.py` 另需 `pymupdf`
- LibreOffice（仅用于生成预览 PDF 与计算目录页码）

```bash
cd scripts/build_thesis_docx
npm install
/Users/yzh/thesis/podcast_system/.venv/bin/python -m pip install pymupdf
```

## 生成步骤

### 1. 解析 Markdown

```bash
/Users/yzh/thesis/podcast_system/.venv/bin/python preprocess.py
```

生成 `thesis_content.json`。这一步把标题、正文、表格、图片、摘要、参考文献与致谢转成结构化数据。

### 2. 首次生成 docx

```bash
node build.js
```

输出 `../../thesis/毕业论文_合稿.docx`。此时目录条目已生成，但页码可能为空或沿用旧值。

### 3. 生成预览 PDF（macOS 中文字体）

LibreOffice 默认可能找不到“宋体/仿宋”，会把中文渲染成空白。用本目录的 `fonts.conf`
把字体映射到 macOS 自带的 SimSun/Songti/FangSong：

```bash
FONTCONFIG_FILE=$PWD/fonts.conf soffice --headless --convert-to pdf --outdir . \
  ../../thesis/毕业论文_合稿.docx
cp 毕业论文_合稿.pdf ../../thesis/毕业论文_合稿_预览.pdf
```

### 4. 计算目录页码并二次生成

```bash
/Users/yzh/thesis/podcast_system/.venv/bin/python make_toc.py --pdf 毕业论文_合稿.pdf
node build.js
```

再次按第 3 步生成 PDF。若页数变化，重复第 4 步，直到 `make_toc.py` 打印的页数稳定。
`toc_entries.json` 是目录缓存条目；目录同时保留 Word 的 TOC 域，在 Word 中改稿后可
右键目录选择“更新域”重算。

## 格式口径

- A4，上/下 2.5 cm，左 3 cm，右 2.5 cm，1.5 倍行距
- 正文宋体小四，首行缩进 2 字符；英文与数字 Times New Roman
- 一级标题宋体小三加粗居中；二级宋体四号加粗；三级宋体小四加粗
- 图题、表题宋体五号；表题在上，图题在下；表格三线格
- 页眉“河南牧业经济学院本科毕业论文（设计）”，宋体小五，下双线 3/4 磅
- 页脚页码 Times New Roman 小五；目录不设页眉页码，摘要起编第 1 页
- 参考文献宋体小四、悬挂缩进；正文引用为上标 `[n]`
- 封面按附件 3 开题报告的样式，信息栏为下划线段落，不使用表格
- 第 2 章 9 条、第 4 章 3 条指标公式用 Word 公式对象（OMML），按章编号；正文引用式（2-1）等

## 需要人工确认的地方

1. `meta.json` 的封面信息与日期。
2. `build.js` 中 `acknowledgmentSection` 之前生成的致谢段落只是草稿，请按个人情况修改。
3. 题目共 31 个字，超过学校“一般不超过 20 字”的建议；题目来自开题报告与任务书，如需缩短请先统一官方材料。
4. 目录页码按 LibreOffice 预览计算；Word 的分页可能略有差异，提交前在 Word 中更新一次目录域。
