const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, Header, Footer, PageNumber, TableOfContents, HeadingLevel,
  AlignmentType, BorderStyle, WidthType, LineRuleType, SectionType,
  PageBreak, LeaderType, VerticalAlign, TabStopType, TabStopPosition,
  TableLayoutType, UnderlineType,
} = require("docx");
const { estimatePageNumbersWith } = require("docx/layout");

const ROOT = path.resolve(__dirname, "../..");
const DATA = JSON.parse(
  fs.readFileSync(path.join(__dirname, "thesis_content.json"), "utf8")
);
const { FORMULAS } = require("./formulas");

const FONT = { ascii: "Times New Roman", eastAsia: "宋体", hAnsi: "Times New Roman" };
const FANGSONG = { ascii: "仿宋", eastAsia: "仿宋", hAnsi: "仿宋" };
const HEITI = { ascii: "黑体", eastAsia: "黑体", hAnsi: "黑体" };
const TNR = "Times New Roman";
const COVER_LOGO = path.join(__dirname, "assets", "cover_logo.png");

const PAGE = {
  size: { width: 11906, height: 16838 },
  margin: { top: 1417, right: 1417, bottom: 1417, left: 1701, header: 708, footer: 708, gutter: 0 },
};
const CONTENT_WIDTH = 8788;

function run(text, opts = {}) {
  const attrs = {
    text,
    font: opts.font || FONT,
    bold: !!opts.bold,
    superScript: !!opts.sup,
    ...(opts.italics ? { italics: true } : {}),
  };
  if (opts.size !== undefined) attrs.size = opts.size;
  return new TextRun(attrs);
}

function inlineRuns(runs, base = {}) {
  return runs.map((r) => run(r.text, {
    ...base,
    bold: r.bold || base.bold,
    sup: r.sup || false,
    size: r.sup ? 21 : (base.size || 24),
  }));
}

function bodyPara(runs, opts = {}) {
  return new Paragraph({
    style: "Body",
    alignment: opts.alignment || AlignmentType.JUSTIFIED,
    children: inlineRuns(runs, { size: opts.size || 24 }),
    ...(opts.keepNext ? { keepNext: true } : {}),
  });
}

function headingPara(text, level, opts = {}) {
  return new Paragraph({
    heading: level,
    alignment: opts.alignment || (level === HeadingLevel.HEADING_1 ? AlignmentType.CENTER : AlignmentType.LEFT),
    spacing: opts.spacing || undefined,
    children: [run(text, { size: opts.size, bold: true, font: opts.font })],
    ...(opts.pageBreakBefore ? { pageBreakBefore: true } : {}),
  });
}

function captionPara(text, keepNext) {
  return new Paragraph({
    style: "Caption",
    keepNext: !!keepNext,
    children: [run(text, { size: 21 })],
  });
}

function textLength(runs) {
  let n = 0;
  for (const r of runs) {
    for (const ch of r.text) {
      n += /[㐀-鿿]/.test(ch) ? 2 : 1;
    }
  }
  return n;
}

function columnWidths(block) {
  const n = block.header.length;
  const weights = block.header.map((cell, i) => {
    // Give headers extra weight: a wrapped header such as NDCG@10 is ugly.
    let max = Math.ceil(textLength(cell) * 1.6);
    for (const row of block.rows) max = Math.max(max, textLength(row[i] || []));
    return Math.max(6, Math.min(max, 50));
  });
  const total = weights.reduce((a, b) => a + b, 0) || n;
  let widths = weights.map((w) => Math.round((w / total) * CONTENT_WIDTH));
  // minimum width per column
  const min = 520;
  for (let i = 0; i < widths.length; i++) if (widths[i] < min) widths[i] = min;
  let sum = widths.reduce((a, b) => a + b, 0);
  widths = widths.map((w) => Math.round((w / sum) * CONTENT_WIDTH));
  const diff = CONTENT_WIDTH - widths.reduce((a, b) => a + b, 0);
  widths[widths.length - 1] += diff;
  return widths;
}

const NO_BORDER = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const SINGLE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };

function cellBorders(top, bottom) {
  return {
    top: top ? SINGLE : NO_BORDER,
    bottom: bottom ? SINGLE : NO_BORDER,
    left: NO_BORDER,
    right: NO_BORDER,
  };
}

function cellPara(runs, align) {
  return new Paragraph({
    style: "TableText",
    alignment: align === "right" ? AlignmentType.RIGHT : align === "center" ? AlignmentType.CENTER : AlignmentType.LEFT,
    children: inlineRuns(runs, { size: 21 }),
  });
}

function buildTable(block) {
  const widths = columnWidths(block);
  const rows = [];
  rows.push(new TableRow({
    tableHeader: true,
    cantSplit: true,
    children: block.header.map((cell, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders: cellBorders(true, true),
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      verticalAlign: VerticalAlign.CENTER,
      children: [cellPara(cell, block.align[i])],
    })),
  }));
  block.rows.forEach((row, ri) => {
    const last = ri === block.rows.length - 1;
    rows.push(new TableRow({
      cantSplit: true,
      children: row.map((cell, i) => new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        borders: cellBorders(false, last),
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        verticalAlign: VerticalAlign.CENTER,
        children: [cellPara(cell, block.align[i])],
      })),
    }));
  });
  return new Table({
    rows,
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    borders: {
      top: SINGLE, bottom: SINGLE, left: NO_BORDER, right: NO_BORDER,
      insideHorizontal: NO_BORDER, insideVertical: NO_BORDER,
    },
  });
}

function buildImage(block) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    keepNext: true,
    spacing: { before: 120, after: 60, line: 240, lineRule: LineRuleType.AUTO },
    children: [new ImageRun({
      data: fs.readFileSync(path.resolve(ROOT, block.path)),
      transformation: { width: block.width, height: block.height },
      type: "png",
    })],
  });
}

function buildFormula(id, keepNext = false) {
  const math = FORMULAS[id];
  if (!math) throw new Error(`未知公式编号：${id}`);
  return new Paragraph({
    tabStops: [
      { type: TabStopType.CENTER, position: CONTENT_WIDTH / 2 },
      { type: TabStopType.RIGHT, position: CONTENT_WIDTH },
    ],
    spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 120, after: 120 },
    keepNext,
    children: [
      new TextRun({ text: "\t" }),
      math,
      new TextRun({ text: `\t（${id}）`, font: TNR, size: 24 }),
    ],
  });
}

function buildChapter(ch, isFirst) {
  const children = [];
  if (!isFirst) children.push(new Paragraph({ children: [new PageBreak()] }));
  ch.blocks.forEach((b, idx) => {
    if (b.type === "heading") {
      const level = b.level === 1 ? HeadingLevel.HEADING_1 : b.level === 2 ? HeadingLevel.HEADING_2 : HeadingLevel.HEADING_3;
      children.push(headingPara(b.text, level));
    } else if (b.type === "paragraph") {
      const next = ch.blocks[idx + 1];
      children.push(bodyPara(b.runs, { keepNext: !!(next && next.type === "formula") }));
    } else if (b.type === "caption") {
      const next = ch.blocks[idx + 1];
      children.push(captionPara(b.text, next && next.type === "table"));
    } else if (b.type === "table") {
      children.push(buildTable(b));
    } else if (b.type === "image") {
      children.push(buildImage(b));
    } else if (b.type === "formula") {
      const next = ch.blocks[idx + 1];
      children.push(buildFormula(b.id, !!(next && next.type === "formula")));
    }
  });
  return children;
}

function headerFooter() {
  const header = new Header({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      border: { bottom: { style: BorderStyle.DOUBLE, size: 6, color: "000000", space: 1 } },
      spacing: { before: 0, after: 0, line: 240, lineRule: LineRuleType.AUTO },
      children: [run("河南牧业经济学院本科毕业论文（设计）", { size: 18 })],
    })],
  });
  const footer = new Footer({
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 0, line: 240, lineRule: LineRuleType.AUTO },
      children: [new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 18 })],
    })],
  });
  return { header, footer };
}

function emptyHeaderFooter() {
  return {
    header: new Header({ children: [new Paragraph("")] }),
    footer: new Footer({ children: [new Paragraph("")] }),
  };
}

function coverRun(text, size, font, underline = false) {
  const attrs = { text, font, size };
  if (underline) attrs.underline = { type: UnderlineType.SINGLE };
  return new TextRun(attrs);
}

function displayWidth(text) {
  let n = 0;
  for (const ch of text) n += /[㐀-鿿]/.test(ch) ? 2 : 1;
  return n;
}

function coverInfoLine(label, value) {
  const target = 24;
  const tail = Math.max(2, target - displayWidth(value));
  return new Paragraph({
    spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
    indent: { firstLine: 1800 },
    children: [
      coverRun(label, 30, HEITI),
      coverRun(" ", 30, HEITI),
      coverRun("  ", 32, FANGSONG, true),
      coverRun(value, 32, FANGSONG, true),
      coverRun(" ".repeat(tail), 32, FANGSONG, true),
    ],
  });
}

function cover() {
  const title = DATA.meta.title;
  const splitAt = title.indexOf("播客");
  const split = splitAt > 0 ? splitAt : Math.max(1, title.length - 7);
  const blank = (n) => Array.from({ length: n }, () => new Paragraph({
    spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
    children: [],
  }));
  return [
    new Paragraph({ spacing: { before: 300, after: 0 }, children: [] }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 0, line: 360, lineRule: LineRuleType.AUTO },
      children: [new ImageRun({
        data: fs.readFileSync(COVER_LOGO),
        transformation: { width: 364, height: 64 },
        type: "png",
      })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 0, line: 360, lineRule: LineRuleType.AUTO },
      children: [coverRun("2027届本科毕业论文（设计）", 72, HEITI)],
    }),
    ...blank(2),
    new Paragraph({
      spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
      indent: { firstLine: 1320 },
      children: [
        coverRun("题 目：", 44, HEITI),
        coverRun(" ", 44, FANGSONG, true),
        coverRun(title.slice(0, split), 44, FANGSONG, true),
        coverRun("  ", 44, FANGSONG, true),
      ],
    }),
    new Paragraph({
      spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
      indent: { firstLine: 1920 },
      children: [
        coverRun(title.slice(split), 44, FANGSONG, true),
        coverRun("  ", 44, FANGSONG, true),
      ],
    }),
    ...blank(2),
    coverInfoLine("姓名学号", `${DATA.meta.name}  ${DATA.meta.student_id}`),
    coverInfoLine("专业班级", DATA.meta.major_class),
    coverInfoLine("指导教师", DATA.meta.advisor),
    coverInfoLine("教学单位", DATA.meta.department),
    ...blank(2),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
      children: [coverRun(DATA.meta.date || "二〇二七年五月", 32, HEITI)],
    }),
  ];
}

function statement(title1, title2, paragraphs, signatures) {
  const children = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 }, children: [run(title1, { size: 32, bold: true, font: FANGSONG })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, children: [run(title2, { size: 32, bold: true, font: FANGSONG })] }),
  ];
  for (const text of paragraphs) {
    children.push(new Paragraph({
      spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
      indent: { firstLine: 480 },
      children: [run(text, { size: 24, font: FANGSONG })],
    }));
  }
  children.push(new Paragraph({ spacing: { before: 600, after: 0 }, children: [] }));
  for (const line of signatures) {
    children.push(new Paragraph({
      alignment: AlignmentType.RIGHT,
      spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 },
      children: [run(line, { size: 24, font: FANGSONG })],
    }));
  }
  return children;
}

function abstractSection(zh, en) {
  const children = [];
  children.push(headingPara(zh.heading, HeadingLevel.HEADING_1, { size: 36, spacing: { before: 0, after: 240 } }));
  for (const p of zh.paragraphs) children.push(bodyPara(p));
  const zhKw = [];
  zhKw.push(run("关键词：", { bold: true }));
  zhKw.push(run(zh.keywords.join("；")));
  children.push(new Paragraph({
    style: "Body", indent: { firstLine: 0 }, spacing: { before: 240, after: 0 },
    children: zhKw,
  }));
  children.push(new Paragraph({ children: [new PageBreak()] }));
  children.push(headingPara(en.heading, HeadingLevel.HEADING_1, { size: 36, font: TNR, spacing: { before: 0, after: 240 } }));
  for (const p of en.paragraphs) children.push(bodyPara(p));
  const enKw = [];
  enKw.push(new TextRun({ text: "Key words: ", font: TNR, size: 24, bold: true }));
  enKw.push(new TextRun({ text: en.keywords.join(", "), font: TNR, size: 24 }));
  children.push(new Paragraph({
    style: "Body", indent: { firstLine: 0 }, spacing: { before: 240, after: 0 },
    children: enKw,
  }));
  return children;
}

const TOC_JSON = path.join(__dirname, "toc_entries.json");
const TOC_ENTRIES = fs.existsSync(TOC_JSON) ? JSON.parse(fs.readFileSync(TOC_JSON, "utf8")) : null;

function tocSection() {
  const options = {
    hyperlink: true,
    headingStyleRange: "1-3",
    tabLeader: LeaderType.DOT,
  };
  if (TOC_ENTRIES) {
    options.cachedEntries = TOC_ENTRIES;
    options.beginDirty = false;
  }
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 240, line: 360, lineRule: LineRuleType.AUTO },
      children: [run("目  录", { size: 36, bold: true })],
    }),
    new TableOfContents("目录", options),
  ];
}

function referenceSection(refs) {
  const children = [headingPara("参考文献", HeadingLevel.HEADING_1)];
  for (const ref of refs) {
    children.push(new Paragraph({
      style: "Reference",
      children: [run(`[${ref.n}] ${ref.text}`, { size: 24 })],
    }));
  }
  return children;
}

function acknowledgmentSection(paras) {
  const children = [headingPara("致  谢", HeadingLevel.HEADING_1, { size: 36 })];
  for (const text of paras) children.push(bodyPara([{ text }]));
  return children;
}

const styles = {
  default: {
    document: {
      run: { font: FONT, size: 24 },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO } },
    },
    heading1: {
      run: { font: FONT, size: 30, bold: true, color: "000000" },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120, line: 360, lineRule: LineRuleType.AUTO }, keepNext: true, outlineLevel: 0 },
    },
    heading2: {
      run: { font: FONT, size: 28, bold: true, color: "000000" },
      paragraph: { alignment: AlignmentType.LEFT, spacing: { before: 180, after: 60, line: 360, lineRule: LineRuleType.AUTO }, keepNext: true, outlineLevel: 1 },
    },
    heading3: {
      run: { font: FONT, size: 24, bold: true, color: "000000" },
      paragraph: { alignment: AlignmentType.LEFT, spacing: { before: 120, after: 60, line: 360, lineRule: LineRuleType.AUTO }, keepNext: true, outlineLevel: 2 },
    },
  },
  paragraphStyles: [
    {
      id: "Body", name: "Body", basedOn: "Normal", next: "Body",
      run: { font: FONT, size: 24 },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { firstLine: 480 } },
    },
    {
      id: "Caption", name: "Caption", basedOn: "Normal", next: "Caption",
      run: { font: FONT, size: 21 },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { line: 240, lineRule: LineRuleType.AUTO, before: 60, after: 120 }, indent: { firstLine: 0 } },
    },
    {
      id: "TableText", name: "Table Text", basedOn: "Normal", next: "TableText",
      run: { font: FONT, size: 21 },
      paragraph: { spacing: { line: 240, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { firstLine: 0 } },
    },
    {
      id: "TOC1", name: "TOC 1", basedOn: "Normal",
      run: { font: FONT, size: 28, bold: true },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { left: 0 } },
    },
    {
      id: "TOC2", name: "TOC 2", basedOn: "Normal",
      run: { font: FONT, size: 28 },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { left: 480 } },
    },
    {
      id: "TOC3", name: "TOC 3", basedOn: "Normal",
      run: { font: FONT, size: 28 },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { left: 960 } },
    },
    {
      id: "Reference", name: "Reference", basedOn: "Normal", next: "Reference",
      run: { font: FONT, size: 24 },
      paragraph: { spacing: { line: 360, lineRule: LineRuleType.AUTO, before: 0, after: 0 }, indent: { left: 480, hanging: 480 } },
    },
  ],
};

const empty = emptyHeaderFooter();
const hf = headerFooter();
const bodyChildren = [];
DATA.chapters.forEach((ch, i) => bodyChildren.push(...buildChapter(ch, i === 0)));
bodyChildren.push(new Paragraph({ children: [new PageBreak()] }));
bodyChildren.push(...referenceSection(DATA.references));
bodyChildren.push(new Paragraph({ children: [new PageBreak()] }));
bodyChildren.push(...acknowledgmentSection(DATA.acknowledgment));

const doc = new Document({
  styles,
  sections: [
    {
      properties: { page: PAGE },
      headers: { default: empty.header }, footers: { default: empty.footer },
      children: cover(),
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: PAGE },
      headers: { default: empty.header }, footers: { default: empty.footer },
      children: statement(
        "河南牧业经济学院", "毕业论文（设计）版权使用授权书",
        ["本人完全了解河南牧业经济学院关于收集、保存和使用学位毕业论文（设计）的规定，同意如下各项内容：按照学校要求提交毕业论文（设计）的印刷本和电子版本；学校有权保存毕业论文（设计）的印刷本和电子版，并采用影印、缩印、扫描、数字化或其它手段保存毕业论文（设计）；学校有权提供目录检索以及提供本毕业论文（设计）全文或者部分的阅览服务；学校有权按有关规定向国家有关部门或者机构送交毕业论文（设计）的复印件和电子版；在不以赢利为目的的前提下，学校可以适当复制毕业论文（设计）的部分或全部内容用于学术活动。"],
        ["毕业论文（设计）作者签名：", "年  月  日"],
      ),
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: PAGE },
      headers: { default: empty.header }, footers: { default: empty.footer },
      children: statement(
        "河南牧业经济学院", "毕业论文（设计）原创性声明",
        ["本人郑重声明：所呈交的毕业论文（设计），是本人在指导教师指导下，进行研究工作所取得的成果。除文中已经注明引用的内容外，本毕业论文（设计）的研究成果不包含任何他人创作的、已公开发表或者没有公开发表的作品的内容。对本论文（设计）所涉及的研究工作做出贡献的其他个人和集体，均已在文中以明确方式标明。本学位毕业论文（设计）原创性声明的法律责任由本人承担。"],
        ["毕业论文（设计）作者签名：", "年  月  日", "指导教师签名：", "年  月  日"],
      ),
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: PAGE },
      headers: { default: empty.header }, footers: { default: empty.footer },
      children: tocSection(),
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: { ...PAGE, pageNumbers: { start: 1 } } },
      headers: { default: hf.header }, footers: { default: hf.footer },
      children: abstractSection(DATA.abstract_zh, DATA.abstract_en),
    },
    {
      properties: { type: SectionType.NEXT_PAGE, page: PAGE },
      headers: { default: hf.header }, footers: { default: hf.footer },
      children: bodyChildren,
    },
  ],
});

const out = path.join(ROOT, "thesis", "毕业论文_合稿.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log("wrote", out, buf.length, "bytes");
});
