// 用法：node build_clean_docx.js 整理稿.txt 輸出.docx [原始逐字稿.txt]
// 整理稿每行一個段落，格式：
//   T|標題                    文件標題
//   N|受訪者：…｜錄音長度：…   標題下的灰色資訊行；也可用於〔錄音中斷…〕這類標記
//   H|一、主題名稱             段落標題
//   S|講者|HH:MM:SS|內容       一段發言（講者：受訪者／訪談者／老師）
//   C|內容                     同一講者的接續段落（不重複標講者與時間）
// 若給了原始逐字稿，會檢查每個時間碼都是原稿某一段的開始時間（避免自創時間碼）。
const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, HeadingLevel } = require('docx');

const [src, out, raw] = process.argv.slice(2);
if (!src || !out) { console.error('用法：node build_clean_docx.js 整理稿.txt 輸出.docx [原始逐字稿.txt]'); process.exit(2); }

const F = 'Microsoft JhengHei';
const font = { ascii: F, eastAsia: F, hAnsi: F, cs: F };
const colors = { '受訪者': '1F4E79', '訪談者': '7B3F00', '老師': '7B3F00', '研究生': '375623' };
const lines = fs.readFileSync(src, 'utf8').split('\n').map(l => l.replace(/\r$/, '')).filter(l => l.trim());

let starts = null;
if (raw) {
  starts = new Set();
  for (const m of fs.readFileSync(raw, 'utf8').matchAll(/\[(\d{2}:\d{2}:\d{2})(?:\s*-\s*\d{2}:\d{2}:\d{2})?\]/g)) starts.add(m[1]);
}

const errors = [], warnings = [];
const body = { indent: { left: 360 }, spacing: { after: 80, line: 340 } };
const kids = [];
let speakers = 0, titles = 0;
lines.forEach((l, i) => {
  const n = i + 1;
  const bar = l.indexOf('|');
  const t = bar < 0 ? '' : l.slice(0, bar);
  const rest = bar < 0 ? '' : l.slice(bar + 1);
  if (t === 'T') { titles++; kids.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(rest)] })); }
  else if (t === 'N') kids.push(new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: rest, size: 20, color: '595959' })] }));
  else if (t === 'H') kids.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(rest)] }));
  else if (t === 'C') kids.push(new Paragraph({ ...body, children: [new TextRun(rest)] }));
  else if (t === 'S') {
    const p = rest.split('|');
    const who = p[0], ts = p[1], txt = p.slice(2).join('|');
    if (!who || !/^\d{2}:\d{2}:\d{2}$/.test(ts || '') || !txt.trim()) { errors.push(`第 ${n} 行格式錯誤：${l.slice(0, 60)}`); return; }
    if (!colors[who]) warnings.push(`第 ${n} 行講者「${who}」不是受訪者／訪談者／老師`);
    if (starts && !starts.has(ts)) warnings.push(`第 ${n} 行時間碼 ${ts} 不是原稿任何一段的開始時間`);
    speakers++;
    kids.push(new Paragraph({ keepNext: true, spacing: { before: 160, after: 40 }, children: [
      new TextRun({ text: who, bold: true, color: colors[who] || '000000' }),
      new TextRun({ text: '　[' + ts + ']', size: 18, color: '808080' })] }));
    kids.push(new Paragraph({ ...body, children: [new TextRun(txt)] }));
  } else errors.push(`第 ${n} 行開頭不是 T|N|H|S|C：${l.slice(0, 60)}`);
});
if (titles !== 1) errors.push(`需要剛好一行 T|標題（目前 ${titles} 行）`);
if (!speakers) errors.push('沒有任何 S| 發言');
warnings.forEach(w => console.warn('警告：' + w));
if (errors.length) { errors.forEach(e => console.error('錯誤：' + e)); process.exit(1); }

const doc = new Document({
  styles: { default: { document: { run: { font, size: 22 } },
    title: { run: { font, size: 36, bold: true }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
    heading1: { run: { font, size: 28, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 360, after: 120 }, keepNext: true } } } },
  sections: [{ properties: { page: { margin: { top: 1200, bottom: 1200, left: 1300, right: 1300 } } }, children: kids }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log(`完成：${out}（${speakers} 段發言，${warnings.length} 個警告）`); });
