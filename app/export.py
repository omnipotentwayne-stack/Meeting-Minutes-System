"""匯出：TXT / SRT / Markdown / Word。"""
from __future__ import annotations

import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

from .pipeline import Transcript, fmt_ts


def to_txt(tr: Transcript) -> str:
    return "\n\n".join(f"[{fmt_ts(u.start)} - {fmt_ts(u.end)}] {u.speaker}\n{u.text}"
                       for u in tr.utterances) + "\n"


def to_srt(tr: Transcript) -> str:
    out = []
    for i, u in enumerate(tr.utterances, 1):
        out.append(f"{i}\n{fmt_ts(u.start, True)} --> {fmt_ts(u.end, True)}\n{u.speaker}：{u.text}\n")
    return "\n".join(out)


def transcript_md(tr: Transcript, title: str) -> str:
    body = "\n\n".join(f"**{u.speaker}**　`{fmt_ts(u.start)}`\n\n{u.text}" for u in tr.utterances)
    return f"# {title} 逐字稿\n\n{body}\n"


def _new_doc() -> Document:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "微軟正黑體"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "微軟正黑體")
    for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        s = doc.styles[name]
        s.font.name = "微軟正黑體"
        s.element.rPr.rFonts.set(qn("w:eastAsia"), "微軟正黑體")
        s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return doc


def _add_runs(par, text: str):
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            r = par.add_run(part.replace("`", ""))
            r.bold = i % 2 == 1


def md_to_docx(md: str, path: str):
    doc = _new_doc()
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                t = doc.add_table(rows=len(rows), cols=ncol)
                t.style = "Light Grid Accent 1"
                for r, row in enumerate(rows):
                    for c in range(ncol):
                        cell = t.cell(r, c)
                        cell.text = ""
                        _add_runs(cell.paragraphs[0], row[c] if c < len(row) else "")
                        if r == 0:
                            for run in cell.paragraphs[0].runs:
                                run.bold = True
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            level = len(m.group(1))
            h = doc.add_heading(m.group(2).replace("**", ""), level=min(level, 3))
            if level == 1:
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"^\s*[-*]\s+", ln):
            _add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*]\s+", "", ln))
        elif re.match(r"^\s*\d+[.、]\s*", ln):
            _add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+[.、]\s*", "", ln))
        elif ln.strip():
            _add_runs(doc.add_paragraph(), ln)
        i += 1
    doc.save(path)


def transcript_docx(tr: Transcript, title: str, path: str):
    doc = _new_doc()
    h = doc.add_heading(f"{title} 逐字稿", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for u in tr.utterances:
        p = doc.add_paragraph()
        r = p.add_run(f"{u.speaker}　")
        r.bold = True
        r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        r2 = p.add_run(f"[{fmt_ts(u.start)}]")
        r2.font.size = Pt(9)
        r2.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
        doc.add_paragraph(u.text)
    doc.save(path)
