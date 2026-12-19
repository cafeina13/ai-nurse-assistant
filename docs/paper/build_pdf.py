"""Builds paper.pdf straight from paper.md, in the layout of the course template (IEEE style).

    python docs/paper/build_pdf.py

Same source and parser as build.py (which writes the Word file); the layout values come from the
template: US Letter, 0.65 in side and 0.7 in top/bottom margins, two columns 0.2 in apart, Times
New Roman 10 pt body (line 1.05, first-line indent 0.14 in, justified), small-caps Roman-numeral
headings, italic lettered subheadings, 9 pt bold abstract, 8 pt tables and references.
Needs reportlab and the Windows Times New Roman fonts.
"""

import argparse
import re
from itertools import groupby
from pathlib import Path

from reportlab.lib.colors import black, yellow
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.flowables import ImageAndFlowables

from build import FIGURES, INLINE, NOTE, parse, png_size, roman, spans

HERE = Path(__file__).resolve().parent
FONTS = Path("C:/Windows/Fonts")
for name, file in (("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"),
                   ("TNR-BI", "timesbi.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")

PAGE_W, PAGE_H = letter
SIDE, TOPBOT, GAP = 0.65 * inch, 0.7 * inch, 0.2 * inch
COL_W = (PAGE_W - 2 * SIDE - GAP) / 2

BODY = ParagraphStyle("Text", fontName="TNR", fontSize=10, leading=12, alignment=TA_JUSTIFY,
                      firstLineIndent=10.1)
ABSTRACT = ParagraphStyle("Abstract", parent=BODY, fontName="TNR-B", fontSize=9, leading=10.6)
H1 = ParagraphStyle("H1", parent=BODY, alignment=TA_CENTER, firstLineIndent=0, spaceBefore=12,
                    spaceAfter=4)
H2 = ParagraphStyle("H2", parent=BODY, fontName="TNR-I", alignment=TA_LEFT, firstLineIndent=0,
                    spaceBefore=6, spaceAfter=3)
# A heading moves to the next column only when fewer than three text lines would follow it.
# (keepWithNext would tie it to the whole next paragraph and leave half-empty columns.)
HEADING_ROOM = 70
CAPTION = ParagraphStyle("Caption", parent=BODY, fontSize=8, leading=9.5, alignment=TA_CENTER,
                         firstLineIndent=0)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8, leading=9.2, alignment=TA_LEFT, firstLineIndent=0)
CELL_C = ParagraphStyle("CellC", parent=CELL, alignment=TA_CENTER)
REF = ParagraphStyle("Ref", parent=BODY, fontSize=8, leading=9.4, firstLineIndent=0, leftIndent=19,
                     bulletIndent=0, bulletFontName="TNR", bulletFontSize=8)
TITLE = ParagraphStyle("Title", parent=BODY, fontSize=24, leading=28, alignment=TA_CENTER,
                       firstLineIndent=0)
AUTHORS = ParagraphStyle("Authors", parent=TITLE, fontSize=11, leading=13)


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def markup(text: str) -> str:
    """paper.md inline syntax to reportlab markup: **bold**, *italic*, highlighted [Notes]."""
    text = text.replace("\\*", "\x00")
    out = []
    for part in INLINE.split(text):
        if not part:
            continue
        tag = None
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, tag = part[2:-2], "b"
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, tag = part[1:-1], "i"
        pieces = []
        for piece in NOTE.split(part):
            if piece:
                piece = esc(piece.replace("\x00", "*"))
                pieces.append(f'<span backColor="yellow">{piece}</span>' if NOTE.fullmatch(piece) else piece)
        joined = "".join(pieces)
        out.append(f"<{tag}>{joined}</{tag}>" if tag else joined)
    return "".join(out)


def small_caps(text: str, size: float) -> str:
    """Small capitals as Word draws them: capitals and digits at full size, lowercase letters as
    capitals at 80%."""
    out = []
    for small, chunk in ((k, "".join(g)) for k, g in groupby(text, str.islower)):
        out.append(f'<font size="{size * 0.8:.1f}">{esc(chunk.upper())}</font>' if small else esc(chunk))
    return "".join(out)


class DropCap(Flowable):
    """The first letter of the Introduction, two lines high (as in the template)."""

    def __init__(self, letter: str):
        super().__init__()
        self.letter, self.size = letter, 27
        self.width = pdfmetrics.stringWidth(letter, "TNR", self.size) + 2
        self.height = 21  # two text lines (leading 12) sit beside it, as in the template

    def _restrictSize(self, avail_w, avail_h):  # what ImageAndFlowables asks of an image
        return self.width, self.height

    def draw(self):
        self.canv.setFont("TNR", self.size)
        self.canv.drawString(0, 1.5, self.letter)


def figure_flowable(name: str, caption: str, number: int) -> Flowable:
    w, h = png_size(FIGURES / name)
    width = COL_W * 0.97
    image = Image(str(FIGURES / name), width=width, height=width * h / w)
    text = Paragraph(f"Fig. {number}. {markup(caption)}", ParagraphStyle("Fig", parent=CAPTION, alignment=TA_JUSTIFY))
    return TableBlock([Spacer(1, 4), image, Spacer(1, 4), text, Spacer(1, 10)])


def table_flowable(caption: str, number: int, rows: list[list[str]], aligns: list[str], note: str = "") -> Flowable:
    cells = [[Paragraph(markup(c), CELL if j == 0 or aligns[j] == "left" else CELL_C)
              for j, c in enumerate(r)] for r in rows]
    # Widths by content: every column at least its longest word, the rest by text length.
    plain = [[re.sub(r"\*", "", c) for c in r] for r in rows if not spans(r)]
    word = [max(pdfmetrics.stringWidth(w, "TNR-B", 8) for r in plain for w in (r[j].split() or [""]))
            + 8 for j in range(len(rows[0]))]
    full = [max(pdfmetrics.stringWidth(r[j], "TNR", 8) for r in plain) + 8 for j in range(len(rows[0]))]
    spare = COL_W - sum(word)
    widths = ([w + spare * f / sum(full) for w, f in zip(word, full)] if spare > 0
              else [COL_W * w / sum(word) for w in word])
    t = Table(cells, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.5, black, None, None, None, 2, 1.2),  # double rule on top
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, black), ("LINEBELOW", (0, -1), (-1, -1), 0.75, black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 0.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        *(("SPAN", (0, k), (-1, k)) for k, r in enumerate(rows) if spans(r)),
    ]))
    head = [Paragraph(small_caps(f"Table {roman(number)}", 8), CAPTION),
            Paragraph(small_caps(re.sub(r"\*", "", caption), 8), CAPTION), Spacer(1, 2)]
    foot = [Spacer(1, 2), Paragraph(markup(note), CELL)] if note else []
    return TableBlock(head + [t] + foot + [Spacer(1, 8)])


class TableBlock(KeepTogether):
    """A table with its caption. If it does not fit in what is left of a column, it floats to
    the top of the next column and the text goes on filling this one (as in IEEE papers)."""

    def height(self, canv, width: float) -> float:
        total = 0.0
        for f in self._content:
            f.canv = canv
            total += f.wrap(width, 10_000)[1] + f.getSpaceBefore() + f.getSpaceAfter()
        return total


class FloatDocTemplate(BaseDocTemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._floats: list[TableBlock] = []

    def handle_flowable(self, flowables):
        frame = getattr(self, "frame", None)
        if frame is not None and frame._atTop and self._floats:
            flowables[0:0], self._floats = self._floats, []  # held tables open the new column
        f = flowables[0]
        if (isinstance(f, TableBlock) and frame is not None and not frame._atTop
                and len(flowables) > 1 and (self._floats or f.height(self.canv, frame._width)
                                            > frame._y - frame._y1 - frame._bottomPadding)):
            self._floats.append(flowables.pop(0))  # keep order: later tables wait behind it
            return
        super().handle_flowable(flowables)


def story(meta: dict, lines: list[str]) -> list[Flowable]:
    out = [Paragraph(f"<i>Abstract</i>—{markup(meta['abstract'])}", ABSTRACT), Spacer(1, 8),
           Paragraph(f"<i>Index Terms</i>—{markup(meta['index_terms'])}", ABSTRACT), Spacer(1, 6)]
    sections = subsections = tables = figures = 0
    in_refs, drop_done, i = False, False, 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("## "):
            title = line[3:]
            in_refs = title == "References"
            if title in ("References", "Acknowledgment", "Appendix"):
                out += [CondPageBreak(HEADING_ROOM), Paragraph(small_caps(title, 10), H1)]
            else:
                sections += 1
                subsections = 0
                out += [CondPageBreak(HEADING_ROOM),
                        Paragraph(f"{roman(sections)}. " + small_caps(title, 10), H1)]
        elif line.startswith("### "):
            subsections += 1
            out += [CondPageBreak(HEADING_ROOM - 15),
                    Paragraph(f"{chr(64 + subsections)}. {markup(line[4:])}", H2)]
        elif line.startswith("Table: "):
            caption, rows, aligns = line[7:], [], []
            i += 1
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c) for c in cells):
                    aligns = ["center" if c.endswith(":") else "left" for c in cells]
                else:
                    rows.append(cells)
                i += 1
            tables += 1
            note = lines[i][6:].strip() if i < len(lines) and lines[i].startswith("Note: ") else ""
            i += bool(note)
            out.append(table_flowable(caption, tables, rows, aligns or ["left"] * len(rows[0]), note))
            continue
        elif line.startswith("Figure: "):
            figures += 1
            name, caption = (p.strip() for p in line[8:].split("|", 1))
            out.append(figure_flowable(name, caption, figures))
        elif in_refs and re.match(r"\d+\. ", line):
            n, ref = line.split(". ", 1)
            style = REF if "http" not in ref else ParagraphStyle("RefL", parent=REF, alignment=TA_LEFT)
            out.append(Paragraph(markup(ref), style, bulletText=f"[{n}]"))
        elif sections == 1 and not drop_done:
            text = markup(line)
            first = re.match(r"[A-Za-zÇĞİÖŞÜçğıöşü]", line)
            letter, rest = line[0], markup(line[1:])
            # The template sets the rest of the first word in capitals: "N a hospital ward".
            m = re.match(r"(\w*)(.*)", rest, re.S)
            body = Paragraph(small_caps(m.group(1), 10) + m.group(2),
                             ParagraphStyle("First", parent=BODY, firstLineIndent=0))
            out.append(ImageAndFlowables(DropCap(letter.upper()), [body], imageSide="left",
                                         imageRightPadding=1, imageBottomPadding=0) if first else Paragraph(text, BODY))
            drop_done = True
        else:
            out.append(Paragraph(markup(line), BODY))
        i += 1
    return out


def build(source: Path, out: Path) -> None:
    meta, lines = parse(source.read_text(encoding="utf-8"))
    title = Paragraph(esc(meta["title"]), TITLE)
    authors = Paragraph(markup(meta["authors"]), AUTHORS)
    full_w = PAGE_W - 2 * SIDE
    head_h = title.wrap(full_w * 0.86, PAGE_H)[1] + 14 + authors.wrap(full_w, PAGE_H)[1] + 22

    def page_number(canv, doc):
        canv.setFont("TNR", 10)
        canv.drawRightString(PAGE_W - SIDE, PAGE_H - 0.42 * inch, str(doc.page))

    def first_page(canv, doc):
        page_number(canv, doc)
        y = PAGE_H - TOPBOT - 6
        w, h = title.wrap(full_w * 0.86, PAGE_H)
        title.drawOn(canv, SIDE + (full_w - w) / 2, y - h)
        y -= h + 14
        w, h = authors.wrap(full_w, PAGE_H)
        authors.drawOn(canv, SIDE, y - h)

    col_h = PAGE_H - 2 * TOPBOT
    first = [Frame(SIDE + k * (COL_W + GAP), TOPBOT, COL_W, col_h - head_h, id=f"f{k}",
                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0) for k in (0, 1)]
    later = [Frame(SIDE + k * (COL_W + GAP), TOPBOT, COL_W, col_h, id=f"l{k}",
                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0) for k in (0, 1)]
    doc = FloatDocTemplate(str(out), pagesize=letter, title=meta["title"], author=meta["authors"],
                          leftMargin=SIDE, rightMargin=SIDE, topMargin=TOPBOT, bottomMargin=TOPBOT)
    doc.addPageTemplates([PageTemplate("first", first, onPage=first_page, autoNextPageTemplate="later"),
                          PageTemplate("later", later, onPage=page_number)])
    doc.build(story(meta, lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=HERE / "paper.md")
    parser.add_argument("--out", type=Path, default=HERE / "paper.pdf")
    args = parser.parse_args()
    build(args.source, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
