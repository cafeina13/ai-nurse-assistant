"""Builds paper.docx from paper.md in the course's journal template (IEEE style, two columns).

    python docs/paper/build.py --template "<the professor's template .docx>"

The template is not in the repo. Its title block, numbered headings (styles Balk1/Balk2, the
template's Turkish names for Heading 1/2), drop cap, table, table-title and reference styles are
reused; its sample body text is dropped.

paper.md: "key: value" lines (title, authors, header, abstract, index_terms), a "---" line, then
"## " sections, "### " subsections, paragraphs, "Table: caption" followed by a pipe table (a row
with only its first cell filled spans the table; a "Note: ..." line right after it is set under the
table), "Figure: file.png | caption" with files from figures/, and numbered references under "## References". Inline **bold** and *italic*; bracketed notes
such as [Verify ...] are highlighted so they are not forgotten.
"""

import argparse
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
TABLE_WIDTH = 5040  # one column, in twentieths of a point (3.5 in)
FIGURES = HERE / "figures"
EMU = 914400  # per inch
NOTE = re.compile(r"(\[(?!\d)(?!Online\])[A-Z][^\]]{2,}\])")  # "[Online]" in references is not a note
INLINE = re.compile(r"(\*\*.+?\*\*|\*.+?\*)")


def roman(n: int) -> str:
    out = ""
    for value, sym in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            out, n = out + sym, n - value
    return out


def run(text: str, *, bold=False, italic=False, small_caps=False, size=None, highlight=False) -> str:
    props = "".join([
        "<w:b/>" if bold else "", "<w:i/><w:iCs/>" if italic else "",
        "<w:smallCaps/>" if small_caps else "",
        f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else "",
        '<w:highlight w:val="yellow"/>' if highlight else "",
    ])
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def runs(text: str, size=None, **base) -> str:
    """Inline markup to runs: **bold**, *italic*, highlighted [Notes]."""
    out = []
    text = text.replace("\\*", "\x00")  # an escaped asterisk is a literal "*", e.g. "*SEM"
    for part in INLINE.split(text):
        if not part:
            continue
        style = dict(base)
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, style["bold"] = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, style["italic"] = part[1:-1], True
        for piece in NOTE.split(part):
            if piece:
                out.append(run(piece.replace("\x00", "*"), size=size,
                               highlight=bool(NOTE.fullmatch(piece)), **style))
    return "".join(out)


def para(style: str, content: str, extra_ppr: str = "") -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra_ppr}</w:pPr>{content}</w:p>'


def drop_cap(text: str) -> str:
    """The template opens the Introduction with a two-line drop cap and small capitals."""
    first, rest = text.split(" ", 1)
    cap = para("Text", run(first[0], size=56),
               '<w:keepNext/><w:framePr w:dropCap="drop" w:lines="2" w:wrap="auto" w:vAnchor="text" '
               'w:hAnchor="text"/><w:spacing w:line="480" w:lineRule="exact"/><w:ind w:firstLine="0"/>')
    body = para("Text", run(first[1:].upper(), small_caps=True) + runs(" " + rest), '<w:ind w:firstLine="0"/>')
    return cap + body


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[16:24]  # width and height sit at a fixed place in a PNG
    return int.from_bytes(head[:4], "big"), int.from_bytes(head[4:], "big")


def figure(name: str, caption: str, number: int) -> str:
    w, h = png_size(FIGURES / name)
    cx = int(3.4 * EMU)
    cy = round(cx * h / w)
    alt = escape(re.sub(r"\*", "", caption), {'"': "&quot;"})
    drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
               f'<wp:docPr id="{100 + number}" name="Figure {number}" descr="{alt}"/>'
               '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
               '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               f'<pic:nvPicPr><pic:cNvPr id="{100 + number}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="rIdFig{number}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
               '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
               '</wp:inline></w:drawing></w:r>')
    return (para("Text", drawing, '<w:keepNext/><w:spacing w:before="120"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>')
            + para("FigureCaption", run(f"Fig. {number}. ") + runs(caption), '<w:spacing w:after="160"/>'))


def cell(text: str, width: int, align: str, header: bool, keep: bool = False, span: int = 1) -> str:
    borders = ('<w:top w:val="double" w:sz="6" w:space="0" w:color="auto"/><w:left w:val="nil"/>'
               '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="auto"/><w:right w:val="nil"/>'
               if header else '<w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>')
    return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>'
            f'{f'<w:gridSpan w:val="{span}"/>' if span > 1 else ""}<w:tcBorders>{borders}</w:tcBorders>'
            f'<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:jc w:val="{align}"/></w:pPr>'
            f'{runs(text, size=16)}</w:p></w:tc>')


def spans(row: list[str]) -> bool:
    """A group heading inside a table: only its first cell is filled."""
    return len(row) > 1 and bool(row[0]) and not any(row[1:])


def table(caption: str, number: int, rows: list[list[str]], aligns: list[str], note: str = "") -> str:
    plain = [[re.sub(r"\*", "", c) for c in r] for r in rows if not spans(r)]
    longest = [max(len(r[i]) for r in plain) + 2 for i in range(len(rows[0]))]
    # Every column is at least as wide as its longest word (8 pt: about 95 twips a character),
    # so "5,600" or "Setting" never breaks; the rest is shared by content length.
    floor = [max(len(w) for r in plain for w in r[i].split() or [""]) * 95 + 200 for i in range(len(rows[0]))]
    spare = TABLE_WIDTH - sum(floor)
    widths = ([f + round(spare * n / sum(longest)) for f, n in zip(floor, longest)] if spare > 0
              else [round(TABLE_WIDTH * f / sum(floor)) for f in floor])
    widths[0] += TABLE_WIDTH - sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    body = "".join(
        '<w:tr><w:trPr><w:cantSplit/></w:trPr>'  # a table stays together with its header
        + (cell(r[0], TABLE_WIDTH, "left", False, keep=True, span=len(r)) if spans(r) else
           "".join(cell(t, w, a, i == 0, keep=i < min(len(rows) - 1, 20)) for t, w, a in zip(r, widths, aligns)))
        + "</w:tr>" for i, r in enumerate(rows))
    tbl = (f'<w:tbl><w:tblPr><w:tblW w:w="{TABLE_WIDTH}" w:type="dxa"/><w:jc w:val="center"/>'
           '<w:tblBorders><w:top w:val="single" w:sz="12" w:space="0" w:color="808080"/>'
           '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="808080"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblLook w:val="0000" w:firstRow="0" w:lastRow="0" '
           'w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0"/></w:tblPr>'
           f"<w:tblGrid>{grid}</w:tblGrid>{body}</w:tbl>")
    return (para("TableTitle", run(f"TABLE {roman(number)}"), "<w:keepNext/>")
            + para("TableTitle", runs(caption), "<w:keepNext/>") + tbl
            + para("Text", runs(note, size=16), '<w:spacing w:before="40" w:after="160"/><w:ind w:firstLine="0"/>'))


def parse(md: str) -> tuple[dict, list[str]]:
    head, body = md.split("\n---\n", 1)
    meta = dict(line.split(": ", 1) for line in head.strip().splitlines())
    return meta, body.strip().splitlines()


def build_body(lines: list[str]) -> str:
    out, tables, figures, i = [], 0, 0, 0
    first_section, drop_done, in_refs = True, False, False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("## "):
            title = line[3:]
            in_refs = title == "References"
            if title in ("References", "Appendix"):
                out.append(para("ReferenceHead", run(title)))
            elif title == "Acknowledgment":
                out.append(para("Style1", run(title)))
            else:
                out.append(para("Balk1", run(title)))
                first_section = title == "Introduction" and not drop_done
        elif line.startswith("### "):
            out.append(para("Balk2", run(line[4:])))
        elif line.startswith("Table: "):
            caption, rows, aligns = line[7:], [], []
            i += 1
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c) for c in cells):
                    aligns = ["right" if c.endswith(":") else "left" for c in cells]
                else:
                    rows.append(cells)
                i += 1
            tables += 1
            aligns = aligns or ["left"] * len(rows[0])
            note = lines[i][6:].strip() if i < len(lines) and lines[i].startswith("Note: ") else ""
            i += bool(note)
            out.append(table(caption, tables, rows, ["left"] + ["center" if a == "right" else a for a in aligns[1:]],
                             note))
            continue
        elif line.startswith("Figure: "):
            figures += 1
            name, caption = (p.strip() for p in line[8:].split("|", 1))
            out.append(figure(name, caption, figures))
        elif in_refs and re.match(r"\d+\. ", line):
            ref = line.split(". ", 1)[1]  # a long URL stretches a justified line: align those left
            out.append(para("References", runs(ref), '<w:jc w:val="left"/>' if "http" in ref else ""))
        elif first_section and not drop_done:
            out.append(drop_cap(line))
            drop_done = True
        else:
            out.append(para("Text", runs(line)))
        i += 1
    return "".join(out)


def front(meta: dict, template_paras: list[str]) -> str:
    """Title block: the template's own paragraphs, new words."""
    def ppr(p: str) -> str:
        m = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S)
        return m.group(0) if m else ""
    title = f'<w:p>{ppr(template_paras[0])}{run(meta["title"])}</w:p>'
    footnote_anchor = template_paras[1]
    authors = f'<w:p>{ppr(template_paras[2])}{runs(meta["authors"])}</w:p>'
    abstract = f'<w:p>{ppr(template_paras[3])}{run("Abstract", italic=True)}{run("—")}{runs(meta["abstract"])}</w:p>'
    blank = "<w:p/>"
    index = f'<w:p>{ppr(template_paras[5])}{run("Index Terms", italic=True)}{run("—")}{runs(meta["index_terms"])}</w:p>'
    return title + footnote_anchor + authors + abstract + blank + index + blank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=HERE / "paper.md")
    parser.add_argument("--out", type=Path, default=HERE / "paper.docx")
    args = parser.parse_args()

    meta, lines = parse(args.source.read_text(encoding="utf-8"))
    with zipfile.ZipFile(args.template) as z:
        parts = {name: z.read(name) for name in z.namelist() if not name.endswith("/")}

    doc = parts["word/document.xml"].decode("utf-8")
    start = doc.index("<w:body>") + len("<w:body>")
    sect = doc[doc.rindex("<w:sectPr"):doc.index("</w:body>")]
    template_paras = re.findall(r"<w:p[ >].*?</w:p>", doc[start:], re.S)[:7]
    parts["word/document.xml"] = (doc[:start] + front(meta, template_paras) + build_body(lines)
                                  + sect + doc[doc.index("</w:body>"):]).encode("utf-8")

    # Figures: the pictures and their relationships, numbered as build_body numbers them.
    rels = parts["word/_rels/document.xml.rels"].decode("utf-8")
    names = [line[8:].split("|", 1)[0].strip() for line in lines if line.startswith("Figure: ")]
    for n, name in enumerate(names, 1):
        parts[f"word/media/figure{n}.png"] = (FIGURES / name).read_bytes()
        rels = rels.replace("</Relationships>", f'<Relationship Id="rIdFig{n}" Type="http://schemas.openxmlformats.org/'
                            f'officeDocument/2006/relationships/image" Target="media/figure{n}.png"/></Relationships>')
    parts["word/_rels/document.xml.rels"] = rels.encode("utf-8")

    # First-page header: the journal line becomes ours.
    header = parts["word/header2.xml"].decode("utf-8")
    texts = list(re.finditer(r"(<w:t(?: [^>]*)?>)([^<]*)(</w:t>)", header))
    for k, m in reversed(list(enumerate(texts))):
        new = escape(meta.get("header", "")) if k == 0 else ""
        header = header[:m.start(2)] + new + header[m.end(2):]
    parts["word/header2.xml"] = header.encode("utf-8")

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
