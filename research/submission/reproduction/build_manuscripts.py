"""Build journal Word documents and equivalent editable LaTeX from reviewed sources."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from build_figures import CAPTIONS
from verify_evidence import HERE

AUTHORS = "Rajguru Chiwate, Sanket Deka, Shaunak Rane, Yash Pandit, and Pranav More"
AFFILIATION = "School of AI & Future Technologies, Universal Ai University, Karjat, Maharashtra, India"
CORRESPONDENCE = "Correspondence: Rajguru Chiwate, rajguru.chiwate@universalai.in"
WORKS = ("manuscript/BEYOND_AVERAGE_PRECISION", "supplement/TECHNICAL_SUPPLEMENT")
RECIPES = {
    "selection": (
        ("max lex (", ("∑", "i"), ("z", "i"), ", ", ("∑", "i"), ("s", "i"), ("z", "i"),
         ")     subject to     ", ("∑", "i"), ("z", "i"), " ≤ K,     ", ("z", "i"), " + ",
         ("z", "j"), " ≤ 1 if |", ("x", "i"), " − ", ("x", "j"), "| ≤ d"),
        r"\operatorname{lexmax}\left(\sum_i z_i,\sum_i s_i z_i\right)"
        r"\quad\mathrm{s.t.}\quad\sum_i z_i\le K,\quad z_i+z_j\le1\ \mathrm{if}\ |x_i-x_j|\le d",
    ),
    "matching": (
        ("max lex (", ("∑", "(r,t)∈E"), ("m", "rt"), ", −", ("∑", "(r,t)∈E"), "|r − t|",
         ("m", "rt"), ")     with degree ≤ 1 at each referral and target"),
        r"\operatorname{lexmax}\left(\sum_{(r,t)\in E}m_{rt},-\sum_{(r,t)\in E}|r-t|m_{rt}\right)"
        r"\quad\text{with degree }\le1\text{ at each referral and target}",
    ),
}


def reference_lines():
    return (HERE / "references/reference_list.txt").read_text(encoding="utf-8").splitlines()


def validate_source(text):
    """Reject damaged editorial tags and unresolvable numerical citations."""
    references = {int(line.partition(".")[0]) for line in reference_lines()}
    cited = {int(n) for group in re.findall(r"\[([\d, ]+)\]", text) for n in group.split(",")}
    if not cited <= references:
        raise ValueError(f"Unknown numbered references {cited - references}")
    if "@references" in text and cited != references:
        raise ValueError(f"Uncited bibliography references {references - cited}")


def tokens(text):
    validate_source(text)
    for block in re.split(r"\n\s*\n", text.strip()):
        if block.startswith("# "):
            heading, _, subtitle = block[2:].partition("\n")
            yield "title", heading
            if subtitle:
                yield "subtitle", subtitle
        elif block.startswith("## "):
            yield "heading1", block[3:]
        elif block.startswith("### "):
            yield "heading2", block[4:]
        elif block.startswith("@"):
            command, _, argument = block[1:].partition(" ")
            if command not in {"title-page", "equation", "figure", "references", "table"}:
                raise ValueError(f"Unsupported directive {command}")
            yield command, argument
        else:
            yield "paragraph", " ".join(block.splitlines())


def table_data():
    with (HERE / "tables/primary_workload.csv").open(encoding="utf-8", newline="") as stream:
        return [(r["method"], int(r["greedy"]), int(r["exact"])) for r in csv.DictReader(stream)]


def bold_runs(paragraph, text):
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            paragraph.add_run(part).bold = bool(i % 2)


def math_run(text):
    run = OxmlElement("m:r")
    node = OxmlElement("m:t")
    if text != text.strip():
        node.set(qn("xml:space"), "preserve")
    node.text = text
    run.append(node)
    return run


def docx_equation(doc, key):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_together = True
    equation = OxmlElement("m:oMath")
    for token in RECIPES[key][0]:
        if isinstance(token, str):
            equation.append(math_run(token))
        else:
            base, index = token
            element = OxmlElement("m:sSub")
            arg = OxmlElement("m:e")
            arg.append(math_run(base))
            sub = OxmlElement("m:sub")
            sub.append(math_run(index))
            element.extend([arg, sub])
            equation.append(element)
    paragraph._p.append(equation)


def new_document(appendix):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(.78)
    section.left_margin = section.right_margin = Inches(.9)
    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            style.font.name = "Times New Roman"
            style.font.color.rgb = RGBColor.from_string("17232C")
            fonts = style.element.get_or_add_rPr().rFonts
            if fonts is not None:
                for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                    fonts.attrib.pop(qn(f"w:{key}"), None)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11 if appendix else 10.5)
    normal.paragraph_format.line_spacing = 1.13 if appendix else 1.1
    normal.paragraph_format.space_after = Pt(6 if appendix else 5)
    for name, size, before in (("Title", 19, 0), ("Subtitle", 12, 0), ("Heading 1", 14, 11),
                               ("Heading 2", 11, 9), ("Caption", 10, 4)):
        style = doc.styles[name]
        style.font.size = Pt(size)
        style.font.bold = name != "Subtitle"
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = name != "Caption"
        style.paragraph_format.keep_together = True
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)
    timestamp = datetime(2026, 12, 10, tzinfo=timezone.utc)
    doc.core_properties.created = doc.core_properties.modified = timestamp
    doc.core_properties.author = AUTHORS
    doc.core_properties.subject = "Workload-constrained physical railway inspection"
    return doc


def docx_table(doc):
    caption = doc.add_paragraph("Table 1  Recovered opportunities by method and selector (81 per arm).", style="Caption")
    caption.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    table.autofit = False
    for index, width in enumerate((3.9, 1.35, 1.35)):
        table.columns[index].width = Inches(width)
    for row_number, values in enumerate([("Score rule", "Greedy", "Exact additive"), *table_data()]):
        row = table.rows[0] if row_number == 0 else table.add_row()
        rules = row._tr.get_or_add_trPr()
        rules.append(OxmlElement("w:cantSplit"))
        if not row_number:
            rules.append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = table.columns[j].width
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.keep_with_next = row_number <= 1
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            run.bold = not row_number
            if not row_number:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "EBF1F5")
                cell._tc.get_or_add_tcPr().append(fill)


def build_word(text, output, appendix=False, figure_root=HERE / "figures"):
    doc = new_document(appendix)
    count = 0
    for kind, content in tokens(text):
        if kind in {"title", "subtitle"}:
            doc.add_paragraph(content, style=kind.title())
            if kind == "title":
                doc.core_properties.title = content
        elif kind in {"heading1", "heading2"}:
            doc.add_heading(content, level=int(kind[-1]))
        elif kind == "paragraph":
            bold_runs(doc.add_paragraph(), content)
        elif kind == "title-page":
            doc.add_paragraph(AUTHORS).runs[0].bold = True
            doc.add_paragraph(AFFILIATION)
            doc.add_paragraph(CORRESPONDENCE)
        elif kind == "figure":
            count += 1
            label = f"S{count}" if appendix else str(count)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            shape = p.add_run().add_picture(str(figure_root / f"{content}.png"), width=Inches(6.25))
            shape._inline.docPr.set("descr", CAPTIONS[content])
            doc.add_paragraph(f"Fig. {label}  {CAPTIONS[content]}", style="Caption")
        elif kind == "table":
            if content != "primary_workload":
                raise ValueError(f"Unknown Word table {content}")
            docx_table(doc)
        elif kind == "equation":
            docx_equation(doc, content)
        elif kind == "references":
            doc.add_heading("References", level=1)
            for line in reference_lines():
                p = doc.add_paragraph(line)
                p.runs[0].font.size = Pt(10)
                p.paragraph_format.keep_together = True
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.left_indent = Inches(.2)
                p.paragraph_format.first_line_indent = Inches(-.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def escape_tex(text):
    escapes = {
        "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$", "~": r"\textasciitilde{}",
        "≤": r"\(\le\)", "≥": r"\(\ge\)", "τ": r"\(\tau\)", "ᵢ": r"\textsubscript{i}",
        "−": r"\(-\)", "ρ": r"\(\rho\)", "×": r"\(\times\)", "∑": r"\(\sum\)",
        "–": "--", "—": "---", "“": "``", "”": "''", "’": "'",
        "É": r"\'{E}", "é": r"\'{e}", "č": r"\v{c}", "ć": r"\'{c}",
        "ú": r"\'{u}", "ñ": r"\~{n}", "ó": r"\'{o}", "í": r"\'{i}",
    }
    groups = re.split(r"\*\*(.+?)\*\*", text)
    escaped = ["".join(escapes.get(char, char) for char in item) for item in groups]
    return "".join(r"\textbf{" + part + "}" if i % 2 else part for i, part in enumerate(escaped))


def build_latex(text, output, appendix=False):
    chunks = [r"\documentclass[11pt]{article}", r"\usepackage[margin=0.9in]{geometry}",
              r"\usepackage[T1]{fontenc}", r"\usepackage{graphicx,amsmath,booktabs,lmodern,hyperref}",
              r"\graphicspath{{../figures/}}",
              r"\begin{document}", r"\setcounter{secnumdepth}{0}"]
    if appendix:
        chunks.append(r"\renewcommand{\thefigure}{S\arabic{figure}}")
    for kind, content in tokens(text):
        safe = escape_tex(content)
        if kind in {"title", "subtitle", "heading1", "heading2"}:
            opening = {"title": r"\begin{center}\LARGE\bfseries ", "subtitle": r"\begin{center}\large ",
                       "heading1": r"\section*{", "heading2": r"\subsection*{"}[kind]
            chunks.append(opening + safe + (r"\end{center}" if kind in {"title", "subtitle"} else "}"))
        elif kind == "paragraph":
            chunks.append(safe + "\n")
        elif kind == "title-page":
            chunks.extend([escape_tex(AUTHORS) + r"\\", escape_tex(AFFILIATION) + r"\\",
                           escape_tex(CORRESPONDENCE) + "\n"])
        elif kind == "figure":
            chunks.extend([r"\begin{figure}[htbp]\centering",
                           r"\includegraphics[width=0.96\linewidth]{" + content + ".pdf}",
                           r"\caption{" + escape_tex(CAPTIONS[content]) + "}", r"\end{figure}"])
        elif kind == "equation":
            chunks.append(r"\[" + RECIPES[content][1] + r"\]")
        elif kind == "table":
            chunks.extend([r"\begin{table}[htbp]\caption{Recovered opportunities by method and selector (81 per arm).}",
                           r"\centering\begin{tabular}{lrr}\toprule Score rule & Greedy & Exact additive\\\midrule"])
            chunks.extend(" & ".join(escape_tex(str(v)) for v in row) + r"\\" for row in table_data())
            chunks.append(r"\bottomrule\end{tabular}\end{table}")
        elif kind == "references":
            chunks.append(r"\section*{References}")
            for line in reference_lines():
                title, link = line.rsplit(" ", 1)
                label = link.removeprefix("https://doi.org/") if link.startswith("https://doi.org/") else "Source"
                chunks.append(r"\noindent " + escape_tex(title) + r" \href{" + link + "}{" + escape_tex(label) + r"}\par")
    chunks.append(r"\end{document}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(chunks) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--figures", type=Path, default=HERE/"figures")
    args = parser.parse_args()
    for item in WORKS:
        text = (HERE / f"{item}.md").read_text(encoding="utf-8")
        appendix = item.startswith("supplement/")
        build_word(text, args.output / f"{item}.docx", appendix, args.figures)
        build_latex(text, args.output / f"{item}.tex", appendix)


if __name__ == "__main__":
    main()
