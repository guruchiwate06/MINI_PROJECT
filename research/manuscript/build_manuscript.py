"""Render the Rail-VIVID Markdown manuscript in the retained IEEE author template."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches
from docx.table import Table
from docx.text.paragraph import Paragraph

from evidence_tables import EVIDENCE, evidence_tables


TEMPLATE_HASH = "c749c1dcae41d1d4da611ff5a48529b9c3b6c5553fbe95a5d7ef2746c146b4c7"
TABLE_NUMBERS = ("I", "II", "III", "IV", "V")
TABLE_COLUMNS = {
    "Fold": (0.14, 0.16, 0.25, 0.19, 0.26),
    "Score": (0.51, 0.165, 0.15, 0.175),
}


def replace(paragraph, text):
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run.text = ""


def add_equation(doc, text):
    paragraph = doc.add_paragraph(style="Body Text")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    math = OxmlElement("m:oMath")
    run = OxmlElement("m:r")
    value = OxmlElement("m:t")
    value.text = text
    run.append(value)
    math.append(run)
    paragraph._p.append(math)


def build(reference, source, output, evidence):
    if sha256(reference.read_bytes()).hexdigest() != TEMPLATE_HASH:
        raise ValueError("Use the retained and verified author template")
    lines = source.read_text(encoding="utf-8").splitlines()
    doc = Document(reference)
    # Narrow columns exaggerate interword spacing when fully justified.
    for style in ("Body Text", "Abstract", "Keywords", "figure caption"):
        doc.styles[style].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    original = list(doc.paragraphs)
    title, _, _, abstract, keywords = original[:5]
    table_caption = next(p for p in original if p.text.startswith("TABLE IX. "))
    figure_caption = next(p for p in original if p.text.startswith("Fig. 1. "))
    reference_text = next(p for p in original if p.text.startswith("[1] "))
    reference_heading = next(p for p in original if p.text == "References")
    acknowledgments = next(p for p in original if p.text == "Acknowledgments")
    original_table = doc.tables[4]
    closing = deepcopy(original[-1]._p)
    for element in list(keywords._p.itersiblings()):
        if element is not doc._element.body.sectPr:
            element.getparent().remove(element)

    replace(title, lines[0].removeprefix("# "))
    replace(abstract, "Abstract—" + next(line for line in lines if line.startswith("**Abstract** "))
            .removeprefix("**Abstract** "))
    replace(keywords, "Keywords—" + next(line for line in lines if line.startswith("**Keywords** "))
            .removeprefix("**Keywords** "))
    doc.core_properties.title = title.text
    doc.core_properties.subject = "Matched workload-constrained evaluation on Rail-VIVID"
    doc.core_properties.comments = ""

    def clone_text(pattern, text):
        node = deepcopy(pattern._p)
        doc._element.body.sectPr.addprevious(node)
        item = Paragraph(node, pattern._parent)
        replace(item, text)
        return item

    def add_table(rows):
        widths = TABLE_COLUMNS[rows[0][0]]
        table = Table(deepcopy(original_table._tbl), doc)
        doc._element.body.sectPr.addprevious(table._tbl)
        while len(table.rows) < len(rows):
            table._tbl.append(deepcopy(table.rows[-1]._tr))
        for row in table.rows[len(rows):]:
            row._tr.getparent().remove(row._tr)
        for column in list(table.columns)[len(widths):]:
            column._gridCol.getparent().remove(column._gridCol)
        for row in table.rows:
            for cell in list(row.cells)[len(widths):]:
                cell._tc.getparent().remove(cell._tc)
        table.autofit = False
        for i, width in enumerate(widths):
            table.columns[i].width = int(Inches(3.5) * width)
        for row, values in zip(table.rows, rows, strict=True):
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            for cell, width, value in zip(row.cells, widths, values, strict=True):
                cell.width = int(Inches(3.5) * width)
                replace(cell.paragraphs[0], value)
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    index = next(i for i, line in enumerate(lines) if line.startswith("## "))
    verified_tables = evidence_tables(evidence)
    tables, figures = 0, 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line.startswith("## "):
            heading = line.removeprefix("## ")
            if heading == "References":
                clone_text(reference_heading, heading)
            elif heading == "Acknowledgments":
                clone_text(acknowledgments, heading)
            else:
                doc.add_paragraph(heading, style="Heading 1")
        elif line.startswith("### "):
            doc.add_paragraph(line.removeprefix("### "), style="Heading 2")
        elif line.startswith("|"):
            rows = [tuple(x.strip() for x in line.strip("|").split("|"))]
            while lines[index].startswith("|"):
                row = lines[index]
                index += 1
                if not re.fullmatch(r"[| :\-]+", row):
                    rows.append(tuple(x.strip() for x in row.strip("|").split("|")))
            caption = lines[index].removeprefix("^ ")
            index += 1
            tables += 1
            heading = clone_text(table_caption, f"TABLE {TABLE_NUMBERS[tables - 1]}. {caption}")
            heading.paragraph_format.keep_with_next = True
            expected = verified_tables[rows[0][0]]
            if rows != expected:
                raise ValueError(f"Manuscript table does not match verified evidence: {rows[0][0]}")
            add_table(expected)
        elif line.startswith("!["):
            link = re.fullmatch(r"!\[(.+)\]\((.*?)\)", line)
            if link is None:
                raise ValueError(f"Invalid figure reference: {line}")
            description, image = link.groups()
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            shape = paragraph.add_run().add_picture(str(source.parent / image), width=Inches(3.45))
            shape._inline.docPr.set("descr", description)
            figures += 1
            caption = lines[index].removeprefix("^ ")
            clone_text(figure_caption, f"Fig. {figures}. {caption}")
            index += 1
        elif line.startswith("$$"):
            add_equation(doc, line.strip("$ "))
        elif re.match(r"\[\d+\]", line):
            clone_text(reference_text, line)
        else:
            doc.add_paragraph(line, style="Body Text")

    doc._element.body.sectPr.addprevious(closing)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.reference, args.source, args.output, args.evidence)
