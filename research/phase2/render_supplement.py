"""Generate Phase II scientific figures and render the technical supplement."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from summarize_evidence import EVIDENCE, REPORTS, audit, read_csv


ARMS = {
    "unweighted": "Unweighted logistic",
    "class_balanced": "Class-balanced logistic",
    "site_balanced": "Site-balanced logistic",
    "archived_rf": "Archived RF",
}
POLICIES = {
    "uniform": "Uniform",
    "greedy_additive": "Greedy additive",
    "exact_additive": "Exact additive",
    "expected_coverage": "Expected coverage",
    "worst_shift_coverage": "Worst-shift coverage",
}
PALETTE = ("#3d5a80", "#7e8a9c", "#13827a", "#d18333", "#94385a")
GRID = "#d6dce4"
BAND_KEYS = ("corrugation_24_34_mm", "comparison_40_60_mm")


def save_figures(output):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#202937", "grid.color": GRID, "pdf.fonttype": 42})
    uncertainty = read_csv(EVIDENCE / "phase2_uncertainty/summary.csv")
    values = {(r["layout"], r["condition"], r["arm"]): float(r["mean_matches"]) for r in uncertainty}
    conditions = ("nominal", "within_model", "out_of_model")
    figure, panels = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for panel, layout in zip(panels, ("clustered", "spread"), strict=True):
        for index, (code, label) in enumerate(POLICIES.items()):
            panel.plot(range(3), [values[layout, condition, code] for condition in conditions],
                       label=label, color=PALETTE[index], marker=("o", "s", "D", "^", "P")[index],
                       linewidth=1.45, markersize=4)
        panel.set_xticks(range(3), ("0 m", "Within ±12 m", "±24 m"))
        panel.set_title(layout.capitalize(), loc="left", fontweight="bold")
        panel.set_ylim(-0.08, 3.03)
        panel.set_yticks(range(4))
        panel.grid(axis="y", alpha=0.75)
    panels[0].set_ylabel("Mean sites matched / world")
    figure.legend(*panels[0].get_legend_handles_labels(), loc="lower center", frameon=False,
                  ncol=3, bbox_to_anchor=(0.5, 0.005), fontsize=8)
    figure.subplots_adjust(left=0.108, right=0.965, bottom=0.30, top=0.86, wspace=0.16)
    for extension in ("png", "pdf"):
        figure.savefig(output / f"spatial_uncertainty.{extension}", dpi=240)
    plt.close(figure)

    site = read_csv(EVIDENCE / "phase2_site_balance/summary.csv")
    figure, axes = plt.subplots(figsize=(5.6, 3.15), layout="constrained")
    for index, (arm, label) in enumerate(ARMS.items()):
        rows = sorted((r for r in site if r["arm"] == arm and float(r["tolerance_m"]) == 5),
                      key=lambda r: int(r["budget"]))
        axes.plot([int(r["budget"]) for r in rows], [int(r["matches"]) for r in rows], color=PALETTE[index],
                  marker=("o", "s", "D", "^")[index], label=label, linestyle=("-", "-", "--", "-.")[index])
    axes.set(xlabel="Referrals per list", ylabel="Matches / 27 opportunities", xticks=(1, 2, 3, 5, 10), ylim=(0, 18))
    axes.grid(axis="y")
    axes.legend(loc="upper left", frameon=False, fontsize=8)
    figure.savefig(output / "site_balance_workload.pdf")
    plt.close(figure)

    workloads = read_csv(REPORTS / "resource_scenarios.csv")
    figure, axes = plt.subplots(figsize=(5.85, 3.3), layout="constrained")
    axes.scatter([float(r["visits"]) for r in workloads], [float(r["matches"]) for r in workloads],
                 s=16, color="#adb6c2", alpha=0.55, label="Archived configurations")
    for passes in (1, 2, 3):
        rows = sorted({(float(r["visits"]), float(r["matches"])) for r in workloads
                       if int(r["passes"]) == passes and int(r["pareto"])})
        axes.scatter([row[0] for row in rows], [row[1] for row in rows], s=38, edgecolor="white",
                     color=PALETTE[passes - 1], label=f"Frontier / {passes} pass{'es' if passes > 1 else ''}")
    axes.set(xlabel="Mean referrals per list (potential visits)", ylabel="Mean matches per list",
             xticks=(1, 2, 3, 5, 10), ylim=(0, 2.5))
    axes.grid(axis="y")
    axes.legend(loc="upper left", frameon=False, fontsize=8)
    figure.savefig(output / "resource_frontier.pdf")
    plt.close(figure)

    broad, bands = field_data()
    speeds = tuple(dict.fromkeys(row["run"] for row in broad))
    score_table = {(row["run"], row["interval"]): row["target_to_flank_ratio"] for row in broad}
    figure, panels = plt.subplots(1, 2, figsize=(6.25, 3.0), sharey=True, layout="constrained")
    for panel, interval in zip(panels, ("A", "B"), strict=True):
        series = [
            [score_table[run, interval] for run in speeds],
            *[[bands.get((run, interval, band)) for run in speeds] for band in BAND_KEYS],
        ]
        panel.axhline(1, color="#8794a5", linestyle="--", linewidth=0.95)
        for index, (values, label) in enumerate(zip(series, ("Broadband RMS", "24-34 mm", "40-60 mm"), strict=True)):
            offset = (index - 1) * 0.15
            locations = [place + offset for place in range(len(speeds))]
            panel.scatter(locations, [float(value) if value else float("nan") for value in values],
                          color=PALETTE[2 * index], label=label, marker=("o", "D", "^")[index], s=23)
        panel.set_xticks(range(len(speeds)), [run.split("_")[1].removesuffix("kmh") for run in speeds])
        panel.set_title(f"Interval {interval}", loc="left", fontweight="bold")
        panel.set_xlabel("Nominal speed (km/h)")
        panel.grid(axis="y", alpha=0.75)
        panel.set_xlim(-0.4, len(speeds) - 0.6)
    panels[0].set_ylabel("Target-to-flank amplitude ratio")
    panels[-1].legend(loc="upper right", frameon=False, fontsize=8)
    figure.savefig(output / "citef_interval_contrast.pdf")
    plt.close(figure)


def field_data():
    complete = EVIDENCE / "citef_interval_pilot/contrasts.csv"
    prefix = EVIDENCE / "phase2_citef_prefix/contrasts.csv"
    path = complete if complete.is_file() else prefix
    spectral = EVIDENCE / "phase2_citef_wavelength_prefix/spatial_contrasts.csv"
    full_spectral = EVIDENCE / "phase2_citef_wavelength_full/spatial_contrasts.csv"
    if full_spectral.is_file():
        spectral = full_spectral
    bands = {(r["run"], r["interval"], r["band"]): r["target_to_flank_ratio"] for r in read_csv(spectral)}
    return read_csv(path), bands


def field_rows():
    broadband, bands = field_data()

    def ratio(value):
        return f"{float(value):.3f}×" if value else "—"

    cells = []
    for row in broadband:
        run, interval = row["run"], row["interval"]
        cells.append([run.split("_")[1].replace("kmh", " km/h"), interval,
                      ratio(row["target_to_flank_ratio"]),
                      *(ratio(bands.get((run, interval, key))) for key in BAND_KEYS)])
    return cells


def site_rows():
    return [[ARMS[row["arm"]], f'{row["matches"]} / {row["opportunities"]}',
             f'{float(row["mean_fold_ap"]):.4f}'] for row in read_csv(REPORTS / "site_balance_primary.csv")]


def table(headers, rows, widths):
    result = Table([headers, *rows], colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#202e42")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), 0.55, colors.HexColor("#a6b3c1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
    ]))
    return result


def render(output, figures):
    width, height = A4
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleWork", fontName="Helvetica-Bold", fontSize=22, leading=24.5,
                              textColor=colors.HexColor("#192f48"), spaceAfter=8))
    styles.add(ParagraphStyle(name="SubtitleWork", fontName="Helvetica", fontSize=13, leading=16,
                              spaceAfter=12, textColor=colors.HexColor("#315f6a")))
    styles.add(ParagraphStyle(name="BodyWork", fontName="Times-Roman", fontSize=10.6, leading=13.65,
                              textColor=colors.HexColor("#1e2630"), spaceAfter=7, allowWidows=0, allowOrphans=0))
    styles.add(ParagraphStyle(name="HeadWork", fontName="Helvetica-Bold", fontSize=11.5, leading=15,
                              spaceBefore=9, spaceAfter=5, textColor=colors.HexColor("#19354e"), keepWithNext=True))
    styles.add(ParagraphStyle(name="SmallWork", fontName="Helvetica", fontSize=8.5, leading=11.25,
                              textColor=colors.HexColor("#32485f"), spaceAfter=8))
    styles.add(ParagraphStyle(name="CaptionWork", parent=styles["SmallWork"], alignment=TA_CENTER,
                              spaceBefore=4))
    doc = SimpleDocTemplate(str(output / "Rail_VIVID_Phase_II_Technical_Supplement.pdf"), pagesize=A4,
                            title="Beyond Average Precision in Onboard Railway Inspection | Phase II supplement",
                            author="Rajguru Chiwate, Sanket Deka, Shaunak Rane, Yash Pandit and Pranav More",
                            leftMargin=18 * mm, rightMargin=18 * mm, topMargin=20 * mm, bottomMargin=17 * mm)
    source = (REPORTS / "TECHNICAL_SUPPLEMENT.md").read_text(encoding="utf-8")
    story = []
    for block in source.strip().split("\n\n"):
        if block == "<!-- generated: site table -->":
            caption = Paragraph("Table 1. Primary single-pass outcome and mean fold average precision.", styles["SmallWork"])
            story.append(KeepTogether([caption, table(["Training objective", "Matches / opportunities", "Window AP"],
                                                     site_rows(), [172, 142, 84]), Spacer(1, 7)]))
        elif block == "<!-- generated: CITEF table -->":
            caption = Paragraph("Table 2. CITEF target-to-flank amplitude ratios at both documented intervals.",
                                styles["SmallWork"])
            story.append(KeepTogether([caption, table(["Speed", "Interval", "Broadband RMS", "24-34 mm", "40-60 mm"],
                                                     field_rows(), [71, 62, 95, 87, 87]), Spacer(1, 7)]))
        elif block == "<!-- generated: uncertainty figure -->":
            story.append(KeepTogether([Image(str(figures / "spatial_uncertainty.png"), width=doc.width,
                                             height=doc.width * 2.8 / 7.0),
                                       Paragraph("Figure 1. Held-out synthetic worlds. Coverage arms receive additional<br/>"
                                                 "target scenarios. Speed and rail dynamics are outside this simulation.",
                                                 styles["CaptionWork"])]))
        else:
            for line in block.splitlines() if block.startswith(("# ", "1. Rail-VIVID")) else [block]:
                line = line.strip()
                if line.startswith("### "):
                    style, line = "HeadWork", line[4:]
                elif line.startswith("## "):
                    style, line = "SubtitleWork", line[3:]
                elif line.startswith("# "):
                    style, line = "TitleWork", line[2:]
                elif line.startswith(("Rajguru", "1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ")):
                    style = "SmallWork"
                else:
                    style = "BodyWork"
                line = line.replace("−", "-").replace("–", "-").replace("“", '"').replace("”", '"')
                line = escape(line).replace("\n", "<br/>")
                line = re.sub(r'(https://github\.com/[^\s<>]+/commit/([a-f0-9]{7})[a-f0-9]*)',
                              r'<link href="\1" color="#285f7b">GitHub commit \2</link>', line)
                line = re.sub(r'(?<!href=")(https?://[^\s<>]+)',
                              r'<link href="\1" color="#285f7b">\1</link>', line)
                story.append(Paragraph(line, styles[style]))

    def footer(canvas, _):
        canvas.setStrokeColor(colors.HexColor("#adbdcd"))
        canvas.line(doc.leftMargin, 13 * mm, width - doc.rightMargin, 13 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#32485f"))
        canvas.drawString(doc.leftMargin, 9 * mm, "RAIL-VIVID  /  PHASE II TECHNICAL SUPPLEMENT")
        canvas.drawRightString(width - doc.rightMargin, 9 * mm, str(canvas.getPageNumber()))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit()
    args.output.mkdir(exist_ok=True, parents=True)
    save_figures(args.output)
    render(args.output, args.output)
