"""Verify the inherited Phase V inputs and regenerate editable IEEE architecture outputs."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
PIN = "4d4ccacce28f16b77c994435eb9e4f88095e4c90"
SUB = "research/submission/"
TABLES = SUB + "tables/"
PART = "model_training/followup/"
SOURCES = tuple(TABLES + n + ".csv" for n in (
    "ap_recovery_arms", "ap_recovery_sensitivity", "primary_workload", "budget_tolerance",
    "origin_sensitivity", "paired_site_influence", "physical_baselines", "citef_paired", "dr_train_cohort",
    "duplicate_split_crossings",
)) + (
    SUB + "evidence/RTX_ARCHIVED_PREDICTION_REPLAY.json", SUB + "reproduction/test_summary.json",
    SUB + "evidence/FINAL_EVIDENCE_MANIFEST.json", SUB + "evidence/MANUSCRIPT_NUMBER_PROVENANCE.csv",
    PART + "rf_complementarity_evidence/summary.csv",
    PART + "fixed_referral_complementarity_evidence/protocol.json",
    PART + "fixed_referral_complementarity_evidence/summary.csv",
    PART + "fixed_referral_complementarity_replay.py",
    PART + "bounded_source/railvivid/repeated.py", PART + "bounded_source/railvivid/spatial_consensus.py",
    PART + "bounded_source/railvivid/events.py", "model_training/rail_care/referral_selection.py",
    "model_training/rail_care/run_spatial_benchmark.py",
    "model_training/rail_care/evidence/referral_optimization/summary.csv",
    "model_training/rail_care/evidence/spatial_benchmark/protocol.json",
    "research/phase4/evidence/duplicate_verify.json", "research/phase4/evidence/duplicate_leakage.json",
    "research/phase3/generated/eligibility.csv",
)

BLUE = "#125483"
RUST = "#9c3f27"
INK = "#182b3c"
MUTED = "#506273"
LIGHT = "#e8f2f7"
SAND = "#fbefe8"


def need(condition, label):
    if not condition:
        raise ValueError(label)


def path_rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def clean(data):
    return data.replace(b"\r\n", b"\n")


def pinned():
    output = []
    for path in SOURCES:
        data = clean((ROOT/path).read_bytes())
        historic = clean(subprocess.check_output(["git", "show", f"{PIN}:{path}"], cwd=ROOT))
        need(data == historic, f"Source bytes changed: {path}")
        commit = subprocess.check_output(["git","log","-1","--format=%H",PIN,"--",path],
                                         cwd=ROOT,text=True).strip()
        output.append(dict(path=path, source_commit=commit, sha256_lf=hashlib.sha256(data).hexdigest()))
    return {"phase5_source": PIN, "phase4_source":"5ae6e45346c4b93ed34f8560e25f1c6d367dade0",
            "phase5_final_ci":"https://github.com/guruchiwate06/MINI_PROJECT/actions/runs/48565651038",
            "local_original": {"pdf_sha256":"4465d3be7705dfb392e3ebb5e7942c28ed43610bc53e0276a68a2145bc5e40ba",
                               "docx_sha256":"4f75875407bf99df62e5d6e30bfa07a78e0d709476294772a43ddf8c4276ff22",
                               "reference_template_sha256":"8d685c66f1c41392e62d70e5169e3951ea93b6bfff5cac52ed8e5dc88e6240d4",
                               "pdf_pages":5,"scope":"Local artifacts inspected and retained outside GitHub package"},
            "source_files": output}


def check_numbers():
    arms = path_rows(TABLES + "ap_recovery_arms.csv")
    configs = path_rows(TABLES + "ap_recovery_sensitivity.csv")
    table = path_rows(TABLES + "primary_workload.csv")
    origins = path_rows(TABLES + "origin_sensitivity.csv")
    sites = path_rows(TABLES + "paired_site_influence.csv")
    budgets = path_rows(TABLES + "budget_tolerance.csv")
    ap = { (r["partner"], r["arm"]): float(r["test_ap_mean"])
          for r in path_rows(PART + "rf_complementarity_evidence/summary.csv") }
    recovery = { (r["partner"], r["arm"]): float(r["matches_mean"])
          for r in path_rows(PART + "fixed_referral_complementarity_evidence/summary.csv")
          if r["passes"] == "1" and float(r["tolerance_m"]) == 5.0 }
    keys = [(r["partner"], r["arm"]) for r in arms]
    need(len(keys) == len(set(keys)) == 25 and set(keys) == set(ap) == set(recovery), "All 25 core arm keys")
    for row, key in zip(arms, keys):
        need(float(row["ap"]) == ap[key] and float(row["matches_per_list"]) == recovery[key],
             f"Direct historical AP/recovery join differs: {key}")
    leader = max(arms, key=lambda r: float(r["ap"]))
    best = max(arms, key=lambda r: float(r["matches_per_list"]))
    rho = float(spearmanr([ap[k] for k in keys],[recovery[k] for k in keys]).statistic)
    need(leader["partner"] == "track_ot_no_drift" and leader["arm"] == "fusion_50_50"
         and round(float(leader["ap"]),4) == .4474
         and float(leader["site_rank"]) == 10
         and round(float(leader["matches_per_list"]),3) == .926
         and round(float(best["matches_per_list"]),3) == 1.333
         and round(rho,3) == .694, "AP rank and recovery values")
    need(best["partner"] == "tcn" and best["arm"]=="fusion_val_selected", "Recovery leader identity")
    need(len(configs) == 6 and all(
        (float(r["window_ap_leader_recovered"]) == float(r["highest_site_recovery"]))
        == (float(r["tolerance_m"]) == 10) for r in configs), "All six ranking configurations")
    need([int(r["greedy"]) for r in table] == [28,36,42,41,28,10]
         and [int(r["exact"]) for r in table] == [28,36,42,42,29,14]
         and {int(r["opportunities"]) for r in table} == {81}, "Matched comparison counts")
    diffs = [int(r["delta"]) for r in origins]
    need(sum(x>0 for x in diffs) == sum(x<0 for x in diffs) == 5, "Grid origin win counts")
    deletions = [int(r["delete_site_delta"]) for r in sites]
    need((len(deletions),min(deletions),max(deletions)) == (9,-5,6), "Site-deletion range")
    coarse = [r for r in path_rows("model_training/rail_care/evidence/referral_optimization/summary.csv")
              if r["model"]=="rf_tcn_local" and r["policy"]=="greedy"
              and tuple(float(r[k]) for k in ("passes","budget","tolerance_m","segment_m","separation_m","origin_m"))
              == (1.,3.,5.,10.,20.,0.)]
    need(len(coarse)==1 and (coarse[0]["matches"],coarse[0]["covered_sites"])==("28","81"),"Coarse grid")
    phys = path_rows(TABLES+"physical_baselines.csv")
    need(len(phys) == 3 and all((r["matches"],r["covered_sites"]) == ("9","27") for r in phys),"Seed-42 controls")
    citef = path_rows(TABLES+"citef_paired.csv")
    need(len(citef) == 8 and len({r["run"] for r in citef})==4 and len({r["interval"] for r in citef})==2
         and all(float(r["ratio_difference"]) > 0 for r in citef), "Paired CITEF cells")
    dups = json.loads((ROOT/"research/phase4/evidence/duplicate_verify.json").read_text())["counts"]
    splits = json.loads((ROOT/"research/phase4/evidence/duplicate_leakage.json").read_text())
    cohort = {r["measurement"]:int(r["count"]) for r in path_rows("research/phase3/generated/eligibility.csv")}
    need((cohort["level1_numeric"],cohort["full_feature_waveforms"]) == (6240,35019)
         and dups["verified_all_channel_pairs"]==35 and dups["verified_pairs_different_dates"]==34
         and dups["same_decoded_array"]==175 and dups["distinct_decoded_gps"]==0
         and splits["partition_crossing"]["calendar_date"]["cross_partition_pairs_mean"]==11.22
         and splits["chronological_sensitivity"]["pairs_crossing_uncontrolled_chronological_boundary"]==0, "DR-Train provenance")
    replay=json.loads((ROOT/SUB/"evidence/RTX_ARCHIVED_PREDICTION_REPLAY.json").read_text())
    checks=json.loads((ROOT/SUB/"reproduction/test_summary.json").read_text())["checks"]
    need(sum(x["rows"] for x in replay["checks"])==1944 and all(x["mismatches"]==0 for x in replay["checks"])
         and sum(x["tests"] or 0 for x in checks)==38 and all(x["exit_code"]==0 for x in checks),"Reproduction")
    return arms, configs, table, origins, budgets, leader, best, rho


def text_table(rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def latex_table(data):
    lines = [r"\begin{tabular}{@{}lrr@{}}\hline",
             r"Score rule & Greedy & Exact additive\\\hline"]
    for r in data:
        method=r["method"].replace("Moving-average RF + TCN","Moving avg. RF + TCN")
        a,b=r["greedy"],r["exact"]
        if r["code"] in {"rf_tcn_local","rf_tcn_moving_average"}:
            b=r"\textbf{" + b + "}"
        lines.append(f"{method} & {a} & {b}"+r"\\")
    return "\n".join(lines+[r"\hline\end{tabular}"])+"\n"


def framework():
    f, ax = plt.subplots(figsize=(7.08,2.05),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    boxes=[(.012,.140,"Onboard\nmeasurements"),(.178,.129,"Detector\nwindow scores"),
           (.333,.141,"Shared support\nand grid"),(.501,.143,"Select $K$ or fewer\nspaced referrals"),
           (.683,.134,"One-to-one\nmatching"),(.847,.141,"Site recovery\nand errors")]
    for i,(x,w,label) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x,.45),w,.25,boxstyle="round,pad=0.003",
                                   facecolor=LIGHT if i<4 else SAND,edgecolor=BLUE if i<4 else RUST,lw=.8))
        ax.text(x+w/2,.575,label,ha="center",va="center",fontsize=8.2)
        if i < len(boxes)-1:
            ax.annotate("", (boxes[i+1][0]-.004,.575),(x+w+.004,.575),
                        arrowprops=dict(arrowstyle="->",color=INK,lw=.85, shrinkA=0,shrinkB=0))
    ax.text(.332,.81,"1   Score-only selection",ha="center",color=BLUE,fontsize=9.3,weight="bold")
    ax.text(.825,.81,"2   Outcome evaluation",ha="center",color=RUST,fontsize=9.3,weight="bold")
    ax.plot([.665,.665],[.14,.92],":",color=MUTED,lw=.9)
    ax.text(.750,.22,"Withheld targets",ha="center",fontsize=8.2)
    ax.annotate("",(.750,.436),(.750,.295),arrowprops=dict(arrowstyle="->",color=RUST,lw=1.1))
    ax.text(.325,.23,"Budget, spacing and eligibility are fixed before matching.",
            ha="center",fontsize=8.0,color=MUTED)
    return f


def scatter(arms, configs, leader, best, rho):
    f, (a,b)=plt.subplots(1,2,figsize=(7.08,2.62),layout="constrained",gridspec_kw={"width_ratios":(1.18,1)})
    for r in arms:
        if r not in (leader,best):
            a.scatter(float(r["ap"]), float(r["matches_per_list"]), marker="o", s=19,
                      facecolors="none",edgecolors=MUTED,linewidths=.8)
    a.scatter(float(leader["ap"]),float(leader["matches_per_list"]),marker="D",s=38,color=RUST,
              label="Highest window AP",zorder=4)
    a.scatter(float(best["ap"]),float(best["matches_per_list"]),marker="^",s=43,color=BLUE,
              label="Highest site recovery",zorder=4)
    a.set(xlim=(0,.52),ylim=(0,1.55),xlabel="Mean window average precision",ylabel="Mean sites recovered per list",
          title="(a) One traversal, $K=3$, tolerance 5 m")
    a.text(.015,.09,f"25 related arms, Spearman ρ = {rho:.3f}",fontsize=7.7)
    a.legend(frameon=False,loc="upper left",fontsize=7.3)
    a.grid(alpha=.2)
    for j,tol in enumerate((5.,10.)):
        for i,p in enumerate((1,2,3)):
            r,=(x for x in configs if float(x["tolerance_m"])==tol and int(x["passes"])==p)
            x=j*4+i
            performance=float(r["window_ap_leader_recovered"]); upper=float(r["highest_site_recovery"])
            b.plot([x,x],[performance,upper],lw=1,color=MUTED)
            b.scatter(x,upper,s=48,marker="^",facecolors="none",edgecolors=BLUE,linewidths=1.05,zorder=4)
            b.scatter(x,performance,s=16,marker="D",color=RUST,zorder=5)
    b.set(xlim=(-.6,6.6),ylim=(0,2.3),xticks=[0,1,2,4,5,6],
          xticklabels=["1","2","3","1","2","3"],ylabel="Mean sites recovered per list",
          xlabel="Traversals per list",title="(b) Tolerance changes the top set")
    b.text(1,.20,"5 m",ha="center",fontsize=8)
    b.text(5,.20,"10 m",ha="center",fontsize=8)
    b.axvline(3,color=MUTED,linestyle=":",lw=.7)
    b.grid(axis="y",alpha=.2)
    return f


def sensitivity(origins,budgets):
    f,(a,b)=plt.subplots(2,1,figsize=(3.42,3.38),layout="constrained")
    for code,c,style,marker,label in [
        ("rf_tcn_local",BLUE,"-","o","Local"),("rf_tcn_moving_average",RUST,"--","s","Moving average")]:
        data=sorted((r for r in budgets if r["method"]==code and float(r["tolerance_m"])==5),
                    key=lambda r:int(r["budget"]))
        a.plot([int(r["budget"]) for r in data],[int(r["matches"]) for r in data],
               color=c, linestyle=style,marker=marker,markersize=3.5,label=label,lw=1.1)
    a.set(xticks=[1,2,3,5,10],ylim=(0,81),xlabel="Budget per list",ylabel="Matches of 81",title="(a) 5 m tolerance, zero grid origin")
    a.legend(loc="lower right",frameon=False,fontsize=7.3)
    for row in origins:
        delta=int(row["delta"])
        b.bar(float(row["origin_m"]),delta,width=.32,color=BLUE if delta>0 else RUST,
              hatch="" if delta>0 else "///")
    b.axhline(0,lw=.6,color=INK)
    b.set(xticks=[0,1,2,3,4],ylim=(-6,8),xlabel="Grid origin offset (m)",ylabel="Local − smoothing",title="(b) Three referrals, 5 m tolerance")
    return f


def text_out(path,value,check):
    if check:
        need(path.read_text(encoding="utf-8")==value,f"Generated output changed: {path.name}")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(value,encoding="utf-8",newline="\n")


def authenticate_exports(check):
    assets = sorted([*(HERE/"06_Figures").glob("*.pdf"), *(HERE/"06_Figures").glob("*.svg"),
                     HERE/"10_IEEE_Template/ieee_layout_preview.pdf"])
    need(len(assets) == 7, "Expected all three vector export pairs and the layout proof")
    records = []
    for path in assets:
        data = path.read_bytes()
        need(data.startswith(b"%PDF-") if path.suffix == ".pdf" else b"<svg" in data[:1200],
             f"Invalid export: {path.name}")
        if path.suffix == ".svg":
            data = clean(data)
        records.append(dict(path=path.relative_to(HERE).as_posix(), bytes=len(data),
                            sha256=hashlib.sha256(data).hexdigest(),
                            normalization="LF" if path.suffix==".svg" else "binary"))
    text_out(HERE/"05_Verified_Results/EXPORT_DIGESTS.json",json.dumps(records,indent=2,sort_keys=True)+"\n",check)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Verify source, numbers and editable tables against current package")
    p.add_argument("--figures",action="store_true",help="Render publication PDF and editable SVG")
    p.add_argument("--exports",action="store_true",help="Also record or check hashes of delivered figure and layout files")
    args=p.parse_args()
    source_manifest=pinned()
    arms, configs, table, origins, budgets, leader, best, rho=check_numbers()
    text_out(HERE/"05_Verified_Results/SOURCE_MANIFEST.json",json.dumps(source_manifest,indent=2,sort_keys=True)+"\n",args.check)
    destination=HERE/"07_Tables"
    text_out(destination/"primary_workload.csv",text_table(table),args.check)
    text_out(destination/"primary_workload.tex",latex_table(table),args.check)
    text_out(destination/"tolerance_and_pass_rankings.csv",text_table(configs),args.check)
    if args.figures:
        destination=HERE/"06_Figures"
        destination.mkdir(exist_ok=True)
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.1,"axes.titlesize":8.15,
                             "text.color":INK,"axes.labelcolor":INK,"axes.spines.top":False,
                             "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"rail-vivid-ieee"})
        for name, fig in (("fig1_architecture",framework()),("fig2_ap_recovery",scatter(arms,configs,leader,best,rho)),
                           ("fig3_sensitivity",sensitivity(origins,budgets))):
            fig.savefig(destination/f"{name}.pdf",metadata={"CreationDate":None})
            svg_path = destination/f"{name}.svg"
            fig.savefig(svg_path,metadata={"Date":None})
            svg = "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n"
            svg_path.write_text(svg,encoding="utf-8",newline="\n")
            plt.close(fig)
    if args.exports:
        authenticate_exports(args.check)
    print(f"Verified {len(source_manifest['source_files'])} pinned sources, {len(arms)} AP arms, "
          f"{len(configs)} inspection settings and {len(table)} primary rows.")


if __name__=="__main__":
    main()
