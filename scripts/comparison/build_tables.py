"""Regenerate the tables in docs/comparison_inpainting.md from roi_summary.json and alignment_qc.json.
Tables sit between <!-- BEGIN:name --> and <!-- END:name --> markers in the report.

usage: python build_tables.py --data docs/comparison/data --report docs/comparison_inpainting.md
"""
import argparse, json, re
from pathlib import Path

NAMES = {"arc_sub-M2208": "ARC", "atlas_sub-r038s001": "ATLAS", "brats_BraTS-GLI-00043-000": "BraTS 2023",
         "epibios_3_17_0172": "EPIBIOS", "episurg_sub-0135": "EPISURG"}
f2 = lambda v: "n/a" if v is None else f"{v:.2f}"
cell = lambda x: "–" if x is None else f"{x['mae']:.2f} ({x['mean_diff']:+.2f})"


def roi_table(S):
    rows = ["| Cohort | ROIs away / near | A→B away | A→B near | A→C away | A→C near | B→C away | B→C near |", "|---|---|---|---|---|---|---|---|"]
    for c, n in NAMES.items():
        r = S[c]
        if not r.get("pairs"):
            rows.append(f"| {n} | – | – | – | – | – | – | – |"); continue
        p = r["pairs"]
        rows.append(f"| {n} | {r['n_away']} / {r['n_near']} | " + " | ".join(f"{cell(p[q]['away'])} | {cell(p[q]['near'])}" for q in ("A-B", "A-C", "B-C")) + " |")
    return "\n".join(rows)


def median_table(S):
    rows = ["| Cohort | A | B | C |", "|---|---|---|---|"]
    for c, n in NAMES.items():
        m = S[c]["median_thickness"]; rows.append(f"| {n} | {f2(m['A'])} | {f2(m['B'])} | {f2(m['C'])} |")
    return "\n".join(rows)


def overlap_table(S):
    rows = ["| Cohort | B: StrokeFill3D | C: 2.5D diffusion |", "|---|---|---|"]
    for c, n in NAMES.items():
        o = S[c]["fill_overlap_gt10pct"]; g = lambda v: "–" if v is None else f"{v[0]} / {v[1]}"
        rows.append(f"| {n} | {g(o['B'])} | {g(o['C'])} |")
    return "\n".join(rows)


def align_table(Q):
    rows = ["| Cohort | Arm | BSE mask voxels | Brain-mask Dice vs reference | Fill-centroid offset (mm) | Pial vertices inside reference brain (+3 vox) |", "|---|---|---|---|---|---|"]
    for c, n in NAMES.items():
        for a, e in Q[c].items():
            g = lambda k, fmt: "–" if k not in e else fmt.format(e[k])
            rows.append(f"| {n} | {a} | {g('bse_mask_voxels', '{:,}')} | {g('brain_mask_dice_vs_reference', '{:.3f}')} | {g('fill_centroid_offset_mm_vs_lesion', '{:.1f}')} | {g('pial_vertices_inside_reference_brain_dil3', '{:.1%}')} |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--report", required=True); a = ap.parse_args()
    fd = Path(a.data); S = json.loads((fd / "roi_summary.json").read_text()); Q = json.loads((fd / "alignment_qc.json").read_text())
    text = Path(a.report).read_text()
    for name, body in dict(roi=roi_table(S), median=median_table(S), overlap=overlap_table(S), align=align_table(Q)).items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(\n<!-- END:{name} -->)", re.S)
        assert pat.search(text), f"marker {name} missing in report"
        text = pat.sub(lambda m: m.group(1) + body + m.group(2), text)
    Path(a.report).write_text(text); print("updated", a.report)
