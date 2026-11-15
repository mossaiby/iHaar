"""Create paper/submission_cm/: self-contained Computational Mechanics submission (flat files, tables inlined,
figures copied, cover letter) and latex_source.zip with the LaTeX sources, figures and the Springer Nature
template files for upload. The article uses the Springer Nature LaTeX template (sn-jnl.cls, December 2024
version 3.1, single column, sn-mathphys-num), which is not part of TeX Live/MiKTeX; the class and the .bst
file are kept in tools/sn/ and copied next to the sources. The Supplementary Material is uploaded as
Online Resource 1 (ESM_1.pdf, compiled from ESM_1.tex). A compiled cover_letter.pdf is kept."""
import os, re, shutil, zipfile
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
out = "submission_cm"
os.makedirs(out, exist_ok=True)   # emptied file by file: the folder itself may be locked on Windows
for f in os.listdir(out):
    if f != "cover_letter.pdf":
        p = os.path.join(out, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
CLASS = ["sn-jnl.cls", "sn-mathphys-num.bst"]
for f in CLASS:
    shutil.copy(os.path.join("tools", "sn", f), os.path.join(out, f))


def flatten(src, dst):
    s = open(src).read()
    s = re.sub(r"\\input\{tables/([A-Za-z_0-9]+)\.tex\}", lambda m: open(f"tables/{m.group(1)}.tex").read().strip(), s)
    if "sn-jnl" in s:   # sn-jnl sets tables in threeparttable, which puts the caption just before the first
        # tabular: panel subheadings "(a) ..." become a spanning first row of their tabular
        def into_row(m):
            ncol = len(re.findall(r"[lcrp]", re.sub(r"\{[^{}]*\}", "", m.group(3))))
            return (m.group(2) + "\n\\multicolumn{%d}{c}{\\makebox[0pt]{\\parbox[b]{0.9\\textwidth}{\\centering %s}}}"
                    "\\\\[2pt]" % (ncol, m.group(1)))
        s = re.sub(r"(?m)^(\\textit\{\([a-z]\)[^\n]*\})\\\\\[2pt\]\n(\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\})",
                   into_row, s)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./figures/([^}]+)\}", s)
    for f in figs:
        shutil.copy(f"../figures/{f}", os.path.join(out, os.path.basename(f)))
    s = s.replace("{../figures/panels/", "{").replace("{../figures/", "{")
    open(os.path.join(out, dst), "w").write(s)
    return sorted({os.path.basename(f) for f in figs})


main_figs = flatten("manuscript_cm.tex", "manuscript.tex")
esm_figs = flatten("supplementary_cm.tex", "ESM_1.tex")
shutil.copy("tools/cm_cover_letter.md", os.path.join(out, "cover_letter.md"))
src = ["manuscript.tex"] + main_figs + CLASS
with zipfile.ZipFile(os.path.join(out, "latex_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in src:
        z.write(os.path.join(out, f), f)
with zipfile.ZipFile(os.path.join(out, "ESM_1_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["ESM_1.tex"] + esm_figs:
        z.write(os.path.join(out, f), f)
print("written:", sorted(os.listdir(out)))
print("latex_source.zip:", len(src), "files | ESM_1_source.zip:", 1 + len(esm_figs), "files")
