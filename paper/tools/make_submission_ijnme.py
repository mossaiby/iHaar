"""Create paper/submission_ijnme/: self-contained IJNME submission (flat files, tables inlined, figures
copied, cover letter) and latex_source.zip with the LaTeX sources and figures for upload. IJNME accepts Free
Format submissions, so the elsarticle preprint layout is kept; elsarticle.cls comes with TeX Live/MiKTeX and is
included in the zip so that the sources compile anywhere. A compiled cover_letter.pdf is kept."""
import os, re, shutil, subprocess, zipfile
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
out = "submission_ijnme"
os.makedirs(out, exist_ok=True)   # emptied file by file: the folder itself may be locked on Windows
for f in os.listdir(out):
    if f != "cover_letter.pdf":
        p = os.path.join(out, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
def flatten(src, dst):
    s = open(src).read()
    s = re.sub(r"\\input\{tables/([A-Za-z_0-9]+)\.tex\}", lambda m: open(f"tables/{m.group(1)}.tex").read().strip(), s)
    for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./figures/([^}]+)\}", s):
        shutil.copy(f"../figures/{f}", os.path.join(out, os.path.basename(f)))
    s = s.replace("{../figures/panels/", "{").replace("{../figures/", "{")
    open(os.path.join(out, dst), "w").write(s)
flatten("manuscript_ijnme.tex", "manuscript.tex")
flatten("supplementary_ijnme.tex", "supplementary.tex")
shutil.copy("tools/ijnme_cover_letter.md", os.path.join(out, "cover_letter.md"))
src = ["manuscript.tex", "supplementary.tex"] + sorted(f for f in os.listdir(out) if f.endswith(".pdf") and f != "cover_letter.pdf")
with zipfile.ZipFile(os.path.join(out, "latex_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in src:
        z.write(os.path.join(out, f), f)
    cls = subprocess.run(["kpsewhich", "elsarticle.cls"], capture_output=True, text=True).stdout.strip()
    assert cls, "elsarticle.cls not found by kpsewhich"
    z.write(cls, "elsarticle.cls"); src.append("elsarticle.cls")
print("written:", sorted(os.listdir(out)))
print("latex_source.zip:", len(src), "files")
