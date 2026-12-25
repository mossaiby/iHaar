"""Create paper/submission_main/ from paper/main.tex and paper/main_supplement.tex: self-contained Engineering with Computers submission (flat files, tables inlined,
figures copied, cover letter) and latex_source.zip with the LaTeX sources, figures and the Springer Nature
template files for upload. The article uses the Springer Nature LaTeX template (sn-jnl.cls, December 2024
version 3.1, single column, sn-mathphys-num), which is not part of TeX Live/MiKTeX; the class and the .bst
file are kept in tools/sn/ and copied next to the sources. The Supplementary Material is uploaded as
Online Resource 1 (ESM_1.pdf, compiled from ESM_1.tex). A compiled cover_letter.pdf is kept."""
import datetime, os, re, shutil, subprocess, zipfile
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
out = "submission_main"
os.makedirs(out, exist_ok=True)   # emptied file by file: the folder itself may be locked on Windows
for f in os.listdir(out):
    if f != "cover_letter.pdf":
        p = os.path.join(out, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
CLASS = ["sn-jnl.cls", "sn-mathphys-num.bst"]
for f in CLASS:
    shutil.copy(os.path.join("tools", "sn", f), os.path.join(out, f))


def flatten(src, dst):
    s = open(src, encoding="utf-8").read()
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
    # figures of the hand-edited manuscript live in paper/Figures (gnuplot, TikZ and matplotlib PDFs)
    local = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{Figures/([^}]+)\}", s)
    for f in local:
        name = f if f.endswith(".pdf") else f + ".pdf"
        shutil.copy(os.path.join("Figures", name), os.path.join(out, name))
        figs.append(name)
    s = s.replace("{Figures/", "{")
    # bibliography: the .bib and the compiled .bbl travel with the source, under the new base name
    base = os.path.splitext(dst)[0]
    m = re.search(r"\\bibliography\{([^}]+)\}", s)
    if m:
        shutil.copy(m.group(1) + ".bib", os.path.join(out, base + ".bib"))
        shutil.copy(os.path.splitext(src)[0] + ".bbl", os.path.join(out, base + ".bbl"))
        s = s.replace(m.group(0), "\\bibliography{" + base + "}")
        figs += [base + ".bib", base + ".bbl"]
    open(os.path.join(out, dst), "w").write(s)
    return sorted({os.path.basename(f) for f in figs})


main_figs = flatten("main.tex", "manuscript.tex")
esm_figs = flatten("main_supplement.tex", "ESM_1.tex")
shutil.copy("tools/ewc_cover_letter.md", os.path.join(out, "cover_letter.md"))


def cover_letter_pdf(md, outdir):
    """Typeset the Markdown cover letter as cover_letter.pdf (pdflatex; no pandoc needed). [Date] becomes
    today's date; other bracketed notes to the author (e.g. on suggested reviewers) are left out."""
    def inline(t):
        t = t.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        t = t.replace("#", r"\#").replace(" × ", r"~$\times$~").replace("×", r"$\times$").replace("–", "--")
        t = re.sub(r'"(.+?)"', r"``\1''", t, flags=re.S)
        t = re.sub(r"(https?://\S+?)([.,;)]?)(?=\s|$)", r"\\url{\1}\2", t)
        t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t, flags=re.S)
        return re.sub(r"\*(.+?)\*", r"\\emph{\1}", t, flags=re.S)
    body = []
    for block in re.split(r"\n\s*\n", open(md, encoding="utf-8").read().strip()):
        if block.strip() == "[Date]":
            d = datetime.date.today(); body.append(r"\hfill %d %s %d" % (d.day, d.strftime("%B"), d.year))
        elif block.startswith("[") and block.rstrip().endswith("]"):
            continue
        elif block.lstrip().startswith("- "):
            items = re.split(r"(?m)^- ", block.strip())[1:]
            body.append("\\begin{itemize}\n" + "\n".join(r"\item " + inline(" ".join(i.split())) for i in items)
                        + "\n\\end{itemize}")
        else:   # keep the line breaks of address and signature blocks (short first line), reflow paragraphs
            lines = block.split("\n")
            if len(lines) > 1 and len(lines[0]) < 40:
                body.append("\\noindent " + "\\\\\n".join(inline(l) for l in lines))
            else:
                body.append(inline(" ".join(block.split())))
    tex = (r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage[hmargin=25mm,vmargin=20mm]{geometry}
\usepackage{enumitem}\usepackage[hidelinks]{hyperref}
\setlist{itemsep=2pt,topsep=4pt}\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\pagestyle{empty}
\begin{document}
""" + "\n\n".join(body) + "\n\\end{document}\n")
    open(os.path.join(outdir, "cover_letter.tex"), "w", encoding="utf-8").write(tex)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "cover_letter.tex"],
                       cwd=outdir, capture_output=True, check=True)
    for ext in ("aux", "log", "out", "tex"):
        os.remove(os.path.join(outdir, "cover_letter." + ext)) if os.path.exists(os.path.join(outdir, "cover_letter." + ext)) else None


cover_letter_pdf("tools/ewc_cover_letter.md", out)
src = ["manuscript.tex"] + main_figs + CLASS
with zipfile.ZipFile(os.path.join(out, "latex_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in src:
        z.write(os.path.join(out, f), f)
with zipfile.ZipFile(os.path.join(out, "ESM_1_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["ESM_1.tex"] + esm_figs:
        z.write(os.path.join(out, f), f)
print("written:", sorted(os.listdir(out)))
print("latex_source.zip:", len(src), "files | ESM_1_source.zip:", 1 + len(esm_figs), "files")
