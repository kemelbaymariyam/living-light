"""Build the LaTeX write-up: out/Team_{ID}_writeup.pdf and an Overleaf-ready zip.

  python submission/make_latex.py

Writes latex/team.tex (from team.json) and latex/refs.tex (from refs.py, same numbering as the poster),
copies the figures into latex/figures/, runs pdflatex twice and reports where the References start.
"""
import html, json, os, re, shutil, subprocess, sys, zipfile
from refs import REFS, TEAM

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(HERE), "writeup")
FIGS = ["fig_four.jpg", "fig_cn.jpg", "fig_window.jpg", "fig_ablation.jpg", "fig_sunmoon.png"]


def esc(s):
    """Plain text -> LaTeX (URLs become \\url{})."""
    s = html.unescape(s)
    parts = re.split(r"(https?://[^\s,;()]+[^\s,;().])", s)
    out = []
    for i, p in enumerate(parts):
        if i % 2:
            out.append(r"\url{" + p + "}")
            continue
        p = (p.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
              .replace("_", r"\_").replace("{", r"\{").replace("}", r"\}").replace("~", r"\textasciitilde{}")
              .replace("ü", r"\"u").replace("ö", r"\"o").replace("é", r"\'e"))
        p = re.sub(r"(\d)-(\d)", r"\1--\2", p)
        p = re.sub(r"\b([A-Z])\. (?=[A-Z])", r"\1.~", p)            # keep initials with surnames
        out.append(p)
    return "".join(out)


def write_inputs():
    with open(os.path.join(TEX, "team.tex"), "w") as f:
        f.write("% generated from team.json by make_latex.py -- edit team.json (or this file on Overleaf)\n")
        f.write("\\newcommand{\\TeamID}{%s}\n" % esc(TEAM["team_id"]))
        f.write("\\newcommand{\\Members}{%s}\n" % "\\ \\ /\\ \\ ".join(
            esc(f"{m['name']} ({m['id']})") for m in TEAM["members"]))
        f.write("\\newcommand{\\Contributions}{%s}\n" % esc(". ".join(TEAM["acknowledgements"]) + "."))
    with open(os.path.join(TEX, "refs.tex"), "w") as f:
        f.write("% generated from refs.py by make_latex.py; numbering = order in refs.py = poster numbering\n")
        f.write("\\begin{thebibliography}{99}\n\\setlength{\\itemsep}{0.5pt}\\setlength{\\parskip}{0pt}\n")
        for k, t in REFS:
            f.write("\\bibitem{%s} %s\n" % (k, esc(t)))
        f.write("\\end{thebibliography}\n")


def build():
    write_inputs()
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=TEX,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:]); sys.exit("pdflatex failed")
    log = open(os.path.join(TEX, "main.log"), errors="ignore").read()
    for pat in ("undefined", "Overfull \\\\hbox", "Citation"):
        hits = [l for l in log.splitlines() if re.search(pat, l)]
        if hits:
            print(f"{pat}: {len(hits)}", *hits[:4], sep="\n  ")
    tid = TEAM["team_id"]
    pdf = os.path.join(HERE, f"Team_{tid}_writeup.pdf")
    shutil.copy(os.path.join(TEX, "main.pdf"), pdf)
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
    ref_page = next(p for p in range(1, pages + 1) if re.search(r"^\s*5\.\s*References", subprocess.run(
        ["pdftotext", "-f", str(p), "-l", str(p), "-layout", pdf, "-"], capture_output=True, text=True).stdout, re.M))
    print(f"{pdf}: {pages} pages, {os.path.getsize(pdf) / 1e6:.1f} MB; References start on page {ref_page}")
    z = os.path.join(HERE, f"Team_{tid}_writeup_latex.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("main.tex", "team.tex", "refs.tex"):
            zf.write(os.path.join(TEX, f), f)
        for f in FIGS:
            zf.write(os.path.join(TEX, "figures", f), "figures/" + f)
    print(z)


if __name__ == "__main__":
    build()
