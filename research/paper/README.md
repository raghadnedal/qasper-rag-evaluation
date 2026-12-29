# Independent manuscript • local review candidate

Read the [PDF](manuscript.pdf), [Markdown](manuscript.md) or [LaTeX](manuscript.tex).
See [reproducibility](reproducibility.md), [review responses](response.md),
[verification](verification.md) and [release checklist](release_checklist.md).
No publication, peer review or public deposit is claimed.

From research/paper, run the following commands with Python 3.12 and Tectonic 0.17.

```sh
python3 build_tex.py
tectonic manuscript.tex
python3 verify.py
```

The first step regenerates LaTeX from Markdown and overwrites direct edits to
manuscript.tex. Edit the Markdown body and the matching bibliography entries
in references.bib. Preserve Markdown page comments, citation numbering and
table layout. The small converter supports this manuscript's syntax only.
Tectonic runs BibTeX. Use `tectonic --only-cached manuscript.tex` for a cached
offline build. Alternatively use XeLaTeX, BibTeX and two more XeLaTeX passes.
The tracked PDF can be opened without building. Some Markdown readers open vector
figure links in a separate window.

Four figures use the original Phase 7 PDFs. Figures 1 and 5 use recall_depth.pdf and time_recall.pdf, rebuilt
from the same aggregate means by `python3 latency_figure.py`. The original plots remain archived. No model, credentials or raw test records are needed for
the manuscript build. See reproducibility.md for archive-dependent checks.

The [point-by-point response](response.md) describes changes since the first
manuscript. Optional PDF checks use `python3 check_pdf.py` with pypdf installed.
