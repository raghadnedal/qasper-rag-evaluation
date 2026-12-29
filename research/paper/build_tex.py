import re
from pathlib import Path
s=Path("manuscript.md").read_text().split("## References")[0].strip().split("\n\n")
lines=[r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=24mm,headheight=14pt]{geometry}
\usepackage{graphicx,booktabs,xcolor}
\definecolor{ink}{HTML}{163955}
\definecolor{accent}{HTML}{126C70}
\usepackage[colorlinks=true,allcolors=accent]{hyperref}
\pdfstringdefDisableCommands{\def\color#1{}}
\hypersetup{pdfauthor={Raghad Abed},pdftitle={Comparative Evaluation of Retrieval Strategies in Retrieval-Augmented Generation for Scientific Question Answering}}
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}
\lhead{\footnotesize\color{ink}Scientific question answering}
\rhead{\footnotesize\color{ink}Independent research manuscript}
\cfoot{\small\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{1.5em}
\raggedbottom
\begin{document}
\thispagestyle{plain}
"""]
keys='rag qasper bm dpr rrf ce cite beir context judge bge minilm'.split()
def fmt(x):
    x=x.replace('%',r'\%').replace('&',r'\&').replace('−','−').replace('–','--')
    x=re.sub(r'\*\*(.*?)\*\*',lambda m:r'\textbf{'+m[1]+'}',x)
    return re.sub(r'\[(1[0-2]|[1-9])\]',lambda m:r'\cite{'+keys[int(m[1])-1]+'}',x)
for x in s:
    if x.startswith('# '):
        lines.append(r'{\centering\color{ink}\LARGE\bfseries '+x[2:]+r'\par}')
    elif x.startswith('**Raghad') or x.startswith('Independent Researcher'):
        lines.append(r'{\centering\small '+fmt(x)+r'\par}')
    elif x.startswith("Independent research"):
        lines.append(r'{\centering\small\color{accent} '+x+r'\par}')
    elif x.startswith('##'):
        sub=x.startswith('###')
        tag='subsection' if sub else ('section*' if x=='## Abstract' else 'section')
        lines.append('\\'+tag+r'{\color{ink}'+fmt(x.lstrip('# '))+'}')
    elif x.startswith('<!--'):lines.append(r'\clearpage')
    elif x.startswith('|'):
        rows=[[fmt(a.strip()) for a in row.strip('|').split('|')] for row in x.splitlines()]
        lines.append(r'{\centering\small\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.15}\begin{tabular}{@{}l'+'r'*(len(rows[0])-1)+r'@{}}\toprule')
        for i,row in enumerate(rows):
            lines.append(r'\midrule' if i==1 else ' & '.join(row)+r'\\')
        lines.append(r'\bottomrule\end{tabular}\par}')
    elif x.startswith('Table '):
        lines.append(r'{\small\color{ink}\bfseries '+fmt(x)+r'\par}\nopagebreak')
    elif x.startswith('!'):
        cap,f=re.match(r'!\[(.*?)\]\((.*?)\)',x).groups()
        height = "70" if "intervals" in f else "53" if "coverage" in f else "58"
        lines.append(r'{\centering\includegraphics[height='+height+r'mm,width=.94\linewidth,keepaspectratio]{'+f+r'}\par\small\color{ink}'+fmt(cap)+r'\par}')
    else:lines.append(fmt(x))
lines.append(r'\small\raggedright\setlength{\parskip}{2pt}\bibliographystyle{unsrt}\bibliography{references}\end{document}')
Path("manuscript.tex").write_text('\n\n'.join(lines)+'\n')
