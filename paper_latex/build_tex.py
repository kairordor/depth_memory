#!/usr/bin/env python3
"""Render one of our reportlab report builders (paper_full_vN/build_pdf.py) as a LaTeX paper and zip it (Claude, 2026-12-22, jem's request).
Runs the builder's own content (everything before '# ================= build', i.e. data loading + story()) with P/E/sec/sub/fig/tab replaced by
LaTeX emitters, so the LaTeX paper has exactly the text, numbers, equations, tables and figures of the PDF report. Read-only on results and on the
builder; writes only paper_latex/<name>/ and paper_latex/<name>.zip. Compiles with lualatex (TinyTeX in ~/.TinyTeX; binaries in ~/.local/bin).
Usage: ~/venvs/report/bin/python paper_latex/build_tex.py paper_full_v4/build_pdf.py v4   [--no-compile]"""
import sys,re,shutil,subprocess,os,zipfile,datetime
from pathlib import Path
H=Path(__file__).resolve().parent;SRC=Path(sys.argv[1]).resolve();NAME=sys.argv[2];OUT=H/NAME;FIG=OUT/'figs'
if OUT.exists():shutil.rmtree(OUT)
FIG.mkdir(parents=True)
code=SRC.read_text().split('# ================= build (two passes)')[0];ns=dict(__file__=str(SRC),__name__='story_src');cwd=os.getcwd();os.chdir(SRC.parent.parent)
exec(compile(code,str(SRC),'exec'),ns);os.chdir(cwd);ns['reset']()
CITED=[];SP={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
TAG={'<b>':r'\textbf{','<i>':r'\emph{','<sub>':r'\textsubscript{','<super>':r'\textsuperscript{','<sup>':r'\textsuperscript{','<tt>':r'\texttt{','<br/>':r'\\'}
def tok(t):
 k=t[2:-2]
 if k.startswith('r:'):
  ks=[x.strip() for x in k[2:].split(',')]
  for x in ks:
   if x not in CITED:CITED.append(x)
  return r'\cite{'+','.join(ks)+'}'
 if k.startswith('fig:'):return r'Fig.~\ref{fig:'+k[4:]+'}'
 if k.startswith('tab:'):return r'\ref{tab:'+k[4:]+'}'
 if k.startswith('sec:'):return r'\ref{sec:'+k[4:]+'}'
 return r'\ref{eq:'+(k[3:] if k.startswith('eq:') else k)+'}'
def tx(s):
 out=[]
 for part in re.split(r'(\[\[[^\]]+\]\]|<[^>]+>|&[a-z]+;)',str(s)):
  if not part:continue
  if part.startswith('[['):out.append(tok(part))
  elif part in TAG:out.append(TAG[part])
  elif re.fullmatch(r'</[a-z]+>',part):out.append('}')
  elif part.startswith('&') and part.endswith(';'):out.append({'&lt;':'<','&gt;':'>','&amp;':r'\&'}.get(part,part))
  else:out.append(''.join(SP.get(c,c) for c in part).replace('"',"''"))
 return ''.join(out)
S=ns;st=lambda n:S[n]
TITLE={}
def P(t,s=None):
 s=s or st('B')
 for n in ['T','AU','AF','AB','KW']:
  if s is st(n):TITLE[n]=t;return None
 if s is st('REF'):return None
 if s is st('H1'):return None if t=='References' else '\\section*{'+tx(t)+'}\n'
 if s is st('H3'):return '\\paragraph{'+tx(t)+'}'
 if s is st('PART'):return '\\begin{center}\\large\\bfseries '+tx(t)+'\\end{center}\n'
 if s is st('BOX'):return '\\par\\noindent\\fcolorbox{black!35}{black!5}{\\parbox{\\dimexpr\\linewidth-2\\fboxsep-2\\fboxrule}{\\small '+tx(t)+'}}\\par\n'
 return tx(t)+'\n'
def sec(title,key):return '\\section{'+tx(title)+'}\\label{sec:'+key+'}\n'
def sub(title,key):return '\\subsection{'+tx(title)+'}\\label{sec:'+key+'}\n'
def E(tex,label,fs=11):
 body=tex.strip()
 if r'\\' in body:body='\\begin{gathered}'+body+'\\end{gathered}'
 return '\\begin{equation}\\adjustbox{max width=\\dimexpr\\linewidth-2.6em\\relax}{$\\displaystyle '+body+'$}\\label{eq:'+label+'}\\end{equation}\n'
NF=[0]
def fig(path,cap,key):
 NF[0]+=1;p=Path(path);dst=f'fig{NF[0]:02d}_{p.name}';shutil.copy(p,FIG/dst)
 return '\\begin{figure}[H]\\centering\\includegraphics[width=\\linewidth]{figs/'+dst+'}\\caption{'+tx(cap)+'}\\label{fig:'+key+'}\\end{figure}\n'
def tab(rows,cap,widths,key,head=1):
 tot=sum(widths);n=len(widths)
 spec=''.join(('>{\\raggedright\\arraybackslash}' if j==0 else '>{\\centering\\arraybackslash}')+'p{\\dimexpr %.4f\\linewidth-2\\tabcolsep\\relax}'%(w/tot) for j,w in enumerate(widths))
 L=['\\begin{table}[H]\\centering\\caption{'+tx(cap)+'}\\label{tab:'+key+'}','{\\scriptsize\\setlength\\tabcolsep{2pt}\\renewcommand\\arraystretch{1.05}','\\begin{tabular}{'+spec+'}\\toprule']
 for i,r in enumerate(rows):
  L.append(' & '.join(tx(c) for c in r)+r' \\'+(' \\midrule' if i==head-1 else ''))
 L+=['\\bottomrule\\end{tabular}}\\end{table}'];return '\n'.join(L)+'\n'
for k,v in dict(P=P,sec=sec,sub=sub,E=E,fig=fig,tab=tab,FrameBreak=lambda:None,NextPageTemplate=lambda *a:None).items():S[k]=v
body=''.join(x for x in S['story']() if isinstance(x,str))
bib='\\begin{thebibliography}{99}\\small\n'+'\n'.join('\\bibitem{'+k+'} '+tx(S['REFS'][k]) for k in CITED)+'\n\\end{thebibliography}\n'
pre=r'''\documentclass[10pt,twocolumn,a4paper]{article}
\usepackage[a4paper,margin=15mm,columnsep=6mm]{geometry}
\usepackage{amsmath,mathtools}\usepackage{fontspec}\usepackage{unicode-math}
\directlua{luaotfload.add_fallback("fb",{"DejaVuSerif:mode=node;","DejaVuSans:mode=node;"})}
\setmainfont{STIXTwoText}[Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic,RawFeature={fallback=fb}]
\setmathfont{STIXTwoMath-Regular.otf}
\usepackage{graphicx,adjustbox,booktabs,array,float,xcolor}\usepackage[font=footnotesize,labelfont=bf,labelsep=period]{caption}
\usepackage{cite}\usepackage[hidelinks]{hyperref}
\renewcommand{\figurename}{Fig.}\setlength{\parskip}{2pt}\setlength{\parindent}{0pt}\sloppy
\setcounter{secnumdepth}{2}\renewcommand{\paragraph}[1]{\par\smallskip\noindent\emph{#1}\par}
\begin{document}
'''
title=r'''\twocolumn[{\centering{\Large\bfseries %s\par}\vspace{6pt}{\large %s\par}\vspace{2pt}{\small\emph{%s}\par}\vspace{8pt}
\begin{minipage}{0.94\textwidth}\small %s\par\vspace{4pt}\footnotesize %s\end{minipage}\vspace{12pt}}]
'''%(tx(TITLE['T']),tx(TITLE['AU']),tx(TITLE['AF']),tx(TITLE['AB']),tx(TITLE['KW']))
(OUT/'main.tex').write_text(pre+title+body+bib+'\\end{document}\n')
(OUT/'README.txt').write_text(f"LaTeX version of {SRC.parent.name}/{SRC.name}, generated {datetime.date.today()} by paper_latex/build_tex.py.\nCompile: lualatex main.tex (twice). Needs fontspec, unicode-math, STIX Two fonts (stix2-otf) and DejaVu fonts (fallback for rare glyphs).\nOverleaf: set the compiler to LuaLaTeX.\n")
print('wrote',OUT/'main.tex','figures',NF[0],'citations',len(CITED))
if '--no-compile' not in sys.argv:
 env=dict(os.environ,PATH=str(Path.home()/'.local/bin')+':'+os.environ['PATH'])
 for i in range(2):r=subprocess.run(['lualatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=OUT,env=env,capture_output=True,text=True)
 log=(OUT/'main.log').read_text(errors='replace');print('lualatex exit',r.returncode,'| errors',log.count('\n! '),'| undefined refs',len(re.findall(r'undefined',log)),'| overfull',log.count('Overfull'),'| missing glyphs',log.count('Missing character'))
 if r.returncode:print(r.stdout[-3000:]);sys.exit(1)
 z=H/f'{NAME}.zip'
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
  for p in [OUT/'main.tex',OUT/'main.pdf',OUT/'README.txt',*sorted(FIG.iterdir())]:f.write(p,f'{NAME}/'+str(p.relative_to(OUT)))
 print('zip',z,round(z.stat().st_size/1e6,1),'MB')
