"""Offline PDF text and hyperlink audit. Requires pypdf."""
from pathlib import Path
import re
from pypdf import PdfReader

here = Path(__file__).resolve().parent
pdf = PdfReader(here/'manuscript.pdf')
bib = (here/'references.bib').read_text()
md = (here/'manuscript.md').read_text()
pages = [p.extract_text() for p in pdf.pages]
urls = {a.get_object().get('/A',{}).get('/URI') for a in pdf.pages[-1]['/Annots']}
urls.discard(None)
assert urls==set(re.findall(r'url=\{([^}]+)',bib)) and len(urls)==12,urls
assert pages[-1].count('Wen-tau Yih')==2
assert len(re.findall(r'^\[\d+\]',pages[-1],re.M))==12
text=' '.join(' '.join(pages).split())
for phrase in ['Raghad Abed','Islamic University of Gaza','OpenAI Codex','no competing interests',
               'no external funding','Reproducibility and Code/Data Availability']:
    assert phrase.replace(' ','') in text.replace(' ',''),phrase
for i in range(1,7):
    assert f'Figure {i}.' in text
for i in range(1,8):
    assert f'Table {i}.' in text
for token in set(re.findall(r'\b\d+\.\d+\b',md.split('## References')[0])):
    assert token in text, token
assert '??' not in text and '<!--' not in text
print(len(pages),'pages, declarations, decimal values, captions, 12 references and 12 URL targets verified.')
