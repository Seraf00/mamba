"""Check paper3_srep/main.tex against the Scientific Reports limits.

Usage: python scripts/yolo/check_srep_limits.py

Also confirms that every number in the journal version appears in the Elsevier version
it was cut from (paper3/ text and tables), so that shortening introduces no new figures.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SREP = ROOT / 'paper3_srep'
FULL = ROOT / 'paper3'
WORD = r'[A-Za-z0-9][A-Za-z0-9.\-]*'


def strip(tex):
    tex = re.sub(r'(?<!\\)%.*', '', tex)
    tex = re.sub(r'\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}', ' ', tex, flags=re.S)
    tex = re.sub(r'\\(input|cite|ref|label|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}', ' ', tex)
    return re.sub(r'\\[a-zA-Z]+', ' ', tex)


def words(tex):
    return len(re.findall(WORD, strip(tex)))


def between(tex, start, end):
    return tex[tex.index(start):tex.index(end)]


def numbers(tex):
    return set(re.findall(r'\d+(?:\.\d+)?', re.sub(r'\\(cite|ref|label|input|url)\{[^}]*\}', ' ', tex)))


def main():
    tex = (SREP / 'main.tex').read_text(encoding='utf-8')
    body = tex[tex.index(r'\begin{document}'):]
    title = re.search(r'\\title\[[^\]]*\]\{(.*?)\}\n', body, flags=re.S)[1]
    abstract = re.search(r'\\abstract\{(.*?)\}\n', body, flags=re.S)[1]
    main_text = between(body, r'\section{Introduction}', r'\section{Methods}')
    tables = re.findall(r'\\input\{tables/', body)
    figures = re.findall(r'\\begin\{figure\}', body)
    cited = sorted({k.strip() for g in re.findall(r'\\cite\{([^}]*)\}', body) for k in g.split(',')})
    bib = (SREP / 'references.bib').read_text(encoding='utf-8')
    missing = [k for k in cited if not re.search(r'@\w+\{' + re.escape(k) + ',', bib)]
    captions = re.findall(r'\\caption\{(.*?)\}\n\\label\{fig', body, flags=re.S)

    checks = [
        ('title words', words(title), 20),
        ('abstract words', words(abstract), 200),
        ('main text words', words(main_text), 4500),
        ('display items', len(tables) + len(figures), 8),
        ('references', len(cited), 60),
        ('longest figure legend words', max(words(c) for c in captions), 350),
        ('keywords', len(re.search(r'\\keywords\{(.*?)\}', body)[1].split(',')), 6),
        ('footnotes', len(re.findall(r'\\footnote\b', body)), 0),
        ('references missing from bib', len(missing), 0),
    ]
    ok = True
    for name, value, limit in checks:
        passed = value <= limit
        ok &= passed
        print(f'{"ok  " if passed else "OVER"} {name}: {value} (limit {limit})')
    if missing:
        print('  missing:', missing)

    old = ''.join(p.read_text(encoding='utf-8') for p in [*(FULL / 'sections').glob('*.tex'), *(FULL / 'tables').glob('*.tex'), FULL / 'main.tex'])
    new_text = re.sub(r'\\TODO\{[^}]*\}', ' ', body)
    new_numbers = sorted(numbers(new_text) - numbers(old))
    print('numbers absent from the full version:', new_numbers or 'none')
    print('open TODO markers:', len(re.findall(r'\\TODO\{', body)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
