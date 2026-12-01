"""Rebuild the offline editor from the checked-in interface and ink data."""

from pathlib import Path

root = Path(__file__).resolve().parent
template = (root / 'src/template.html').read_text(encoding='utf-8')
ink = (root / 'src/ink-data.json').read_text(encoding='utf-8')
code = (root / 'src/editor.js').read_text(encoding='utf-8')
(root / 'editor.html').write_text(template.replace('/*__TINTA__*/', ink).replace('/*__CODIGO__*/', code.strip()), encoding='utf-8')
