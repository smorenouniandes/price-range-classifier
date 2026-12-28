"""Convierte docs/REPORTE.md a un HTML estilado para impresión (docs/_reporte.html).

Uso efímero (no es dependencia del proyecto):
    uv run --with markdown python docs/_md_to_html.py
"""

import markdown

with open("docs/REPORTE.md", encoding="utf-8") as f:
    md_text = f.read()

body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code", "toc", "sane_lists"],
)

CSS = """
@page { size: A4; margin: 18mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif;
  font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; max-width: 100%;
}
h1 { font-size: 20pt; color: #0b3d5c; border-bottom: 3px solid #0b3d5c;
     padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 14pt; color: #0b3d5c; margin-top: 22px;
     border-bottom: 1px solid #cdd8e0; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #205a7d; margin-top: 16px; page-break-after: avoid; }
p, li { font-size: 10.5pt; }
code { background: #f1f3f5; padding: 1px 4px; border-radius: 3px;
       font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 9.2pt; }
pre { background: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 6px;
      padding: 10px 12px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.8pt; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.6pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #cdd8e0; padding: 5px 8px; text-align: left; }
th { background: #eaf2f8; color: #0b3d5c; font-weight: 600; }
tr:nth-child(even) td { background: #f7fafc; }
a { color: #1a6fb0; word-break: break-all; }
strong { color: #0b3d5c; }
hr { border: none; border-top: 1px solid #dde3e8; margin: 18px 0; }
"""

html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Reporte de sustentación — Clasificador de rango de precio</title>
<style>{CSS}</style></head>
<body>{body}</body></html>"""

with open("docs/_reporte.html", "w", encoding="utf-8") as f:
    f.write(html)

print("HTML generado: docs/_reporte.html")
