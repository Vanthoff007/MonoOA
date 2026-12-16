"""Convert a Markdown doc with Mermaid diagrams to PDF.

Needs: mermaid-cli (`mmdc`, npm @mermaid-js/mermaid-cli), Google Chrome or Chromium,
and the `markdown` Python package.

    .venv/bin/python code/tools/md_to_pdf.py docs/architecture.md docs/architecture.pdf
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 15pt; margin-top: 18px; border-bottom: 1px solid #bbb; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #eee; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
img { display: block; max-width: 100%; max-height: 120mm; margin: 10px auto; page-break-inside: avoid; }
hr { border: 0; border-top: 1px solid #ccc; margin: 16px 0; }
"""


def find_tool(names: list[str]) -> str:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    raise FileNotFoundError(f"none of these tools found on PATH: {names}")


def render_diagrams(src: Path, work: Path) -> Path:
    """Replace Mermaid blocks with SVG images. Returns the rewritten Markdown path."""
    out_md = work / src.name
    subprocess.run([find_tool(["mmdc"]), "-q", "-i", str(src), "-o", str(out_md),
                    "-e", "svg", "-b", "white"], check=True)
    return out_md


def to_html(md_path: Path) -> Path:
    text = md_path.read_text(encoding="utf-8")
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), md_path.stem)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    html = md_path.with_suffix(".html")
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style>"
                    f"</head><body>{body}</body></html>", encoding="utf-8")
    return html


def print_pdf(html: Path, pdf: Path) -> None:
    chrome = find_tool(["google-chrome", "chromium", "chromium-browser"])
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf.resolve()}", html.resolve().as_uri()],
                   check=True, capture_output=True)
    if not pdf.is_file():
        raise RuntimeError(f"Chrome did not write {pdf}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path)
    p.add_argument("pdf", type=Path)
    args = p.parse_args()
    if not args.src.is_file():
        raise FileNotFoundError(args.src)
    with tempfile.TemporaryDirectory() as tmp:
        print_pdf(to_html(render_diagrams(args.src, Path(tmp))), args.pdf)
    print(f"wrote {args.pdf} ({args.pdf.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
