"""Turn report.md into report.pdf (A4) with the two figures, using only matplotlib.

Usage:  python make_report_pdf.py
Handles the small Markdown subset used in report.md: a title line, ## headings, paragraphs,
- bullets, | tables |, **bold** / `code` markers (stripped), and "Figure N: `path`" lines,
which are followed by the image itself.
"""
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

W, H = 8.27, 11.69          # A4 in inches
LEFT, TOP, BOTTOM = 0.08, 0.95, 0.05
BODY, LINE = 9.0, 0.0145    # font size, line height (fraction of page)
WRAP = 104                  # characters per body line


def clean(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = s.replace("`", "")
    return s.replace("$", r"\$")  # matplotlib would treat $..$ as math


class Doc:
    def __init__(self, path):
        self.pdf = PdfPages(path)
        self.fig, self.y, self.pages = None, 0.0, 0
        self.new_page()

    def new_page(self):
        if self.fig is not None:
            self.footer()
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(W, H))
        self.y = TOP
        self.pages += 1

    def footer(self):
        self.fig.text(0.5, 0.025, str(self.pages), ha="center", fontsize=8, color="gray")

    def need(self, h):
        if self.y - h < BOTTOM:
            self.new_page()

    def text(self, s, size=BODY, weight="normal", family="sans-serif", x=LEFT, line=LINE):
        self.need(line)
        self.fig.text(x, self.y, s, fontsize=size, weight=weight, family=family, va="top")
        self.y -= line

    def para(self, s, indent=""):
        lines = textwrap.wrap(clean(s), WRAP - len(indent), subsequent_indent=" " * len(indent))
        for i, ln in enumerate(lines):
            self.text((indent if i == 0 else "") + ln)
        self.y -= LINE * 0.35

    def table(self, rows):
        rows = [[clean(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows]
        rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for k, r in enumerate(rows):
            s = "  ".join(c.ljust(widths[i]) for i, c in enumerate(r))
            self.text(s, size=7.6, family="monospace", weight="bold" if k == 0 else "normal", line=LINE * 0.9)
        self.y -= LINE * 0.5

    def image(self, path, width=0.62):
        img = mpimg.imread(path)
        h = width * (img.shape[0] / img.shape[1]) * (W / H)
        self.need(h + 0.01)
        ax = self.fig.add_axes([LEFT + (0.84 - width) / 2, self.y - h, width, h])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h + 0.015

    def close(self):
        self.footer()
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.pdf.close()
        return self.pages


def main(src="report.md", out="report.pdf"):
    text = re.sub(r"<!--.*?-->", "", open(src, encoding="utf-8").read(), flags=re.S)
    lines = text.splitlines()
    doc = Doc(out)
    doc.text(clean(lines[0]), size=15, weight="bold", line=LINE * 1.8)
    i, para = 1, []

    def flush():
        if para:
            doc.para(" ".join(para))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            flush()
        elif ln.startswith("## "):
            flush()
            doc.y -= LINE * 0.4
            doc.need(LINE * 3)
            doc.text(clean(ln[3:]), size=12, weight="bold", line=LINE * 1.5)
        elif ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            doc.table(rows)
            continue
        elif ln.startswith("- "):
            flush()
            doc.para(ln[2:], indent="•  ")
        elif m := re.match(r"Figure \d+: `([^`]+)`", ln):
            flush()
            doc.para(ln)
            doc.image(m.group(1))
        else:
            para.append(ln.strip())
        i += 1
    flush()
    print(f"wrote {out}: {doc.close()} pages")


if __name__ == "__main__":
    main()
