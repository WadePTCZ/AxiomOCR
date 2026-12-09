"""python-pptx helpers: fonts (Latin + East Asian), markup text, bullets, tables, charts, formulas, footers."""
import re
from pathlib import Path
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
EQ_DIR = ROOT / "figs" / "eq"
EQ_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Microsoft JhengHei"
MONO = "Consolas"
NAVY, INK, SLATE, MUTED = "1F2A44", "1A202C", "4A5568", "718096"
SEAL, BLUE, TEAL, GREEN, AMBER = "B91C1C", "2B6CB0", "2C7A7B", "2F855A", "B7791F"
LIGHT, LINE, WHITE, PALE_RED, PALE_BLUE = "F4F6F9", "D9DEE7", "FFFFFF", "FBE3E3", "E3EEFA"
SW, SH = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def set_font(run, size=None, bold=None, color=None, name=FONT, italic=None):
    f = run.font
    if color:
        f.color.rgb = rgb(color)
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    f.name = name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", name if name != MONO else FONT)


_TOK = re.compile(r"(\*\*.+?\*\*|\{\{.+?\}\}|``.+?``)")


def add_runs(p, text, size, color, bold=False, name=FONT):
    """Markup: **bold**, {{accent red bold}}, ``monospace``."""
    for part in _TOK.split(text):
        if not part:
            continue
        r = p.add_run()
        if part.startswith("**"):
            r.text = part[2:-2]; set_font(r, size, True, color, name)
        elif part.startswith("{{"):
            r.text = part[2:-2]; set_font(r, size, True, SEAL, name)
        elif part.startswith("``"):
            r.text = part[2:-2]; set_font(r, size, bold, color, MONO)
        else:
            r.text = part; set_font(r, size, bold, color, name)


def _bullet(p, level=0, char="•", color=SEAL, indent=0.24):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent * (level + 1)))))
    pPr.set("indent", str(-int(Inches(indent))))
    c = etree.SubElement(pPr, qn("a:buClr")); s = etree.SubElement(c, qn("a:srgbClr")); s.set("val", color)
    bf = etree.SubElement(pPr, qn("a:buFont")); bf.set("typeface", "Arial")
    bc = etree.SubElement(pPr, qn("a:buChar")); bc.set("char", char)


def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align="l", anchor="t", line=1.12,
         space=5, name=FONT, margin=0.04, autofit=False):
    """paras: list of str or dict(t=..., size, color, bold, b=level(bullet), align, space)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin); tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    first = True
    for item in paras:
        d = item if isinstance(item, dict) else {"t": item}
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[d.get("align", align)]
        p.line_spacing = d.get("line", line)
        p.space_after = Pt(d.get("space", space))
        if "b" in d:
            _bullet(p, d["b"], char="•" if d["b"] == 0 else "–", color=SEAL if d["b"] == 0 else MUTED)
        add_runs(p, d["t"], d.get("size", size), d.get("color", color), d.get("bold", bold), d.get("name", name))
    return tb


def bullets(items, size=14, level=0):
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):
            out += bullets(it, size=size - 1, level=level + 1)
        else:
            out.append({"t": it, "b": level, "size": size})
    return out


def rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, lw=1.0):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line); s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def shape_text(s, t, size=12, color=INK, bold=False, align="c", anchor="m"):
    tf = s.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    lines = t.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        add_runs(p, ln, size, color, bold)


def picture(slide, path, x, y, w=None, h=None, align="c"):
    """Fit image inside (w, h) box keeping aspect; align horizontally in the box."""
    im = Image.open(path); iw, ih = im.size
    if w and h:
        s = min(w / iw, h / ih)
    elif w:
        s = w / iw
    else:
        s = h / ih
    pw, ph = iw * s, ih * s
    px = x + ((w - pw) / 2 if (w and align == "c") else ((w - pw) if (w and align == "r") else 0))
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(pw), Inches(ph))
    return pic, pw, ph


_EQN = [0]


def eq(slide, tex, x, y, fs=20, color="#1F2A44", max_w=None):
    """Render LaTeX (matplotlib mathtext) to a transparent PNG and place it at natural size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"
    _EQN[0] += 1
    path = EQ_DIR / f"eq_{_EQN[0]:03d}.png"
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=fs, color=color)
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    iw, ih = Image.open(path).size
    w_in, h_in = iw / 300, ih / 300
    if max_w and w_in > max_w:
        h_in *= max_w / w_in; w_in = max_w
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w_in), Inches(h_in))
    return w_in, h_in


def table(slide, rows, x, y, w, col_w=None, size=11, row_h=0.3, header_fill=NAVY, zebra=True,
          hl_rows=(), hl_cells=(), align=None, bold_first_col=False, hdr_size=None):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gs.table
    t.first_row = True; t.horz_banding = False
    tblPr = t._tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"     # "No Style, Table Grid"
    cw = col_w or [w / nc] * nc
    for j, c in enumerate(cw):
        t.columns[j].width = Inches(c)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if i == 0:
                fill, col, bold, sz = header_fill, WHITE, True, hdr_size or size
            else:
                fill = PALE_RED if i in hl_rows else (LIGHT if (zebra and i % 2 == 0) else WHITE)
                col, bold, sz = INK, (bold_first_col and j == 0), size
            if (i, j) in hl_cells:
                fill = PALE_RED
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(fill)
            tf = cell.text_frame; tf.word_wrap = True
            val = str(rows[i][j])
            for k, ln in enumerate(val.split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                a = (align[j] if align else ("l" if j == 0 else "c"))
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
                p.line_spacing = 1.0
                add_runs(p, ln, sz, col, bold)
            _cell_border(cell)
    return gs


def _cell_border(cell, color=LINE, w=6350):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = tcPr.find(qn(tag))
        if ln is None:
            ln = etree.SubElement(tcPr, qn(tag))
        ln.set("w", str(w))
        sf = etree.SubElement(ln, qn("a:solidFill")); c = etree.SubElement(sf, qn("a:srgbClr")); c.set("val", color)
    # schema order: borders must precede the fill element
    fill = tcPr.find(qn("a:solidFill"))
    if fill is not None:
        tcPr.remove(fill); tcPr.append(fill)


def bar_chart(slide, x, y, w, h, cats, series, colors, title=None, vmin=None, vmax=None, fmt='0.0', horizontal=False,
              legend=True, label_size=10, gap=60, overlap=-10):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        for p in ch.chart_title.text_frame.paragraphs:
            for r in p.runs:
                set_font(r, 12, True, INK)
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(10); ch.legend.font.name = FONT
    plot = ch.plots[0]; plot.gap_width = gap; plot.overlap = overlap
    plot.has_data_labels = True
    dl = plot.data_labels; dl.number_format = fmt; dl.number_format_is_linked = False
    dl.font.size = Pt(label_size); dl.font.name = FONT; dl.font.color.rgb = rgb(SLATE)
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for s, c in zip(plot.series, colors):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = rgb(c)
    va = ch.value_axis
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E2E8F0")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(10); va.tick_labels.font.color.rgb = rgb(MUTED); va.tick_labels.font.name = FONT
    va.tick_labels.number_format = fmt; va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(10.5); ca.tick_labels.font.color.rgb = rgb(SLATE); ca.tick_labels.font.name = FONT
    ca.format.line.color.rgb = rgb("CBD5E0"); ca.has_major_gridlines = False
    return ch
