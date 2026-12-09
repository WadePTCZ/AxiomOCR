"""Small helper for Transformer-Fig.1-style block diagrams (matplotlib, coordinates in inches)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle

for f in (r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhbd.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]   # glyph-level fallback for math symbols
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

INK = "#1A202C"
# (fill, edge) per functional kind — same meaning in every figure
KIND = {
    "io":   ("#EDF0F4", "#4A5568"),   # input / output data
    "conv": ("#DCEBFA", "#2B6CB0"),   # convolution / backbone
    "attn": ("#FDE4CC", "#C05621"),   # attention / token mixer
    "ffn":  ("#DCF2E3", "#2F855A"),   # FFN / MLP
    "norm": ("#FFF3C4", "#B7791F"),   # normalisation / add
    "head": ("#E9DCF8", "#6B46C1"),   # heads, linear, softmax, decoding
    "orig": ("#FBE3E3", "#B91C1C"),   # ORIGINAL components of this study
    "proc": ("#E6F4F1", "#2C7A7B"),   # classical image processing
    "plain": ("#FFFFFF", "#718096"),
    "warn": ("#FFFFFF", "#B91C1C"),
}


class Box:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def top(self): return (self.x + self.w / 2, self.y + self.h)
    @property
    def bottom(self): return (self.x + self.w / 2, self.y)
    @property
    def left(self): return (self.x, self.y + self.h / 2)
    @property
    def right(self): return (self.x + self.w, self.y + self.h / 2)
    @property
    def center(self): return (self.x + self.w / 2, self.y + self.h / 2)

    def at(self, side, frac=0.5):
        if side == "top": return (self.x + self.w * frac, self.y + self.h)
        if side == "bottom": return (self.x + self.w * frac, self.y)
        if side == "left": return (self.x, self.y + self.h * frac)
        if side == "right": return (self.x + self.w, self.y + self.h * frac)
        raise ValueError(side)


class Fig:
    def __init__(self, w, h, dpi=220):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h), dpi=dpi)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")
        self.fig.patch.set_facecolor("white")

    def box(self, x, y, w, h, text="", kind="conv", fs=9.5, weight="normal", dashed=False, rs=0.07,
            tc=INK, lw=1.3, ha="center", zorder=3, family=None):
        fc, ec = KIND[kind]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}",
                                         fc=fc, ec=ec, lw=lw, ls=(0, (4, 2.5)) if dashed else "-", zorder=zorder))
        if text:
            tx = x + w / 2 if ha == "center" else x + 0.1
            self.ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight=weight, color=tc,
                         linespacing=1.3, zorder=zorder + 1, family=family)
        return Box(x, y, w, h)

    def group(self, x, y, w, h, label=None, kind="plain", fs=10, label_xy=None, dashed=True, alpha=0.35,
              weight="bold", lc=None, ha="left"):
        fc, ec = KIND[kind]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                         fc=fc, ec=ec, lw=1.2, alpha=alpha, zorder=1))
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                         fc="none", ec=ec, lw=1.2, ls=(0, (5, 3)) if dashed else "-", zorder=1.5))
        if label:
            lx, ly = label_xy if label_xy else (x + 0.1, y + h - 0.16)
            self.ax.text(lx, ly, label, ha=ha, va="center", fontsize=fs, fontweight=weight, color=lc or ec, zorder=2)
        return Box(x, y, w, h)

    def nx(self, x, y, text, fs=13):
        """Transformer-style 'N×' repetition label."""
        self.ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=5)

    def arrow(self, p, q, color="#2D3748", lw=1.3, ls="-", head=9, rad=0.0, zorder=2):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                          linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=zorder,
                                          shrinkA=0, shrinkB=0))

    def path(self, pts, color="#2D3748", lw=1.3, ls="-", head=9, zorder=2):
        """Orthogonal/polyline connector, arrow head on the last segment."""
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round")
        self.arrow(pts[-2], pts[-1], color=color, lw=lw, ls=ls, head=head, zorder=zorder)

    def line(self, pts, color="#2D3748", lw=1.3, ls="-", zorder=2):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder)

    def text(self, x, y, s, fs=9, ha="center", va="center", color=INK, weight="normal", style="normal",
             family=None, zorder=6, rotation=0, bbox=None):
        self.ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, fontweight=weight, fontstyle=style,
                     family=family, zorder=zorder, linespacing=1.3, rotation=rotation, bbox=bbox)

    def diamond(self, cx, cy, w, h, text, kind="orig", fs=9):
        fc, ec = KIND[kind]
        self.ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                                  closed=True, fc=fc, ec=ec, lw=1.3, zorder=3))
        self.ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4, linespacing=1.2)
        return Box(cx - w / 2, cy - h / 2, w, h)

    def plus(self, cx, cy, r=0.11, sym="+"):
        self.ax.add_patch(Circle((cx, cy), r, fc="white", ec=INK, lw=1.2, zorder=4))
        self.ax.text(cx, cy - 0.005, sym, ha="center", va="center", fontsize=11, color=INK, zorder=5)
        return Box(cx - r, cy - r, 2 * r, 2 * r)

    def legend(self, x, y, items, fs=8.5, dx=1.55):
        """items: list of (kind, label) drawn left->right starting at (x, y)."""
        for i, (k, lab) in enumerate(items):
            fc, ec = KIND[k]
            self.ax.add_patch(FancyBboxPatch((x + i * dx, y - 0.08), 0.22, 0.16, boxstyle="round,pad=0,rounding_size=0.03",
                                             fc=fc, ec=ec, lw=1.1, zorder=3))
            self.ax.text(x + i * dx + 0.3, y, lab, fontsize=fs, va="center", ha="left", color="#4A5568", zorder=3)

    def save(self, path):
        self.fig.savefig(path, dpi=self.fig.dpi, facecolor="white")
        plt.close(self.fig)
