"""論文圖共用設定：字型、尺寸、方塊與箭頭、存檔、版面檢查。

字型依學校規範（中文標楷體、英文與數字 Times New Roman）。matplotlib 3.6 起
font.family 給清單時會逐字回退：拉丁字母與數字用 Times New Roman，中文與全形
標點落到標楷體（DFKai-SB）。圖寬以 A4 直式內文寬 15 cm 為準，figsize 直接用
實際尺寸，不用 bbox_inches="tight"，所以圖裡標的 pt 就是印出來的 pt。
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import re  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

THESIS_DIR = Path(__file__).resolve().parents[2]
FIG_DIR = THESIS_DIR / "figures"
UPSTREAM = Path(os.environ.get("THESIS_DATA_ROOT", "."))

CM = 1 / 2.54
PAGE_W = 15.0          # cm，A4 直式內文寬
FS = 10.5              # 一般文字（pt）
FS_SMALL = 10.0        # 最小字級（pt），縮到 15 cm 仍 >= 10 pt
LW = 0.8               # 線寬（pt）
DPI = 300

# 類別順序同表 3.1；圖上顯示用全形斜線，資料檔內用半形
CATS = ["家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科", "齒顎矯正科",
        "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務", "OTHER"]
CAT_LABELS = [c.replace("/", "／") for c in CATS]


PT = 2.54 / 72          # 1 pt 換成 cm
CJK_MID = 0.28         # 標楷體字身中線約在基線上方 0.28 em（實測調整）


def apply_style():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DFKai-SB"],
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.unicode_minus": True,
        "axes.linewidth": LW,
        "lines.linewidth": LW,
        "xtick.major.width": LW,
        "ytick.major.width": LW,
        "svg.fonttype": "path",
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
    })


# ---------------- 流程圖畫布（座標單位：cm，原點在左下） ----------------

class Canvas:
    """以 cm 為座標的白底畫布，記錄方塊與文字供事後檢查。"""

    def __init__(self, width_cm, height_cm):
        apply_style()
        self.w, self.h = width_cm, height_cm
        self.fig = plt.figure(figsize=(width_cm * CM, height_cm * CM))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width_cm)
        self.ax.set_ylim(0, height_cm)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.boxed = []   # (text, patch)：文字必須在方塊內
        self.free = []    # 不在方塊內的文字（箭頭標籤等）

    def box(self, x, y, w, h, text="", fs=FS, lw=LW, dashed=False,
            weight="normal", ha="center", linespacing=1.35):
        """左下角 (x, y)、寬 w、高 h 的方塊；text 置中。"""
        patch = Rectangle((x, y), w, h, facecolor="white", edgecolor="black",
                          lw=lw, linestyle="--" if dashed else "-", zorder=2)
        self.ax.add_patch(patch)
        if text:
            tx = x + w / 2 if ha == "center" else x + 0.2
            self.text(tx, y + h / 2, text, fs=fs, ha=ha, inside=patch,
                      linespacing=linespacing, weight=weight)
        return patch

    def text(self, x, y, s, fs=FS, ha="center", inside=None,
             linespacing=1.35, **kw):
        """多行文字：每行固定行距（linespacing × 字級），整塊垂直置中於 y。

        matplotlib 內建多行會依各行字形高度調行距，中英混排時行距不一，
        所以逐行各放一個 Text，以基線定位。
        """
        lines = s.split("\n")
        dy = linespacing * fs * PT
        mid = (len(lines) - 1) / 2
        out = []
        for i, line in enumerate(lines):
            base = y + (mid - i) * dy - CJK_MID * fs * PT
            if "$" in line:
                t = self._rich_line(x, base, line, fs, ha, kw)
            else:
                t = self.ax.text(x, base, line, ha=ha, va="baseline",
                                 fontsize=fs, zorder=3, **kw)
            if inside is not None:
                self.boxed.append((t, inside))
            else:
                self.free.append(t)
            out.append(t)
        return out

    def _rich_line(self, x, base, line, fs, ha, kw):
        """中文與 $數學式$ 混排的一行。

        mathtext 字串裡的中文不會字型回退（會變方塊），所以拆成多段，
        各自用 Text 畫、量寬度後依序排在同一條基線上。
        """
        parts = [p for p in re.split(r"(\$[^$]+\$)", line) if p]
        r = self.fig.canvas.get_renderer()
        px_to_cm = 2.54 / self.fig.dpi
        space = 0.25 * fs * PT
        segs, widths, gaps = [], [], []
        for j, p in enumerate(parts):
            lead = p[0].isspace() and j > 0
            txt = p if p.startswith("$") else p.strip()
            gaps.append(space if (lead or (j and parts[j - 1][-1].isspace()))
                        else 0.0)
            t = self.ax.text(0, base, txt, ha="left", va="baseline",
                             fontsize=fs, zorder=3, **kw)
            segs.append(t)
            widths.append(t.get_window_extent(r).width * px_to_cm)
        total = sum(widths) + sum(gaps)
        cur = x - total / 2 if ha == "center" else (
            x - total if ha == "right" else x)
        for t, w, g in zip(segs, widths, gaps):
            cur += g
            t.set_x(cur)
            cur += w
        return _RichLine(segs, line)

    def line(self, pts, dashed=False, arrow=True, gap_at=None, z=1):
        """折線 pts=[(x,y),...]；arrow=True 時終點畫箭頭。

        gap_at：[(x, y, 'h'|'v')]，在該點把本線遮斷一小段（跨線處理）；
        從上面跨過去的那條線要給較大的 z。
        """
        ls = (0, (4, 2.5)) if dashed else "-"
        xs, ys = zip(*pts)
        if arrow:
            # 最後一段末端 0.22 cm 畫成實線箭頭，避免虛線箭頭頭部斷裂
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            seg = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            k = max(0.0, (seg - 0.22) / seg) if seg else 0
            hx, hy = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
            body = list(pts[:-1]) + [(hx, hy)]
            bx, by = zip(*body)
            self.ax.plot(bx, by, color="black", lw=LW, linestyle=ls,
                         solid_capstyle="butt", zorder=z)
            self.ax.annotate("", xy=(x1, y1), xytext=(hx, hy),
                             arrowprops=dict(arrowstyle="-|>", lw=LW,
                                             color="black", shrinkA=0,
                                             shrinkB=0, mutation_scale=7),
                             zorder=4)
        else:
            self.ax.plot(xs, ys, color="black", lw=LW, linestyle=ls,
                         solid_capstyle="butt", zorder=z)
        for gx, gy, orient in gap_at or []:
            d = 0.12
            seg = ([gx - d, gx + d], [gy, gy]) if orient == "h" else \
                  ([gx, gx], [gy - d, gy + d])
            self.ax.plot(*seg, color="white", lw=LW * 4, zorder=z + 0.5,
                         solid_capstyle="butt")

    def save(self, stem):
        check_layout(self.fig, self.boxed, self.free)
        save(self.fig, stem)


class _RichLine:
    """把一行裡的多段 Text 當成一個單位做版面檢查。"""

    def __init__(self, segs, source):
        self.segs, self.source = segs, source

    def get_window_extent(self, renderer):
        return Bbox.union([t.get_window_extent(renderer) for t in self.segs])

    def get_text(self):
        return self.source


# ---------------- 存檔與檢查 ----------------

def save(fig, stem):
    FIG_DIR.mkdir(exist_ok=True)
    png = FIG_DIR / f"{stem}.png"
    svg = FIG_DIR / f"{stem}.svg"
    fig.savefig(png, dpi=DPI)
    fig.savefig(svg)
    w, h = fig.get_size_inches()
    print(f"saved {png.name} ({w / CM:.1f} x {h / CM:.1f} cm, "
          f"{round(w * DPI)} x {round(h * DPI)} px) and {svg.name}")
    plt.close(fig)


def _extent(artist, renderer):
    return artist.get_window_extent(renderer)


def check_layout(fig, boxed, free, margin_px=2.0):
    """檢查：文字在自己的方塊內、文字彼此不重疊、全部在畫布內。

    有問題就丟 AssertionError（fail loud），不默默存出切字的圖。
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    problems = []
    texts = [t for t, _ in boxed] + list(free)
    for t, patch in boxed:
        tb, pb = _extent(t, r), _extent(patch, r)
        if not (tb.x0 >= pb.x0 + margin_px and tb.x1 <= pb.x1 - margin_px and
                tb.y0 >= pb.y0 + margin_px and tb.y1 <= pb.y1 - margin_px):
            problems.append(f"文字超出方塊：{t.get_text()!r}")
    for t in texts:
        tb = _extent(t, r)
        if tb.x0 < 0 or tb.y0 < 0 or tb.x1 > fw or tb.y1 > fh:
            problems.append(f"文字超出畫布：{t.get_text()!r}")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if _extent(a, r).overlaps(_extent(b, r)):
                problems.append(f"文字重疊：{a.get_text()!r} × {b.get_text()!r}")
    if problems:
        raise AssertionError("版面檢查失敗：\n" + "\n".join(problems))
    print(f"layout check ok：{len(texts)} 段文字")


def check_figure_texts(fig, ignore=()):
    """一般圖表（座標軸）用：所有可見文字在畫布內、彼此不重疊。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    texts = [t for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t not in ignore]
    problems = []
    for t in texts:
        tb = t.get_window_extent(r)
        if tb.x0 < -0.5 or tb.y0 < -0.5 or tb.x1 > fw + 0.5 or tb.y1 > fh + 0.5:
            problems.append(f"文字超出畫布：{t.get_text()!r}")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            rot = a.get_rotation()
            if rot and rot == b.get_rotation():
                hit = _rotated_overlap(a, b, rot, r)
            else:
                # 外框各放大 1.5 px（約 0.04 cm），貼在一起看起來像連字也算重疊
                hit = a.get_window_extent(r).padded(1.5).overlaps(
                    b.get_window_extent(r).padded(1.5))
            if hit:
                problems.append(f"文字重疊：{a.get_text()!r} × {b.get_text()!r}")
    if problems:
        raise AssertionError("版面檢查失敗：\n" + "\n".join(problems))
    print(f"layout check ok：{len(texts)} 段文字")


def _rotated_overlap(a, b, deg, renderer):
    """兩段同角度旋轉文字是否重疊（斜放的刻度標籤用）。

    旋轉文字的水平外框一定互相重疊，不能拿來判斷；改在文字自己的座標系
    （沿字的方向 u、垂直方向 n）比較兩個長方形。
    """
    th = np.deg2rad(deg)
    u = np.array([np.cos(th), np.sin(th)])
    n = np.array([-np.sin(th), np.cos(th)])

    def rect(t):
        w, h, _ = renderer.get_text_width_height_descent(
            t.get_text(), t.get_fontproperties(), ismath=False)
        corners = t.get_window_extent(renderer)
        c = np.array([(corners.x0 + corners.x1) / 2,
                      (corners.y0 + corners.y1) / 2])
        return c, w, h

    (ca, wa, ha), (cb, wb, hb) = rect(a), rect(b)
    d = cb - ca
    return (abs(d @ u) < (wa + wb) / 2) and (abs(d @ n) < (ha + hb) / 2)
