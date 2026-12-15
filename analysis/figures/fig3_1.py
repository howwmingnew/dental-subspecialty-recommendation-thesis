"""圖 3.1 研究流程：六個方塊由上而下（⑤為目的二的系統原型，12/12 依 ChatGPT 全書評審補），虛線由④指回①與③。

內容依 ch3_研究方法.md「> （圖 3.1 內容：…）」。虛線上的說明把描述列的
四項回饋分給兩條線：補寫擴增語料、標籤複查屬資料準備（①）；底模選擇、
部署種子挑選屬模型（③）。
"""
from figstyle import FS, FS_SMALL, Canvas

W, H = 15.0, 11.2
BW = 7.0
BX = (W - BW) / 2
CX = W / 2
GAP = 0.6

STEPS = [
    ("資料準備（3.2 節）", 0.9),
    ("去除重複與切分：\n訓練 1,945、驗證 166、測試 542", 1.3),
    ("微調 TAIDE-12B：\nQLoRA、K+1、三個種子（3.3 節）", 1.3),
    (None, 2.05),        # ④ 另畫：章名＋分隔線＋兩行

    ("目的二：系統原型（3.9、4.7 節）：\n種子 201＋規則式問診＋病歷草稿", 1.3),
    ("附加實驗：問診後再分科（3.6 節）", 0.9),
]
FEEDBACK_TO_1 = "針對錯題補寫\n擴增語料、標籤複查\n（3.2.5 節）"
FEEDBACK_TO_3 = "模型選擇（底模）、\n部署種子挑選\n（3.2.5 節）"


STEP4_TITLE = "評估與比較（3.4、3.5、3.7 節）"
STEP4_LINES = "本研究模型效能評估（RQ1、RQ3）\n本機模型與商用模型比較（RQ2）"


def draw_step4(c, y0, h):
    patch = c.box(BX, y0, BW, h)
    title_h = 0.68
    c.text(CX, y0 + h - title_h / 2, STEP4_TITLE, fs=FS, inside=patch)
    sep = y0 + h - title_h
    c.ax.plot([BX + 0.3, BX + BW - 0.3], [sep, sep], color="black", lw=0.5,
              zorder=2.5)
    c.text(CX, y0 + (h - title_h) / 2, STEP4_LINES, fs=FS, inside=patch)


def main():
    c = Canvas(W, H)
    y = H - 0.15
    boxes = []
    for i, (label, h) in enumerate(STEPS):
        y0 = y - h
        if i:
            c.line([(CX, boxes[-1][0]), (CX, y)])
        if label is None:
            draw_step4(c, y0, h)
        else:
            c.box(BX, y0, BW, h, label, fs=FS)
        boxes.append((y0, y))          # (下緣, 上緣)
        y = y0 - GAP

    mid = [(b + t) / 2 for b, t in boxes]
    x_right, x_left = BX + BW, BX
    # ④ → ①：右側虛線
    xr = x_right + 0.55
    c.line([(x_right, mid[3] + 0.3), (xr, mid[3] + 0.3), (xr, mid[0]),
            (x_right, mid[0])], dashed=True)
    c.text(xr + 0.15, (mid[0] + mid[3]) / 2, FEEDBACK_TO_1, fs=FS_SMALL,
           ha="left")
    # ④ → ③：左側虛線
    xl = x_left - 0.55
    c.line([(x_left, mid[3] + 0.3), (xl, mid[3] + 0.3), (xl, mid[2]),
            (x_left, mid[2])], dashed=True)
    c.text(xl - 0.15, (mid[2] + mid[3]) / 2, FEEDBACK_TO_3, fs=FS_SMALL,
           ha="right")
    c.save("fig3_1")


if __name__ == "__main__":
    main()
