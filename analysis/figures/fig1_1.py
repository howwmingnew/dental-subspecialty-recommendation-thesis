"""圖 1.1 研究架構：五個等寬方塊由上而下，右側寫各章目的。

內容依 ch1_緒論.md「> （圖 1.1 內容：…）」，文字照抄，只做換行。
"""
from figstyle import FS, FS_SMALL, Canvas

W, H = 15.0, 13.05
BX, BW = 0.15, 8.8            # 章節方塊左緣與寬（五個等寬）
CX = BX + BW / 2
TX = BX + BW + 0.45            # 右側說明文字左緣
GAP = 0.55                     # 方塊間距（放箭頭）

CHAPTERS = [
    ("第一章 緒論", 1.2,
     "說明背景與動機，提出兩個研究\n目的、RQ1 到 RQ3 與貢獻"),
    ("第二章 文獻探討", 1.2,
     "整理分科與問診的相關研究，\n比較本研究的設定（表 2.1）"),
    ("第三章 研究方法", 1.65,
     "交代資料與標註、模型、打分\n排序法與建議規則、比較對象、\n問診模擬、統計方法與系統實作"),
    ("第四章 實驗結果與討論", 5.4,
     "逐題回答研究問題，分析錯誤\n與敏感度"),
    ("第五章 結論", 1.2,
     "說明各項貢獻的結果與限度、\n實務意涵、限制與未來研究"),
]

UPPER = ["RQ1：分科成績\n與資源用量\n（4.1 節）",
         "RQ2：模型比較\n（4.2、4.3 節）",
         "RQ3：兩個建議\n（4.4 節）"]
LOWER = ["錯誤與敏感度\n（4.5 節）",
         "附加實驗：問診後再分科\n（4.6 節）",
         "系統原型實作結果\n（4.7 節）",
         "綜合討論\n（4.8 節）"]


def draw_ch4_cells(c, y_top):
    """第四章方塊內：上列三格、下列兩格。y_top 為章名列下緣。"""
    pad, gap = 0.2, 0.15
    x0, inner = BX + pad, BW - 2 * pad
    up_h, low_h = 1.6, 1.25
    up_y = y_top - up_h
    cw = (inner - 2 * gap) / 3
    for i, s in enumerate(UPPER):
        c.box(x0 + i * (cw + gap), up_y, cw, up_h, s, fs=FS_SMALL)
    lw = (inner - gap) / 2
    for i, s in enumerate(LOWER):
        row, col = divmod(i, 2)
        low_y = up_y - (row + 1) * (gap + low_h)
        c.box(x0 + col * (lw + gap), low_y, lw, low_h, s, fs=FS_SMALL)


def main():
    c = Canvas(W, H)
    y = H - 0.1
    prev_bottom = None
    for title, h, purpose in CHAPTERS:
        y0 = y - h
        if prev_bottom is not None:
            c.line([(CX, prev_bottom), (CX, y)])
        if title.startswith("第四章"):
            patch = c.box(BX, y0, BW, h)
            c.text(CX, y - 0.42, title, fs=FS + 0.5, inside=patch)
            draw_ch4_cells(c, y - 0.8)
        else:
            c.box(BX, y0, BW, h, title, fs=FS + 0.5)
        c.text(TX, y0 + h / 2, purpose, fs=FS, ha="left")
        prev_bottom = y0
        y = y0 - GAP
    c.save("fig1_1")


if __name__ == "__main__":
    main()
