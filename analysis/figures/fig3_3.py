"""圖 3.3 打分排序示意：輸入分出 9 條線各接一個類別與分數 s(c)，
9 個分數匯入 softmax，輸出比例並排序，標出第一、第二建議。

內容依 ch3_研究方法.md「> （圖 3.3 內容：…）」與式 (3)、(4)；類別順序同表 3.1。
不放數字（表 3.3 的數字是示意，不是模型輸出）。
"""
from figstyle import CAT_LABELS, FS, FS_SMALL, Canvas

W, H = 15.0, 8.85
ROW_H, ROW_GAP = 0.66, 0.24
TOP = H - 0.75                       # 第一個類別方塊的上緣

IN_X, IN_W = 0.1, 2.7                # 輸入方塊
CAT_X, CAT_W = 3.75, 3.55            # 類別方塊
SM_X, SM_W = 8.75, 1.75              # softmax 方塊
OUT_X, OUT_W = 11.35, 3.55           # 排序與建議


def main():
    c = Canvas(W, H)
    n = len(CAT_LABELS)
    rows = [TOP - i * (ROW_H + ROW_GAP) - ROW_H / 2 for i in range(n)]
    y_mid = (rows[0] + rows[-1]) / 2
    span_top = rows[0] + ROW_H / 2
    span_bot = rows[-1] - ROW_H / 2

    c.box(IN_X, y_mid - 0.9, IN_W, 1.8, "系統提示\n＋主訴\n＋「科別：」")
    c.text(CAT_X + CAT_W / 2, span_top + 0.35, "類別 $c$", fs=FS_SMALL)
    c.text((CAT_X + CAT_W + SM_X) / 2, span_top + 0.35, "分數 $s(c)$",
           fs=FS_SMALL)

    fan_x = IN_X + IN_W + 0.35
    c.line([(IN_X + IN_W, y_mid), (fan_x, y_mid)], arrow=False)
    for label, y in zip(CAT_LABELS, rows):
        c.line([(fan_x, y_mid), (CAT_X, y)])
        c.box(CAT_X, y - ROW_H / 2, CAT_W, ROW_H, label, fs=FS_SMALL)
        c.line([(CAT_X + CAT_W, y), (SM_X, y)])

    c.box(SM_X, span_bot, SM_W, span_top - span_bot, "softmax")

    # 輸出：比例 q(c) 排序 → 第一、第二建議
    c.line([(SM_X + SM_W, y_mid), (OUT_X, y_mid)])
    c.text((SM_X + SM_W + OUT_X) / 2, y_mid + 0.3, "$q(c)$", fs=FS_SMALL)
    c.box(OUT_X, y_mid - 0.6, OUT_W, 1.2, "比例 $q(c)$\n由大到小排序", fs=FS)
    ox = OUT_X + OUT_W / 2
    c.line([(ox, y_mid + 0.6), (ox, y_mid + 1.35)])
    c.box(OUT_X, y_mid + 1.35, OUT_W, 1.2, "第一建議\n（$q(c)$ 最大）", fs=FS)
    c.line([(ox, y_mid - 0.6), (ox, y_mid - 1.35)])
    c.box(OUT_X, y_mid - 2.55, OUT_W, 1.2, "第二建議\n（$q(c)$ 第二大）", fs=FS)
    c.save("fig3_3")


if __name__ == "__main__":
    main()
