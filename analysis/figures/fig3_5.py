"""圖 3.5 問診與病歷草稿的整合流程。

內容依 ch3_研究方法.md「> （圖 3.5 內容：…）」。主幹由上而下：
主訴 → 分科打分 → 判斷第一建議 → 結構化問診 → 確認頁 → 病歷草稿（程式組裝／現病史）→ 醫師端。
「否」分到右側櫃檯方塊；急症提示以虛線掛在問診右側。
"""
from figstyle import FS_SMALL, Canvas

W, H = 15.0, 14.4
MX, MW = 0.3, 8.6              # 主幹
SX, SW = 10.1, 4.8             # 右側方塊
MC = MX + MW / 2               # 主幹中線
BH = 1.0


def main():
    c = Canvas(W, H)
    y1, y2, y3 = 13.1, 11.55, 10.0
    y4, h4 = 7.55, 1.75
    y5 = 6.0
    y6, h6 = 2.5, 2.3
    y7, h7 = 0.3, 1.4

    c.box(MX, y1, MW, BH, "病人輸入主訴（打字或語音）")
    c.box(MX, y2, MW, BH, "分科打分：掛 LoRA，9 類排序（3.4 節）")
    c.box(MX, y3, MW, BH, "第一建議是臨床科別嗎？")
    c.box(SX, y3, SW, BH, "請洽櫃檯，不進入問診")
    c.box(MX, y4, MW, h4, "結構化問診（3.9.2 節）\n程式依題庫出題\n病史 → 感控 → 現病史")
    c.box(SX, y4 - 0.15, SW, h4 + 0.3,
          "急症提示（3.9.3 節）\n每答一題依規則重算\n符合時提醒，不擋作答")
    c.box(MX, y5, MW, BH, "確認頁：病人核對答案後送出")

    LW6 = 6.9
    RX6 = MX + LW6 + 0.4
    RW6 = W - 0.1 - RX6
    c.box(MX, y6, LW6, h6, "程式組裝（3.9.4 節）\n主訴、分科排名、病史、感控\n問診摘要、時間軸、急症標示")
    c.box(RX6, y6, RW6, h6, "現病史（3.9.4、3.9.5 節）\nTAIDE 關 LoRA 改寫問答\n經三道關卡\n未通過改程式組句")
    c.box(MX, y7, W - 0.1 - MX, h7, "醫師端頁面（3.9.4 節）\n可改字、改答案；每次另存版本，AI 原稿保留")

    # 主幹箭頭
    c.line([(MC, y1), (MC, y2 + BH)])
    c.line([(MC, y2), (MC, y3 + BH)])
    c.line([(MC, y3), (MC, y4 + h4)])
    c.text(MC + 0.35, (y3 + y4 + h4) / 2, "是", fs=FS_SMALL)
    c.line([(MX + MW, y3 + BH / 2), (SX, y3 + BH / 2)])
    c.text((MX + MW + SX) / 2, y3 + BH / 2 + 0.3, "否", fs=FS_SMALL)
    c.line([(MX + MW, y4 + h4 / 2), (SX, y4 + h4 / 2)], dashed=True, arrow=False)
    c.line([(MC, y4), (MC, y5 + BH)])

    # 確認頁 → 兩個並排方塊
    lc = MX + LW6 / 2
    rc = RX6 + RW6 / 2
    ys = (y5 + y6 + h6) / 2
    c.line([(MC, y5), (MC, ys)], arrow=False)
    c.line([(lc, ys), (rc, ys)], arrow=False)
    c.line([(lc, ys), (lc, y6 + h6)])
    c.line([(rc, ys), (rc, y6 + h6)])
    c.text(MC + 1.5, ys + 0.3, "產生病歷草稿", fs=FS_SMALL)

    # 兩個方塊 → 醫師端
    c.line([(lc, y6), (lc, y7 + h7)])
    c.line([(rc, y6), (rc, y7 + h7)])
    c.save("fig3_5")


if __name__ == "__main__":
    main()
