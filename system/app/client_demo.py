# -*- coding: utf-8 -*-
"""命令列 demo client：丟一個 wav 進 gateway，印出辨識文字/科別/回覆，並存下語音回覆。

用法：
  python client_demo.py path/to/patient.wav
  python client_demo.py path/to/patient.wav --json   # 只看文字結果，不要語音
"""
import argparse
import sys
import urllib.parse

import httpx

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="病人語音 wav 檔")
    ap.add_argument("--json", action="store_true", help="只回文字結果(不合成語音)")
    ap.add_argument("--out", default="reply.wav", help="語音回覆輸出檔")
    ap.add_argument("--gateway", default=f"http://127.0.0.1:{config.GATEWAY_PORT}")
    args = ap.parse_args()

    with open(args.wav, "rb") as f:
        wav = f.read()

    if args.json:
        r = httpx.post(f"{args.gateway}/voice_triage_json",
                       files={"file": ("in.wav", wav, "audio/wav")}, timeout=120)
        r.raise_for_status()
        d = r.json()
        print("辨識文字 :", d["text"])
        print("分科     :", d["label"], "(OTHER)" if d["is_other"] else "")
        print("回覆      :", d["reply"])
        return

    r = httpx.post(f"{args.gateway}/voice_triage",
                   files={"file": ("in.wav", wav, "audio/wav")}, timeout=120)
    r.raise_for_status()
    print("辨識文字 :", urllib.parse.unquote(r.headers.get("X-Transcript", "")))
    print("分科     :", urllib.parse.unquote(r.headers.get("X-Label", "")))
    print("回覆      :", urllib.parse.unquote(r.headers.get("X-Reply", "")))
    with open(args.out, "wb") as f:
        f.write(r.content)
    print("語音回覆已存：", args.out, f"({len(r.content)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
