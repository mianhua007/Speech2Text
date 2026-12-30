# -*- coding: utf-8 -*-
"""命令行批量转写
用法：
  python cli.py 文件1.mp4 文件2.mp3
  python cli.py 文件.mp4 --engine whisper --lang en
  python cli.py D:\\某个目录 --engine zh        （目录下所有音视频批量转）
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import asr_engine as A

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v", ".ts", ".wmv", ".mpg", ".mpeg"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma", ".amr", ".aiff"}


def collect(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            for n in sorted(os.listdir(a)):
                p = os.path.join(a, n)
                if os.path.splitext(n)[1].lower() in (VIDEO_EXT | AUDIO_EXT):
                    files.append(p)
        elif os.path.isfile(a):
            files.append(a)
    return files


def main():
    ap = argparse.ArgumentParser(description="视频/音频 转文字（本地）")
    ap.add_argument("inputs", nargs="+", help="文件或目录")
    ap.add_argument("--engine", default="auto", choices=["auto", "zh", "whisper"], help="识别引擎")
    ap.add_argument("--lang", default=None, help="语种：zh / en / ja / ko，默认自动")
    args = ap.parse_args()

    files = collect(args.inputs)
    if not files:
        print("没找到可处理的音视频文件")
        return 1

    print(f"共 {len(files)} 个文件，引擎 = {args.engine}")
    ok = 0
    for i, path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {os.path.basename(path)}")
        try:
            segs, info = A.transcribe_file(path, kind=args.engine, language=args.lang, log=lambda m: print(m))
        except Exception as exc:
            print(f"  ❌ 失败：{type(exc).__name__}: {exc}")
            continue
        if not segs:
            print("  ⚠️ 没有识别到语音")
            continue
        outs = A.save_all(segs, path, info)
        print(f"  ✅ {info['engine']}｜{info['duration']:.1f}s → {info['cost']:.1f}s｜{len(segs)} 行")
        print(f"  字幕：{outs['srt']}")
        ok += 1
    print(f"\n完成 {ok}/{len(files)}，结果在 {A.OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
