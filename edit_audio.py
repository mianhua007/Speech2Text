# -*- coding: utf-8 -*-
"""音频剪辑 · 按文字稿把不要的段落从录音里剪掉，剩下的重新拼成一条

思路很直接：识别结果本来就逐句带着时间轴（哪句话在第几秒到第几秒），
所以用户在文字稿里删掉某一行，就等于说「这一段的音频我不要了」。
按保留下来的句子切音频、每段首尾做短淡化、按设定间隔重新拼接，顺带把
时间轴重算一遍——字幕还是对得上。

「空音」不用另外找：按段重建的时候，句子之间的静默本来就统一压成了设定
的间隔（默认 0.3 秒），几十秒的长停顿、开头结尾的空白，自然一起消失了。
"""
import difflib
import os
import re
import time

import numpy as np

SR = 16000              # 和识别用的采样率一致，省一次重采样
FADE_MS = 25            # 切点淡化时长：太短会「咔」一声，太长会把字头吃掉
PAD = 0.08              # 每段前后多留一点，免得切掉轻声字
GAP = 0.3               # 剪完之后句与句之间的间隔


def _norm(s):
    """比对用的归一化：去掉说话人前缀、标点、空白，大小写拉平"""
    s = re.sub(r"^说话人\d+：", "", (s or "").strip())
    s = re.sub(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()《》〈〉\[\]【】…—－~～]", "", s)
    return s.lower()


def align_lines(cur_lines, ref_segs):
    """界面上的文本行 ↔ 识别记录里的时间段

    返回 (keep, dropped, extras)：
      keep    [(ref 索引, 界面上的这一行)]   保留这段音频
      dropped [ref 索引]                     剪掉这段音频
      extras  [界面上的这一行]                用户新写的，没有音频可对应
    比对用 difflib 做有序对齐：改几个错字算「同一句」，整行删掉才算「剪掉」。
    """
    a = [_norm(t) for t, _, _ in ref_segs]
    b = [_norm(t) for t in cur_lines]
    keep, dropped, extras = [], [], []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                keep.append((i1 + k, cur_lines[j1 + k]))
        elif tag == "delete":
            dropped.extend(range(i1, i2))
        elif tag == "replace":
            # 同一句被改过字（或者被改写得面目全非）：按位置对应，音频一律保留，
            # 宁可多留也不误剪——剪错了要重新跑一遍识别才能补回来。
            for k in range(min(i2 - i1, j2 - j1)):
                keep.append((i1 + k, cur_lines[j1 + k]))
            dropped.extend(range(i1 + min(i2 - i1, j2 - j1), i2))
        else:                      # insert：用户新加的行，没有音频
            extras.extend(cur_lines[j1:j2])
    return keep, dropped, extras


def build(audio, keep_segs, gap=GAP, pad=PAD, keep_gaps=False, fade_ms=FADE_MS, sr=SR):
    """把选中的段拼成一条新音频，同时给出重算后的时间轴

    keep_segs [(文本, 起, 止)]
    keep_gaps=True 时保留原来的停顿（最长 2 秒），否则句间统一用 gap。
    """
    total = len(audio) / float(sr)
    fade = int(sr * fade_ms / 1000.0)
    out, new = [], []
    cursor = 0.0
    prev_end = None
    n = len(keep_segs)
    for idx, (t, s, e) in enumerate(keep_segs):
        s2 = max(0.0, s - pad)
        e2 = min(total, e + pad)
        if e2 <= s2:
            continue
        if prev_end is None:
            head = 0.0
        elif keep_gaps:
            head = min(max(0.0, s2 - prev_end), 2.0)
        else:
            head = gap
        if head > 0:
            out.append(np.zeros(int(head * sr), dtype=np.float32))
            cursor += head
        clip = audio[int(s2 * sr):int(e2 * sr)].astype(np.float32, copy=True)
        if fade and len(clip) > 2 * fade:
            if idx > 0:                     # 第一段不淡入，别把开口第一个字吃掉
                clip[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if idx < n - 1:                 # 最后一段不淡出，让尾巴自然收
                clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        new.append((t, round(cursor, 3), round(cursor + len(clip) / float(sr), 3)))
        out.append(clip)
        cursor += len(clip) / float(sr)
        prev_end = e2
    audio_out = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    return audio_out, new


def _write_m4a(audio, path, sr=SR, bitrate=96000):
    """AAC / m4a：体积只有 wav 的四分之一，发微信、传网盘都方便"""
    import av

    container = av.open(path, "w")
    stream = container.add_stream("aac", rate=sr, layout="mono", bit_rate=bitrate)
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(audio.reshape(1, -1)), format="flt", layout="mono")
    frame.sample_rate = sr
    for f in resampler.resample(frame):
        for p in stream.encode(f):
            container.mux(p)
    for p in stream.encode(None):
        container.mux(p)
    container.close()
    return path


def export(src_path, cur_lines, ref_segs, out_dir, gap=GAP, keep_gaps=False,
           want_m4a=True, log=print):
    """剪掉文字稿里被删掉的行，导出新音频

    返回 dict：paths / segs / kept / dropped / extras / orig_dur / new_dur
    """
    from faster_whisper.audio import decode_audio

    keep, dropped, extras = align_lines(cur_lines, ref_segs)
    if not keep:
        raise RuntimeError("按现在文字稿对不上任何一句，没有可保留的音频——先确认文字稿是不是这段录音的")
    keep_segs = [(txt, ref_segs[i][1], ref_segs[i][2]) for i, txt in keep]

    audio = decode_audio(str(src_path), sampling_rate=SR)
    orig_dur = len(audio) / float(SR)
    out_audio, new_segs = build(audio, keep_segs, gap=gap, keep_gaps=keep_gaps)
    new_dur = len(out_audio) / float(SR)

    stem = os.path.splitext(os.path.basename(str(src_path)))[0]
    base = os.path.join(out_dir, f"{stem}_剪辑_{time.strftime('%Y%m%d_%H%M%S')}")
    import soundfile as sf

    paths = {}
    wav = base + ".wav"
    sf.write(wav, out_audio, SR, subtype="PCM_16")
    paths["wav"] = wav
    if want_m4a:
        try:
            paths["m4a"] = _write_m4a(out_audio, base + ".m4a")
        except Exception as exc:            # 编码器缺了也不影响主流程，wav 已经在
            log(f"⚠️ m4a 编码失败（wav 已生成）：{exc}")

    return {"paths": paths, "segs": new_segs, "kept": len(keep_segs),
            "dropped": len(dropped), "extras": extras,
            "orig_dur": orig_dur, "new_dur": new_dur}
