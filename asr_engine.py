# -*- coding: utf-8 -*-
"""语音转文字核心引擎
- 中文主力：FunASR Paraformer-large（ONNX，VAD 切段 + 标点恢复 + 字级时间戳）
- 多语种：faster-whisper large-v3（GPU，自带标点/句级时间戳）
"""
import os
import re
import sys
import time
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
OUTPUT = os.path.join(ROOT, "output")
INPUT = os.path.join(ROOT, "input")
os.makedirs(OUTPUT, exist_ok=True)
os.makedirs(INPUT, exist_ok=True)

# ---- 让 ctranslate2 能找到 pip 版 CUDA 运行库（必须在 import 之前执行）----
_DLL_HANDLES = []


def _prep_cuda_dlls():
    base = os.path.join(ROOT, "venv", "Lib", "site-packages", "nvidia")
    dirs = [os.path.join(base, d, "bin") for d in ("cublas", "cudnn", "cuda_nvrtc")]
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        return
    os.environ["PATH"] = ";".join(dirs) + ";" + os.environ.get("PATH", "")
    for d in dirs:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(d))
        except Exception:
            pass


_prep_cuda_dlls()

PUNC_HARD = set("。？！；.!?;:")
PUNC_SOFT = set("，、：,")
PUNC_ALL = PUNC_HARD | PUNC_SOFT | set("“”‘’（）()《》〈〉【】—…·\"'")


def _strip_punc(s: str) -> str:
    return "".join(c for c in s if c not in PUNC_ALL and not c.isspace())


def fix_timeline(segs, min_dur=0.25):
    """强制时间轴单调不重叠，避免字幕在播放器里互相盖住"""
    out = []
    last_end = 0.0
    for text, s, e in segs:
        s = max(float(s), last_end)
        e = max(float(e), s + min_dur)
        out.append((text, s, e))
        last_end = e
    return out


def merge_short(segs, max_gap=0.35, max_chars=32, hard_limit=40):
    """把相邻的碎句合并成一行更自然的字幕"""
    out = []
    for text, s, e in segs:
        if out:
            p = out[-1]
            ptext, ps, pe = p
            if (s - pe) <= max_gap and len(ptext) + len(text) <= hard_limit:
                if ptext and ptext[-1] in "，。？！、；：":
                    join = ""
                elif ptext and ptext[-1] in ",.?!;:":
                    join = " "
                elif ptext and ptext[-1].isascii() and ptext[-1].isalnum():
                    join = " "
                else:
                    join = "，"
                p[0] = ptext + join + text
                p[2] = e
                continue
        out.append([text, s, e])
    # 再确保单行不超长（有空格的外语按词边界切，中文按字数切）
    final = []
    for text, s, e in out:
        if len(text) <= hard_limit or not text:
            final.append((text, s, e))
            continue
        parts = _split_long(text, hard_limit)
        n = len(parts)
        for i, part in enumerate(parts):
            t0 = s + (e - s) * i / n
            t1 = s + (e - s) * (i + 1) / n
            final.append((part, t0, t1))
    return fix_timeline(final)


def _word_split(text, limit):
    """按词边界切，尽量不切在单词中间"""
    chunks, cur = [], ""
    for w in text.split(" "):
        cand = w if not cur else cur + " " + w
        if len(cand) <= limit or not cur:
            cur = cand
        else:
            chunks.append(cur)
            cur = w
    if cur:
        chunks.append(cur)
    return chunks


def _split_long(text, limit=40):
    """把超长的一行切开：外语先按句末标点成句，成句再合到 limit 内，剩下还长的才按词切；
    中文按字数切。这样字幕不会一句被劈成两半，译文也能跟着整句走。"""
    if " " in text:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        if len(sents) > 1:
            chunks, cur = [], ""
            for s in sents:
                cand = s if not cur else cur + " " + s
                if len(cand) <= limit or not cur:
                    cur = cand
                else:
                    chunks.append(cur)
                    cur = s
            if cur:
                chunks.append(cur)
            out = []
            for c in chunks:
                out.extend(_word_split(c, limit) if len(c) > limit else [c])
            return out
        return _word_split(text, limit)
    n = max(2, (len(text) + limit - 1) // limit)
    step = len(text) / n
    return [text[int(i * step): int((i + 1) * step)] for i in range(n)]


def decode_audio(path: str):
    """任意视频/音频 → 16kHz 单声道 float32（靠 PyAV 解码，不需要外置 ffmpeg）"""
    from faster_whisper.audio import decode_audio

    return decode_audio(path, sampling_rate=16000)


# ---------------------------- 中文 Paraformer ----------------------------
class ChineseEngine:
    """Paraformer-large + FSMN-VAD + CT-Transformer 标点"""

    name = "中文 Paraformer"

    def __init__(self, log=print):
        from funasr_onnx import Paraformer, Fsmn_vad, CT_Transformer

        t0 = time.time()
        log("  载入 VAD / ASR / 标点模型…")
        self.asr = Paraformer(os.path.join(MODELS, "paraformer-zh"), batch_size=1,
                              device_id="-1", quantize=True)
        self.vad = Fsmn_vad(os.path.join(MODELS, "vad-zh"), quantize=True, device_id="-1")
        self.punc = CT_Transformer(os.path.join(MODELS, "punc-zh"), quantize=True, device_id="-1")
        self.load_time = time.time() - t0
        log(f"  模型就绪（{self.load_time:.1f}s）")

    def _asr_chunk(self, audio, offset_s, log):
        """单段音频 → [(字, 起, 止)]，时间为绝对秒"""
        res = self.asr(audio)
        if not res:
            return []
        r = res[0]
        raw = r.get("raw_tokens") or []
        ts = r.get("timestamp") or []
        chars = []
        if len(raw) == len(ts):
            for ch, (s, e) in zip(raw, ts):
                if ch and not ch.startswith("<"):
                    chars.append((ch, offset_s + s / 1000.0, offset_s + e / 1000.0))
        elif r.get("preds"):
            # 无时间戳兜底：均匀分布
            txt = [c for c in str(r["preds"]).replace(" ", "") if c]
            n = max(len(txt), 1)
            for i, ch in enumerate(txt):
                chars.append((ch, offset_s + i * 0.3, offset_s + (i + 1) * 0.3))
        return chars

    def _punc(self, text):
        if not text:
            return text
        try:
            out, _ = self.punc(text)
            got = _strip_punc(out or "")
            if got == _strip_punc(text):
                return out
        except Exception:
            pass
        return text

    def _to_segments(self, chars, max_chars=32, merge_gap=0.5, merge_min=12, pause=0.6):
        """字级 → 句级；硬标点断句 + 真实停顿断句，超长再按长度切；过短相邻句合并"""
        if not chars:
            return []
        # raw_tokens 偶尔会给出多字符 token（如英文字母 "lo"），展平成逐字符，
        # 否则字符数与时间戳条数对不上，按字取时间会越界
        if any(len(c) > 1 for c, _, _ in chars):
            flat = []
            for c, s, e in chars:
                n = max(len(c), 1)
                for i, ch in enumerate(c):
                    flat.append((ch, s + (e - s) * i / n, s + (e - s) * (i + 1) / n))
            chars = flat
        plain = "".join(c for c, _, _ in chars)
        punc_text = self._punc(plain)
        # 对齐校验：标点前后去标点内容必须一致
        if _strip_punc(punc_text) != plain:
            punc_text = plain

        segs = []          # [text, start, end]
        buf, ci, seg_start = [], 0, None
        # 停顿断句要求「标点文本的非标点字符数」与「字级时间戳个数」严格一致，
        # 对不上就关掉这一步（否则 chars[ci] 会越界）
        non_punc = sum(1 for c in punc_text if c not in PUNC_ALL and not c.isspace())
        use_pause = (non_punc == len(chars))
        if not use_pause:
            print(f"  [断句] 字符数 {non_punc} 与时间戳 {len(chars)} 不一致，本次不按停顿断句", flush=True)

        def _ts(i):
            """安全取时间戳，越界就夹到首尾，任何情况都不崩"""
            return chars[min(max(i, 0), len(chars) - 1)]

        for ch in punc_text:
            if ch in PUNC_ALL:
                if ch in PUNC_HARD and buf and seg_start is not None:
                    segs.append(["".join(buf), _ts(seg_start)[1], _ts(ci - 1)[2]])
                    buf, seg_start = [], None
                elif ch in PUNC_SOFT:
                    buf.append(ch)
                continue
            if ch.isspace():
                continue
            # 真实停顿断句：和上一个字之间的静音够长，且这句已经说了点内容
            if use_pause and seg_start is not None and 0 < ci < len(chars) and len(buf) >= 6:
                if _ts(ci)[1] - _ts(ci - 1)[2] >= pause:
                    segs.append(["".join(buf), _ts(seg_start)[1], _ts(ci - 1)[2]])
                    buf, seg_start = [], None
            if seg_start is None:
                seg_start = ci
            buf.append(ch)
            ci += 1
        if buf and seg_start is not None:
            segs.append(["".join(buf), _ts(seg_start)[1], _ts(ci - 1)[2]])

        # 长句再切
        final = []
        for text, s, e in segs:
            if len(text) <= max_chars:
                final.append([text, s, e])
                continue
            parts, cur = [], ""
            for ch in text:
                cur += ch
                if ch in PUNC_SOFT and len(cur) >= max_chars * 0.6:
                    parts.append(cur)
                    cur = ""
            if cur:
                parts.append(cur)
            # 按字数比例分配时间
            total = sum(len(p) for p in parts) or 1
            t = s
            for p in parts:
                span = (e - s) * len(p) / total
                final.append([p.rstrip("，、：,"), t, t + span])
                t += span

        # 合并过短相邻句（间隔必须小于停顿阈值，避免刚按停顿断开又被并回去）
        merged = []
        for text, s, e in final:
            if (merged and len(merged[-1][0]) < merge_min
                    and (s - merged[-1][2]) < merge_gap
                    and len(merged[-1][0]) + len(text) + 1 <= 36):
                prev = merged[-1]
                tail = prev[0][-1:] if prev[0] else ""
                sep = "" if tail in "，。！？；：、" else "，"
                prev[0] = prev[0] + sep + text
                prev[2] = e
            else:
                merged.append([text, s, e])
        return fix_timeline([(t, s, e) for t, s, e in merged if t.strip()])

    def transcribe(self, path, language=None, log=print, progress=None):
        t0 = time.time()
        audio = decode_audio(path)
        dur = len(audio) / 16000.0
        log(f"  音频时长 {dur:.1f}s，开始 VAD 切段…")
        if progress:
            progress(0.15, desc="VAD 切段")
        vad_res = self.vad(audio)
        raw_segs = vad_res[0] if vad_res else []
        # VAD 返回 [[beg_ms, end_ms], ...]，可能带 -1 结尾
        spans = []
        for sp in raw_segs:
            if not sp or len(sp) < 2 or sp[0] < 0:
                continue
            spans.append((sp[0] / 1000.0, sp[1] / 1000.0))
        if not spans:
            spans = [(0.0, dur)]
        log(f"  检出 {len(spans)} 段语音")

        all_chars = []
        for i, (s, e) in enumerate(spans):
            # 前后各留 0.25s 余量，避免 VAD 边界切掉首尾字（如"者""第"这类单字被吞）
            s = max(0.0, s - 0.25)
            e = min(dur, e + 0.25)
            if e - s < 0.15:
                continue
            clip = audio[int(s * 16000):int(e * 16000)]
            if len(clip) < 1600:
                continue
            all_chars.extend(self._asr_chunk(clip, s, log))
            if progress:
                progress(0.15 + 0.75 * (i + 1) / len(spans), desc=f"识别 {i+1}/{len(spans)}")

        segs = self._to_segments(all_chars)
        cost = time.time() - t0
        info = {"engine": self.name, "duration": dur, "cost": cost, "language": "zh"}
        return segs, info


# ---------------------------- Whisper ----------------------------
class WhisperEngine:
    name = "Whisper large-v3"

    def __init__(self, log=print):
        from faster_whisper import WhisperModel

        t0 = time.time()
        log("  载入 Whisper large-v3（GPU）…")
        try:
            self.model = WhisperModel(os.path.join(MODELS, "faster-whisper-large-v3"),
                                      device="cuda", compute_type="float16")
            self.device = "cuda/float16"
        except Exception as exc:
            log(f"  GPU 不可用（{type(exc).__name__}），改用 CPU")
            self.model = WhisperModel(os.path.join(MODELS, "faster-whisper-large-v3"),
                                      device="cpu", compute_type="int8")
            self.device = "cpu/int8"
        self.load_time = time.time() - t0
        log(f"  模型就绪 {self.device}（{self.load_time:.1f}s）")

    def transcribe(self, path, language=None, log=print, progress=None):
        t0 = time.time()
        if progress:
            progress(0.1, desc="Whisper 识别中")
        lang = None if (not language or language == "auto") else language
        seg_iter, info = self.model.transcribe(
            path, language=lang, beam_size=5, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            condition_on_previous_text=False,
        )
        segs = []
        n = 0
        for s in seg_iter:
            txt = s.text.strip()
            if txt:
                segs.append((txt, s.start, s.end))
            n += 1
        cost = time.time() - t0
        meta = {"engine": self.name, "duration": info.duration, "cost": cost,
                "language": info.language, "device": self.device}
        # 中文一行 40 字够用；外语按 72 字符，尽量保住整句，免得翻译被切在半句上
        limit = 40 if str(info.language or "").startswith(("zh", "yue")) else 72
        return merge_short(segs, hard_limit=limit), meta


# ---------------------------- 输出 ----------------------------
def fmt_ts(sec, sep=","):
    if sec < 0:
        sec = 0
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_srt(segs, path):
    lines = []
    for i, (text, s, e) in enumerate(segs, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(s)} --> {fmt_ts(e)}")
        lines.append(text)
        lines.append("")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def write_txt(segs, path):
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(t for t, _, _ in segs))


def write_tsv(segs, path):
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("开始\t结束\t文本\n")
        for text, s, e in segs:
            f.write(f"{fmt_ts(s,'.')}\t{fmt_ts(e,'.')}\t{text}\n")


def fmt_lrc(sec):
    if sec < 0:
        sec = 0
    m = int(sec // 60)
    s = sec - m * 60
    return f"[{m:02d}:{s:05.2f}]"


def write_lrc(segs, path, title=""):
    """LRC 歌词/时间轴格式：[mm:ss.xx]文本，一行一句"""
    lines = []
    if title:
        lines.append(f"[ti:{title}]")
    lines.append("[by:听写台]")
    for text, s, _e in segs:
        lines.append(f"{fmt_lrc(s)}{text}")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def save_all(segs, src_path, info=None):
    stem = os.path.splitext(os.path.basename(src_path))[0]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(OUTPUT, f"{stem}_{stamp}")
    outs = {}
    outs["srt"] = base + ".srt"
    write_srt(segs, outs["srt"])
    outs["txt"] = base + ".txt"
    write_txt(segs, outs["txt"])
    outs["tsv"] = base + ".tsv"
    write_tsv(segs, outs["tsv"])
    outs["lrc"] = base + ".lrc"
    write_lrc(segs, outs["lrc"], title=stem)
    if info:
        outs["json"] = base + ".json"
        with open(outs["json"], "w", encoding="utf-8") as f:
            json.dump({"info": info, "segments": [
                {"text": t, "start": round(s, 3), "end": round(e, 3)} for t, s, e in segs
            ]}, f, ensure_ascii=False, indent=2)
    return outs


# ---------------------------- 双语对照输出 ----------------------------
def _zh_at(zh, i):
    return zh[i] if (zh and i < len(zh) and zh[i]) else ""


def write_txt_pairs(segs, zh, path):
    """双语 TXT：一句原文、一句译文，上下相邻"""
    lines = []
    for i, (text, _s, _e) in enumerate(segs):
        lines.append(text)
        t = _zh_at(zh, i)
        if t:
            lines.append(t)
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def write_srt_pairs(segs, zh, path):
    """双语 SRT：同一条字幕里原文一行、译文一行"""
    lines = []
    for i, (text, s, e) in enumerate(segs, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(s)} --> {fmt_ts(e)}")
        lines.append(text)
        t = _zh_at(zh, i - 1)
        if t:
            lines.append(t)
        lines.append("")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def write_lrc_pairs(segs, zh, path, title=""):
    """双语 LRC：同一时间戳下原文、译文两行"""
    lines = []
    if title:
        lines.append(f"[ti:{title}]")
    lines.append("[by:听写台]")
    for i, (text, s, _e) in enumerate(segs):
        lines.append(f"{fmt_lrc(s)}{text}")
        t = _zh_at(zh, i)
        if t:
            lines.append(f"{fmt_lrc(s)}{t}")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def save_all_bi(segs, zh, src_path, info=None):
    """双语版输出：主文件双语对照，另外单出「原文」「译文」两种纯单语版"""
    stem = os.path.splitext(os.path.basename(src_path))[0]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(OUTPUT, f"{stem}_{stamp}")
    outs = {}

    outs["srt"] = base + ".srt"
    write_srt_pairs(segs, zh, outs["srt"])
    outs["txt"] = base + ".txt"
    write_txt_pairs(segs, zh, outs["txt"])
    outs["lrc"] = base + ".lrc"
    write_lrc_pairs(segs, zh, outs["lrc"], title=stem)

    # 单独源语
    outs["src_txt"] = base + "_原文.txt"
    write_txt(segs, outs["src_txt"])
    outs["src_srt"] = base + "_原文.srt"
    write_srt(segs, outs["src_srt"])

    # 单独译文
    if zh and any(zh):
        zh_only = [(z, s, e) for (t, s, e), z in zip(segs, zh) if z]
        outs["zh_txt"] = base + "_译文.txt"
        write_txt(zh_only, outs["zh_txt"])
        outs["zh_srt"] = base + "_译文.srt"
        write_srt(zh_only, outs["zh_srt"])

    outs["tsv"] = base + ".tsv"
    write_tsv(segs, outs["tsv"])
    if info:
        outs["json"] = base + ".json"
        with open(outs["json"], "w", encoding="utf-8") as f:
            json.dump({"info": info, "segments": [
                {"text": t, "zh": (_zh_at(zh, i) or ""), "start": round(s, 3), "end": round(e, 3)}
                for i, (t, s, e) in enumerate(segs)
            ]}, f, ensure_ascii=False, indent=2)
    return outs


# ---------------------------- 引擎管理 ----------------------------
_ENGINES = {}


def get_engine(kind, log=print):
    key = "zh" if kind == "zh" else "whisper"
    if key not in _ENGINES:
        _ENGINES[key] = ChineseEngine(log=log) if key == "zh" else WhisperEngine(log=log)
    return _ENGINES[key]


def detect_language(path, log=print):
    """加载 whisper 检测语种（用于自动模式）"""
    eng = get_engine("whisper", log=log)
    audio = decode_audio(path)[: 16000 * 30]
    segs, info = eng.model.transcribe(audio, beam_size=1, vad_filter=False)
    list(segs)
    return info.language, info.language_probability


def transcribe_file(path, kind="auto", language=None, log=print, progress=None):
    """统一入口：kind = zh / whisper / auto"""
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if kind == "auto":
        try:
            lang, prob = detect_language(path, log=log)
            log(f"  检测语种：{lang}（置信度 {prob:.2f}）")
            # 只有中文 / 粤语交给 Paraformer；日语等其他语种一律走 Whisper
            kind = "zh" if lang in ("zh", "yue") and prob >= 0.4 else "whisper"
            if kind == "whisper":
                language = None if lang in ("zh", "yue") else lang
        except Exception as exc:
            log(f"  语种检测失败（{exc}），默认用中文引擎")
            kind = "zh"
    eng = get_engine(kind, log=log)
    segs, info = eng.transcribe(path, language=language, log=log, progress=progress)
    return segs, info


def transcribe_diarized(path, num_speakers=2, log=print, progress=None):
    """对话录音专用：先按说话人切出对话轮次，再逐段识别

    实测比"整段识别完再给句子贴说话人"准得多——后者的毛病是 ASR 会把两个人连着说的话
    并成同一句，贴标签时必然串人。按轮次切音频再识别，一个人一句，边界天然对齐。

    segs 里每句文本已经带上「说话人N：」前缀，后面写 txt / srt 时直接生效。
    """
    import diarize as D

    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    miss = D.missing_files()
    if miss:
        raise RuntimeError("缺少说话人分离模型：" + "、".join(os.path.relpath(p, ROOT) for p in miss))

    t0 = time.time()
    log("  解码音频…")
    audio = decode_audio(path)
    dur = len(audio) / 16000.0
    # 分离跑在 CPU 上，实测 RTF 约 0.22。按 0.25 估个大概，让拿着长录音的人心里有数，
    # 不然一句「先做说话人分离…」挂在那儿十分钟，谁看都以为卡死了。
    est_min = dur * 0.25 / 60.0
    wait = f"约 {est_min:.0f} 分钟" if est_min >= 1 else "不到 1 分钟"
    log(f"  音频时长 {dur:.1f}s，先做说话人分离（纯 CPU，{wait}）…")
    if progress:
        progress(0.05, desc="说话人分离")

    _pg = {"pct": -1, "t": 0.0}

    def _on_prog(done, total):
        """分离进度：每 5% 且至少隔 8 秒报一次，既看得见在动，也不至于刷屏"""
        if not total:
            return
        pct = int(done * 100 / total)
        now = time.time()
        if pct >= _pg["pct"] + 5 and (now - _pg["t"] >= 8 or pct >= 95):
            _pg["pct"] = pct
            _pg["t"] = now
            log(f"  说话人分离中… {pct}%")

    dia = D.get_diarizer(num_speakers, log=log)
    raw = dia.segments(audio, on_progress=_on_prog)
    turns = D.merge_turns(raw)
    if not turns:
        log("  ⚠️ 没能分出对话轮次，这次退回普通识别")
        return transcribe_file(path, kind="zh", log=log, progress=progress)

    n_spk = len({t[2] for t in turns})
    log(f"  分出 {len(raw)} 个语音段，合成 {len(turns)} 个对话轮次，{n_spk} 个说话人")
    if progress:
        progress(0.15, desc="逐段识别")

    eng = get_engine("zh", log=log)
    segs = []
    # 长录音上百轮，逐轮打日志会刷屏，按十分之一报一次进度
    step = max(1, len(turns) // 10)
    for i, (s, e, spk) in enumerate(turns):
        s2 = max(0.0, s - 0.12)          # 前后各留一点余量，免得切掉首尾轻声字
        e2 = min(dur, e + 0.12)
        if e2 - s2 < 0.2:
            continue
        clip = audio[int(s2 * 16000):int(e2 * 16000)]
        if len(clip) < 1600:
            continue
        chars = eng._asr_chunk(clip, s2, log)
        text = "".join(c[0] for c in chars).strip()
        if not text:
            continue
        text = eng._punc(text)
        if not text:
            continue
        segs.append((f"说话人{spk}：{text}", s, e))
        if i % step == 0 or i == len(turns) - 1:
            log(f"  逐段识别 {i + 1}/{len(turns)}")
        if progress:
            progress(0.15 + 0.8 * (i + 1) / len(turns), desc=f"识别 {i + 1}/{len(turns)}")

    cost = time.time() - t0
    info = {"engine": "Paraformer + 说话人分离", "duration": dur, "cost": cost,
            "language": "zh", "speakers": n_spk, "turns": len(turns)}
    return segs, info
