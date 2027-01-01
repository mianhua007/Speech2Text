# -*- coding: utf-8 -*-
"""说话人分离 · 从对话录音里分辨谁在说话

两个 ONNX 模型：pyannote 分段 + 3D-Speaker 声纹（ERes2Net）。
纯 CPU 就能跑，不需要 torch。模型放在 models/ 下，缺任何一个都不启用这个功能。
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SEG_MODEL = os.path.join(ROOT, "models", "diar-segmentation", "model.onnx")
EMB_MODEL = os.path.join(ROOT, "models", "diar-embedding", "eres2net_base.onnx")

_CACHE = {}


def missing_files():
    return [p for p in (SEG_MODEL, EMB_MODEL) if not os.path.exists(p)]


def available():
    """两个模型都在，才算能用"""
    return not missing_files()


class Diarizer:
    def __init__(self, num_speakers=2, log=print):
        try:
            import sherpa_onnx as so
        except ImportError:
            raise RuntimeError("没装 sherpa-onnx，先执行 pip install sherpa-onnx")
        self.log = log
        kwargs = dict(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG_MODEL)
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=EMB_MODEL),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if num_speakers and int(num_speakers) >= 1:
            # 已知人数时直接指定簇数量，比让模型自己猜稳得多
            kwargs["clustering"] = so.FastClusteringConfig(num_clusters=int(num_speakers))
        else:
            kwargs["clustering"] = so.FastClusteringConfig(threshold=0.5)
        cfg = so.OfflineSpeakerDiarizationConfig(**kwargs)
        if not cfg.validate():
            raise RuntimeError("说话人分离模型加载失败，检查 models/diar-segmentation 和 models/diar-embedding")
        self.sd = so.OfflineSpeakerDiarization(cfg)
        self.sample_rate = self.sd.sample_rate

    def segments(self, audio, on_progress=None):
        """audio：float32 numpy（16k）→ [(start, end, speaker)]

        on_progress(done, total)：分离过程中的进度回调。长录音在 CPU 上要跑好几分钟，
        没有它就只剩一句「先做说话人分离…」，看起来像卡死。
        """
        def _cb(done, total):
            try:
                on_progress(done, total)
            except Exception:
                pass
            return 0                       # 0 = 继续，非 0 才中止

        res = self.sd.process(audio, _cb if on_progress else None).sort_by_start_time()
        return [(float(r.start), float(r.end), int(r.speaker)) for r in res]


def get_diarizer(num_speakers=2, log=print):
    key = int(num_speakers or 0)
    if key not in _CACHE:
        _CACHE[key] = Diarizer(num_speakers=key, log=log)
    return _CACHE[key]


def merge_turns(segs, max_gap=0.6, min_dur=0.4):
    """把零碎分片合成对话轮次

    - 同一说话人、间隔不超过 max_gap 的相邻段合成一条
    - 太短的碎段丢掉
    - 被前一段整段包住的重复段丢掉（抢话时会出现两边都报同一时刻）
    - 说话人按首次出现的顺序重编号：1、2、3……
    """
    if not segs:
        return []
    segs = sorted(segs, key=lambda x: x[0])
    turns = []
    for s, e, spk in segs:
        if turns and turns[-1][2] == spk and s - turns[-1][1] <= max_gap:
            turns[-1][1] = max(turns[-1][1], e)
        else:
            turns.append([s, e, spk])
    turns = [t for t in turns if t[1] - t[0] >= min_dur]
    kept = []
    for s, e, spk in turns:
        mid = (s + e) / 2.0
        if any(a <= mid <= b for a, b, _ in kept):
            continue
        kept.append([s, e, spk])
    order = {}
    out = []
    for s, e, spk in kept:
        if spk not in order:
            order[spk] = len(order) + 1
        out.append((s, e, order[spk]))
    return out
