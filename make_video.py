# -*- coding: utf-8 -*-
"""把 wav 合成成 mp4（黑屏画面 + 音频），用于测试视频解码链路"""
import sys
import numpy as np
import av


def wav_to_mp4(wav_path, mp4_path, w=640, h=360, fps=25):
    inp = av.open(wav_path)
    a_in = inp.streams.audio[0]
    out = av.open(mp4_path, "w")

    vstream = out.add_stream("libx264", rate=fps)
    vstream.width, vstream.height = w, h
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"crf": "30"}

    astream = out.add_stream("aac", rate=a_in.rate)
    astream.layout = "mono" if a_in.channels == 1 else "stereo"

    # 音频重采样到 aac 需要的格式
    a_res = av.AudioResampler(format="fltp", layout="mono", rate=a_in.rate)

    dur = float(a_in.duration * a_in.time_base) if a_in.duration else 0
    if dur <= 0:
        dur = 30.0
    total_frames = int(dur * fps)

    # 逐帧写视频（黑底 + 灰色移动条，便于肉眼确认画面在动）
    for i in range(total_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, :] = 24
        bar_x = int((i * 6) % w)
        img[h // 2 - 6: h // 2 + 6, max(0, bar_x - 40): min(w, bar_x + 40), :] = 90
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame = frame.reformat(format="yuv420p")
        for pkt in vstream.encode(frame):
            out.mux(pkt)
    for pkt in vstream.encode():
        out.mux(pkt)

    # 写音频
    for frame in inp.decode(audio=0):
        for rf in a_res.resample(frame):
            for pkt in astream.encode(rf):
                out.mux(pkt)
    for pkt in astream.encode():
        out.mux(pkt)

    out.close()
    inp.close()
    return mp4_path


if __name__ == "__main__":
    wav_to_mp4(sys.argv[1], sys.argv[2])
    print("ok")
