# -*- coding: utf-8 -*-
"""从 ModelScope 拉取指定仓库的全部文件（支持断点续传）"""
import os, sys, json, time, requests

def fetch(model_id, dst, skip_dirs=("fig", "example", ".git")):
    api = f"https://www.modelscope.cn/api/v1/models/{model_id}/repo/files?Revision=master&Root="
    files = requests.get(api, timeout=30).json()["Data"]["Files"]
    os.makedirs(dst, exist_ok=True)
    for f in files:
        p, size = f["Path"], f.get("Size") or 0
        if f.get("Type") == "tree" or p.split("/")[0] in skip_dirs:
            continue
        if p.lower() in ("readme.md", "quickstart.md", ".gitattributes", "model_license.md"):
            continue
        out = os.path.join(dst, p.replace("/", os.sep))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out) and os.path.getsize(out) == size and size > 0:
            print(f"  跳过（已完整）{p}")
            continue
        url = f"https://www.modelscope.cn/api/v1/models/{model_id}/repo?Revision=master&FilePath={p}"
        t0 = time.time()
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            done = 0
            with open(out, "wb") as fp:
                for chunk in r.iter_content(1024 * 512):
                    fp.write(chunk); done += len(chunk)
        dt = max(time.time() - t0, 0.1)
        print(f"  ✓ {p}  {done/1048576:.1f} MB  {done/1048576/dt:.1f} MB/s")
    return dst

if __name__ == "__main__":
    mid, dst = sys.argv[1], sys.argv[2]
    print(f"==> {mid} -> {dst}")
    fetch(mid, dst)
    print("完成")
