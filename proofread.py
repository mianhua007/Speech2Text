# -*- coding: utf-8 -*-
"""AI 校对：用本地小模型修正语音识别结果里的同音字/漏字/英文拼写错误

设计要点
1. 不信任模型自由改写：模型只允许输出「原片段 -> 改正片段」的替换对，
   程序校验通过后才在原文上做定点替换，模型无法增删句子。
2. 逐句处理，带前后各一句上下文，降低长文本漂移。
3. 术语词典兜底：模型改出来的英文名再按词典统一大小写（FunASR 而不是 funasr）。
"""
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(ROOT, "tools", "llama")
MODELS = os.path.join(ROOT, "models")
SERVER_EXE = os.path.join(TOOLS, "llama-server.exe")
PORT = 8090
HOST = "127.0.0.1"

MODEL_CANDIDATES = [
    "Qwen3-8B-Q4_K_M.gguf",
    "Qwen3-4B-Q4_K_M.gguf",
]

SYS_PROMPT = """/no_think
你是中文语音识别结果的校对器。给你一句转写文本，找出需要修正的错字、同音字、漏字、多字和英文拼写错误。
输出规则：每处改动单独一行，格式是「原文片段->改正片段」，不写其他内容；没有要改的就输出「无」。
要求：原文片段必须在给定文本里逐字存在，长度 1 到 12 个字；只改错字和拼写，不改说法、不增删句子。
严格禁止：改正片段里不许出现任何括号注释，不许写（重复）（无误）（正确）这类标注。改正片段只能是这个词的更正写法本身。"""

LINE_RE = re.compile(r"^[\s\"'“”「『]*(.+?)[\s\"'“”」』]*\s*(?:->|→|=>|＝>)\s*[\s\"'“”「『]*(.+?)[\s\"'“”」』]*$")
BRACKET_RE = re.compile(r"[（(][^（()）\n]{0,12}[）)]")
PUNC_STRIP_RE = re.compile(r"[，。！？；：、,.!?;:\s\"'“”‘’「」『』（）()《》—…·]")

REPUNC_PROMPT = """/no_think
你是中文标点编辑。用户给你一段没有标点的语音转写文本，你只负责加标点和断句。
严格规则：
1. 一个字都不许改、不许增删、不许替换同音字，只能插入标点和换行。
2. 每句一行，句末用。或？或！，句中停顿用，或、或：。
3. 直接输出加好标点的文本，不要解释、不要加引号、不要用项目符号。"""

TRANS_PROMPT = """/no_think
你是专业的字幕翻译。用户会给你若干行外语，请逐行翻译成简体中文。
严格规则：
1. 输入几行就输出几行，顺序一一对应，不合并、不拆分、不空行、不加编号。
2. 只输出译文本身：不要原文、不要引号、不要解释、不要任何标注。
3. 译文必须是带标点的完整中文句子：句末用。或？或！，句中停顿用逗号。
4. 人名、品牌、型号、数字照原样保留，或用最通行的译法。
5. 口语内容译成自然的中文口语，不要生硬直译；每行译文尽量简洁，别把一句话抻成三句。"""


def strip_notes(s):
    """剔掉模型擅自加的（重复）（无误）之类注释括号，包括没闭合的左括号"""
    s = BRACKET_RE.sub("", s)
    # 模型有时只吐一个左括号就断了，从最后一个未闭合括号删到结尾
    for op, cl in (("（", "）"), ("(", ")")):
        i = s.rfind(op)
        if i != -1 and cl not in s[i:] and op not in s[i + 1:]:
            s = s[:i]
    return s.strip()
TERM_DICT = os.path.join(ROOT, "term_dict.txt")
RULES_FILE = os.path.join(ROOT, "替换表.txt")


def load_rules():
    """固定替换表：每行「错的写法=正确写法」，最常见的人名、公司名、专业词放这里，不走模型、秒级生效"""
    rules = []
    if os.path.exists(RULES_FILE):
        for line in open(RULES_FILE, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            a, b = line.split("=", 1)
            a, b = a.strip(), b.strip()
            if a and b and a != b:
                rules.append((a, b))
    # 长规则优先，避免短词先吃掉长词的一部分
    rules.sort(key=lambda x: -len(x[0]))
    return rules


def apply_rules(text, rules):
    hits = []
    new = text
    for a, b in rules:
        if a in new:
            new = new.replace(a, b)
            hits.append((a, b))
    return new, hits


# 8B 全量 offload 约需 5.5 GB（权重 4.68 GB + 上下文缓存），再留 2 GB 给 Whisper 和桌面
# 低于这个数就直接选 4B，省掉一次注定失败的加载和 10 秒等待
VRAM_8B_MB = 7600


def _gpu_free_mb():
    """当前显卡空闲显存（MB）；读不到返回 None"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if out.returncode != 0:
            return None
        vals = [int(x) for x in out.stdout.split() if x.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def _pick_model(log=None):
    """按空闲显存挑校对模型：够就 8B，不够直接用 4B"""
    found = [os.path.join(MODELS, n) for n in MODEL_CANDIDATES
             if os.path.exists(os.path.join(MODELS, n))]
    if not found:
        return None
    if len(found) == 1:
        return found[0]
    note = log or (lambda m: None)
    free = _gpu_free_mb()
    if free is None:
        note("  读不到显存信息，先试 8B")
        return found[0]
    if free >= VRAM_8B_MB:
        note(f"  空闲显存 {free / 1024:.1f} GB，用 8B 校对")
        return found[0]
    note(f"  空闲显存只有 {free / 1024:.1f} GB，直接用 4B 校对")
    return found[1]


def _post(host, port, body, timeout=120):
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _health(host, port):
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
            return json.loads(r.read().decode("utf-8")).get("status") == "ok"
    except Exception:
        return False


def load_term_dict():
    d = {}
    if os.path.exists(TERM_DICT):
        for line in open(TERM_DICT, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line and "," not in line:
                continue
            sep = "=" if "=" in line else ","
            k, v = line.split(sep, 1)
            d[k.strip().lower()] = v.strip()
    return d


class Proofreader:
    """本地 Qwen3 校对器（llama.cpp HTTP 服务）"""

    def __init__(self, log=print, model_path=None, port=PORT):
        self.log = log
        self.port = port
        self.model_path = model_path or _pick_model(log)
        self.proc = None
        self.failed = set()      # 启动失败过的模型路径，避免反复重试
        self._logf = None
        self.terms = load_term_dict()
        self.rules = load_rules()
        self.stats = {"calls": 0, "fixes": 0, "rejected": 0}

    # ---------- 服务管理 ----------
    def _tail_log(self):
        """从 llama-server 日志里捞一行像样的失败原因"""
        try:
            p = os.path.join(TOOLS, "server_run.log")
            if not os.path.exists(p):
                return ""
            lines = [x.strip() for x in
                     open(p, encoding="utf-8", errors="replace") if x.strip()]
            for x in reversed(lines):
                low = x.lower()
                if ("error" in low or "out of memory" in low
                        or "failed" in low or "abort" in low or "cuda" in low):
                    return x[-150:]
            return ""
        except Exception:
            return ""

    def _start_one(self, path):
        """启动指定模型，健康检查通过返回 True；进程提前退出或超时返回 False"""
        mname = os.path.basename(path).replace(".gguf", "")
        self.log(f"  启动校对服务 {mname}（首次加载约 5-15 秒）…")
        self._logf = open(os.path.join(TOOLS, "server_run.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [SERVER_EXE, "-m", path, "-ngl", "99", "-c", "4096",
             "--port", str(self.port), "--host", HOST, "-t", "6"],
            cwd=TOOLS, stdout=self._logf, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for _ in range(120):
            if _health(HOST, self.port):
                self.log(f"  校对服务就绪（{mname}）")
                return True
            if self.proc.poll() is not None:
                # 进程已经退出，基本就是显存不够或模型文件有问题
                self._logf.close()
                self._logf = None
                self.proc = None
                tail = self._tail_log()
                self.log(f"  {mname} 启动失败" + (f"：{tail}" if tail else ""))
                return False
            time.sleep(1)
        self.log(f"  {mname} 启动超时（120 秒）")
        self.close()
        return False

    def ensure_server(self):
        if _health(HOST, self.port):
            self.log("  校对服务已在运行")
            return True
        if not os.path.exists(SERVER_EXE):
            self.log("  未找到 llama-server.exe，跳过 AI 校对")
            return False
        # 先试预选模型（显存不够时已经是 4B），其余候选留作兜底
        order = []
        if self.model_path and os.path.exists(self.model_path):
            order.append(self.model_path)
        for n in MODEL_CANDIDATES:
            p = os.path.join(MODELS, n)
            if os.path.exists(p) and p not in order:
                order.append(p)
        cands = [p for p in order if p not in self.failed]
        if not cands:
            if self.failed:
                self.log("  校对模型都启动失败过，本次跳过 AI 校对")
            else:
                self.log("  未找到校对模型（models 下没有 Qwen3-8B / Qwen3-4B），跳过 AI 校对")
            return False
        for p in cands:
            if self._start_one(p):
                self.model_path = p
                return True
            self.failed.add(p)   # 8B 显存不够时，这里会自动落到 4B
        self.log("  所有校对模型都启动失败，本次跳过 AI 校对")
        return False

    def close(self):
        if self._logf:
            try:
                self._logf.close()
            except Exception:
                pass
            self._logf = None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except Exception:
                self.proc.kill()
            self.proc = None

    # ---------- 单句请求 ----------
    def _ask(self, text, before="", after=""):
        user = text
        if before or after:
            user = (f"【前一句】{before}\n【本句】{text}\n【后一句】{after}")
        body = {
            "messages": [{"role": "system", "content": SYS_PROMPT},
                         {"role": "user", "content": user}],
            "temperature": 0.05,
            "max_tokens": 160,
        }
        try:
            r = _post(HOST, self.port, body, timeout=90)
            self.stats["calls"] += 1
            return r["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            self.log(f"    校对请求失败：{type(exc).__name__}")
            return ""

    def _ask_raw(self, system, user, max_tokens=900):
        """通用请求（断句用），返回模型原文输出"""
        body = {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
        try:
            r = _post(HOST, self.port, body, timeout=150)
            self.stats["calls"] += 1
            return r["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            self.log(f"    断句请求失败：{type(exc).__name__}")
            return ""

    # ---------- 解析与校验 ----------
    def _parse(self, raw):
        pairs = []
        for line in str(raw).splitlines():
            line = line.strip()
            if not line or line in ("无", "无。", "None", "none"):
                continue
            m = LINE_RE.match(line)
            if not m:
                continue
            a, b = m.group(1).strip(), m.group(2).strip()
            if a and a != b:
                pairs.append((a, b))
        return pairs

    def _verify(self, text, a, b):
        """返回可用的替换或 None（校验不通过则丢弃，宁缺勿错）"""
        if a not in text:
            return None
        # 模型爱在改正片段后面加（重复）（无误）这种标注，先剔掉再校验
        if "（" not in a and "(" not in a:
            b = strip_notes(b)
        if not (1 <= len(a) <= 12):
            return None
        if len(b) > len(a) + 4 or len(b) < len(a) - 4:
            return None
        if len(b) > 16 or not b:
            return None
        # 术语词典统一写法
        if b.lower() in self.terms:
            b = self.terms[b.lower()]
        if b == a:
            return None
        return b

    # ---------- 主流程 ----------
    def fix_segments(self, segs, ctx=True, progress=None, on_change=None):
        """segs: [(text, start, end)] → (新segs, 改动列表)"""
        out = []
        changes = []
        n = len(segs)
        for i, (text, s, e) in enumerate(segs):
            before = segs[i - 1][0] if (ctx and i > 0) else ""
            after = segs[i + 1][0] if (ctx and i + 1 < n) else ""
            # 第一步：固定替换表（人名、公司名、专业词），不走模型
            new, hits = apply_rules(text, self.rules)
            for a, b in hits:
                changes.append({"index": i, "from": a, "to": b})
                self.stats["fixes"] += 1
            # 第二步：模型逐句挑错字
            raw = self._ask(new, before, after)
            for a, b in self._parse(raw):
                if a not in new:
                    self.stats["rejected"] += 1
                    continue
                fixed = self._verify(new, a, b)
                if fixed is None:
                    self.stats["rejected"] += 1
                    continue
                new = new.replace(a, fixed, 1)
                changes.append({"index": i, "from": a, "to": fixed})
                self.stats["fixes"] += 1
            out.append((new, s, e))
            if progress:
                progress((i + 1) / n, desc=f"AI 校对 {i+1}/{n}")
            if on_change and new != text:
                on_change(i, text, new)
        return out, changes

    # ---------- 翻译 ----------
    def translate(self, texts, batch=1, max_chars=300, progress=None):
        """texts: 原文行列表 → 译文列表（等长；某行没译出来就留空，不瞎编）
        实测 8B 模型一次送多行会自作主张合并（8 行 → 5 行），所以默认逐行翻。"""
        out = []
        n = len(texts) or 1
        i = 0
        while i < len(texts):
            j, chars = i, 0
            while j < len(texts) and (j - i) < batch and chars < max_chars:
                chars += len(texts[j])
                j += 1
            block = texts[i:j]
            raw = self._ask_raw(TRANS_PROMPT, "\n".join(block),
                                max_tokens=max(256, sum(len(b) for b in block) * 3))
            lines = [l.strip() for l in str(raw).strip().splitlines() if l.strip()]
            # 模型有时自作主张加编号或引号，去掉
            lines = [re.sub(r"^\s*\d+\s*[.、)．]\s*", "", l) for l in lines]
            lines = [l.strip(" \"'“”「」『』") for l in lines]
            if len(lines) == len(block):
                out.extend(lines)
            elif len(block) == 1 and lines:
                # 单行送进去却吐了好几行：取第一行，别浪费一次重试
                out.append(lines[0])
            else:
                # 行数没对上：逐行单独翻，仍然对不上就留空
                self.log(f"    这块行数没对齐（{len(block)} 行 → {len(lines)} 行），改成逐行翻")
                for t in block:
                    one = self._ask_raw(TRANS_PROMPT, t, max_tokens=400)
                    one = one.strip().splitlines()[0].strip() if one.strip() else ""
                    one = re.sub(r"^\s*\d+\s*[.、)．]\s*", "", one).strip(" \"'“”「」『』")
                    out.append(one)
            i = j
            if progress:
                progress(min(i / n, 1.0), desc=f"AI 翻译 {i}/{len(texts)}")
        # 没翻出来 / 原文照抄的，一律留空
        return [("" if (not t or t == texts[k]) else t) for k, t in enumerate(out[:len(texts)])]

    # ---------- 重新断句 ----------
    def repunctuate(self, segs, group_chars=150, progress=None):
        """让模型给整段文字重新加标点断句。只认标点：去掉标点后必须与原文逐字一致，否则整块回退"""
        if not segs:
            return segs, 0
        out, i, n, ok_blocks = [], 0, len(segs), 0
        while i < n:
            j, chars = i, 0
            while j < n and chars < group_chars:
                chars += len(segs[j][0])
                j += 1
            group = segs[i:j]
            plain = "".join(t for t, _, _ in group)
            raw = PUNC_STRIP_RE.sub("", plain)
            fixed = self._ask_raw(REPUNC_PROMPT, raw)
            # 模型经常整段连写、不按句换行，所以这里自己按句末标点切句
            flat = fixed.replace("\n", "")
            lines = [p.strip() for p in re.findall(r"[^。！？!?]+[。！？!?]?", flat) if p.strip()]
            joined = PUNC_STRIP_RE.sub("", "".join(lines))
            if lines and joined == raw:
                s0, e1 = group[0][1], group[-1][2]
                total = sum(len(l) for l in lines) or 1
                t = s0
                for l in lines:
                    span = (e1 - s0) * len(l) / total
                    out.append((l, t, t + span))
                    t += span
                ok_blocks += 1
            else:
                # 校验没过（模型改了字/截断了），这一块保持原断句
                out.extend(group)
                self.log(f"    这块断句没通过校验，保持原样（{len(group)} 句）")
            i = j
            if progress:
                progress(i / n, desc="AI 重新断句")
        return out, ok_blocks
