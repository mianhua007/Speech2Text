# 听写台 · Speech2Text

完全跑在本机的语音 / 视频转文字工具。Whisper large-v3 与 Paraformer 双引擎自动选路，本地 Qwen3 模型负责逐句校对、中文断句重标点和中英双语翻译；通话录音还能分辨出谁在说话，说废的段落直接在文字稿里删掉，就能从录音里剪出去。**安装模型后可完全离线运行，音频不出本机。**

由 mianhua007 和豆包（Doubao）共同完成，见文末。

![主界面](screenshots/01-bilingual.png)

## 它解决什么问题

现成的转写工具通常卡在三件事上：

- **隐私**：录音要传到云端才能转写。
- **断句**：一句话三十秒不断，字幕读起来像流水账。
- **准确率**：同音字连篇，改起来比重新听一遍还费劲。

这个项目把这三件事都留在本机解决：音频不出门，分段跟着说话的真实停顿走，错字由本地模型找出来、再由程序回原文核对后替换。具体怎么做的，见文末「关于这个项目」。

## 功能

- **双引擎 + 自动语种检测**：短音频、混合语言自动判断；中文/粤语走 Paraformer，其他语种走 Whisper，也可手动指定
- **中文断句重建**：Whisper 给的流水句会被重新切成适合字幕的长度
- **AI 校对**：同音字、重复字、英文术语、专有名词。配合 `替换表.txt`（不走模型、秒级硬替换）和 `term_dict.txt`（统一写法）
- **中英双语对照**：外语音频一行原文、一行中文译文；文本可直接编辑，改完同步写回 SRT / LRC
- **说话人分离**：通话 / 对话录音勾一下，先按声线切出对话轮次、再逐段单独识别，每行标上「说话人1：」「说话人2：」。两个人隔着半秒接话也不会被并成一句
- **按文字稿剪音频**：文字稿里删掉哪几行，对应的音频段就从录音里剪掉，剩下的重新拼成一条（切点做淡化，接缝不「咔」），顺带重算字幕时间轴，导出 wav / m4a
- **只翻译按钮**：跑完发现忘了勾翻译，点一下只补译文，不重跑识别
- **五套输出**：txt / srt / lrc / tsv / json；双语时额外输出「原文」「译文」两套单语版
- **实时日志**：运行中每行末尾有跳动的小点，长时间任务不会看起来像卡死
- **运行中按钮置灰**：识别一开始，「开始识别」就变灰点不动，跑完（或出错）自动恢复，不会手滑把任务重复排进队列

## 界面

| 生成文件 | 空态（自动检测语种） |
|---|---|
| ![](screenshots/04-files.png) | ![](screenshots/03-options.png) |

## 工作流程

```mermaid
flowchart LR
    A[音频 / 视频] --> B{语种检测}
    B -->|中文 / 粤语| C[Paraformer<br/>VAD + 标点]
    B -->|其他语种| D[Whisper large-v3<br/>faster-whisper]
    C --> E[按真实停顿断句]
    D --> E
    E --> F[Qwen3 逐句校对<br/>输出替换对]
    F --> G[中文重打标点<br/>逐字校验]
    G --> H{勾了翻译?}
    H -->|是| I[Qwen3 逐句译中]
    H -->|否| J[写出文件]
    I --> J
    J --> K[txt / srt / lrc / tsv / json]
```

## 环境要求

- **系统**：Windows 10 / 11。启动脚本是 `.bat`，代码本身跨平台，其他系统需自行换成 shell 脚本
- **Python**：3.10（实测 3.10.11）
- **显卡（可选）**：NVIDIA GPU。Whisper 走 CTranslate2 + CUDA float16；Paraformer 走 CPU 版 onnxruntime。没有 GPU 会自动退到 CPU int8，能用但慢 5–10 倍
- **显存**：Qwen3-8B-Q4_K_M 约需 5.5 GB。启动校对前会读一次空闲显存：够 7.6 GB 用 8B，不够直接用 4B（两者都放进 `models/` 才会自动挑），加载失败还会再兜底一次
- **磁盘**：模型约 10 GB；说话人分离另加约 45 MB（可选，见安装第 3 步）

## 安装

### 1. 代码与依赖

```bat
git clone https://github.com/mianhua007/Speech2Text.git
cd Speech2Text
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

### 2. 模型（必需，仓库不含，约 10 GB）

四个目录放在 `models/` 下，目录名必须一致：

| 目录名 | 模型 | 来源 |
|---|---|---|
| `models/paraformer-zh` | Paraformer-large ONNX 量化版 | ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx` |
| `models/vad-zh` | FSMN-VAD ONNX | ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-onnx` |
| `models/punc-zh` | CT-Transformer 标点 ONNX | ModelScope `iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx` |
| `models/faster-whisper-large-v3` | Whisper large-v3（CTranslate2） | HuggingFace `Systran/faster-whisper-large-v3` |

下载方式（任选其一）：

```bat
pip install modelscope
modelscope download --model iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx --local_dir models/paraformer-zh
modelscope download --model iic/speech_fsmn_vad_zh-cn-16k-common-onnx --local_dir models/vad-zh
modelscope download --model iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx --local_dir models/punc-zh
```

用 Python 也行（断点续传更省心）：

```python
from modelscope import snapshot_download
for mid, dst in [
    ("iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx", "models/paraformer-zh"),
    ("iic/speech_fsmn_vad_zh-cn-16k-common-onnx", "models/vad-zh"),
    ("iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx", "models/punc-zh"),
]:
    snapshot_download(mid, local_dir=dst)
```

Whisper 的模型不在 ModelScope，从 HuggingFace 下整个仓库的 `config.json`、`preprocessor_config.json`、`model.bin`、`tokenizer.json`、`vocabulary.json` 五个文件，放进 `models/faster-whisper-large-v3/`：

```bat
pip install huggingface_hub
huggingface-cli download Systran/faster-whisper-large-v3 --local-dir models/faster-whisper-large-v3
```

VAD 和标点模型必须包含名为 `model_quant.onnx` 的量化文件，程序按这个名字加载；只放了 `model.onnx` 的非量化仓库不能用。

### 3. 说话人分离模型（可选，约 45 MB）

只有想给每行标「说话人1 / 说话人2」时才需要。不装照样能转写，只是「区分说话人」那个勾用不了 —— 勾着点开始识别会直接告诉你缺哪个文件，不会跑到一半才报错。

两个模型都来自 sherpa-onnx 的 GitHub Release，纯 CPU 就能跑，不需要 torch。放好之后目录名和文件名必须一致：

| 路径 | 说明 | 大小 |
|---|---|---|
| `models/diar-segmentation/model.onnx` | pyannote segmentation-3.0，负责切出「谁在什么时候说话」 | 5.7 MB |
| `models/diar-embedding/eres2net_base.onnx` | 3D-Speaker ERes2Net base 声纹，负责判断两段是不是同一个人 | 37.8 MB |

```bat
mkdir models\diar-embedding
curl -L -o seg.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
curl -L -o models\diar-embedding\eres2net_base.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

`seg.tar.bz2` 要解压后从里面取出 `model.onnx`（同一压缩包里还有 `model.int8.onnx`，本项目用的是前者）。cmd 自带的 `tar` 不支持 bz2，用 7-Zip 解，或者用 Python：

```python
import glob, pathlib, tarfile
pathlib.Path("models/diar-segmentation").mkdir(parents=True, exist_ok=True)
with tarfile.open("seg.tar.bz2") as t:
    t.extractall("models/_seg_tmp")
src = glob.glob("models/_seg_tmp/**/model.onnx", recursive=True)[0]
pathlib.Path("models/diar-segmentation/model.onnx").write_bytes(pathlib.Path(src).read_bytes())
```

### 4. 校对 / 翻译服务（可选）

不装也能用，只是没有 AI 校对、重标点和双语翻译。装的话：

1. 从 [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) 下载 Windows CUDA 包，解压到 `tools/llama/`，确认里面有 `llama-server.exe`
2. 把 GGUF 模型放进 `models/`：

| 文件 | 大小 | 说明 |
|---|---|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4.68 GB | 首选，14B 实测更差已放弃 |
| `Qwen3-4B-Q4_K_M.gguf` | 2.33 GB | 显存不足时的降级项 |

### 5. 启动

双击 `1_启动语音转文字.bat`，浏览器打开 `http://127.0.0.1:7860`。

另有 `2_命令行批量转换.bat`（无界面批量跑）和 `3_关闭AI校对服务.bat`（只想腾显存时用，界面继续开着）。

### 6. 停止

用完要收干净，不然校对模型会留在后台一直占着五六 GB 显存。

- **推荐**：在启动窗口里按 `Ctrl+C`。程序会顺手把校对服务一起关掉，再按任意键关窗口
- **窗口已经关掉、或者不知道跑在哪**：双击 `4_停止听写台.bat`。它按命令行找到听写台的所有 Python 进程和 `llama-server`，逐个结束，最后打印当前显存占用量，确认真的释放了
- 只关浏览器标签页没用，后端还在跑；直接点窗口右上角的 `X` 会强制结束进程，不会触发清理，残留的 `llama-server.exe` 就用 `4_停止听写台.bat` 收掉

## 输出

结果写到 `output/`，文件名带原始文件名与时间戳：

| 文件 | 内容 |
|---|---|
| `*.txt` | 纯文本，一行一句；双语模式下一行原文一行译文 |
| `*.srt` | 标准字幕，双语模式下每条字幕两行 |
| `*.lrc` | 歌词格式 `[mm:ss.xx]` |
| `*.tsv` | 开始时间 / 结束时间 / 文本，制表符分隔 |
| `*.json` | 结构化结果，双语时每段多一个 `zh` 字段 |
| `*_原文.txt` / `.srt` | 只含源语言 |
| `*_译文.txt` / `.srt` | 只含中文译文 |
| `*_剪辑_<时间戳>.wav` / `.m4a` / `.srt` | 按文字稿剪出来的新音频和新字幕，见下面「剪辑音频」 |

勾了「区分说话人」时，txt / srt / lrc / tsv / json 里每条文本的行首都带「说话人N：」，时间轴不变。编号按开口顺序给，先说的人是「说话人1」；想换成真实姓名，直接在文字稿里把这三个字改掉再保存。

界面上每个页签各有一个保存按钮，点完直接下载，不用再去「生成文件」页签里翻：文字稿页签保存全套文件并下载 TXT，SRT 页签保存并下载 `.srt`，LRC 页签保存并下载 `.lrc`。文件同时留在 `output/` 里。

## 剪辑音频

长录音里总有几段是不想要的：开头结尾的空音、一段说废的话、一句吞了字的。

用法三步：

1. 照常识别，等文字稿出来
2. 在「文字稿」页签里把不要的那几行直接删掉（跟改错字一样，选中、删掉）
3. 切到「剪辑音频」页签，选好句间停顿，点「按文字稿剪辑并导出」

被删掉的那几行，对应的音频段就从录音里剪掉，剩下的按顺序重新拼成一条。切点做了 25 毫秒的淡入淡出（硬切容易「咔」一声），每段前后还多留了 80 毫秒，免得把轻声的字头剪掉。

**空音不用单独挑。** 重建的时候，句与句之间的静默本来就统一成「句间停顿」里选的那个间隔（默认 0.3 秒），几十秒的长停顿、开头结尾的空白，自然一起没了。想保留说话人的呼吸感，把这一项选成「保留原停顿」（最长保留 2 秒）。

剪完给三样东西，都在 `output/`：

| 文件 | 内容 |
|---|---|
| `*_剪辑_<时间戳>.wav` | 16 kHz 单声道，无损，体积大 |
| `*_剪辑_<时间戳>.m4a` | AAC 96 kbps，体积约 wav 的四分之一，发微信合适 |
| `*_剪辑_<时间戳>.srt` | 按新时长重算的字幕，跟剪出来的音频对得上 |

页面上能直接试听，听着不对就回去再调。原文件一个字都没动过，剪出来的是新文件，删错了重来一遍就行。

几句实话：

- 只能整行删，做不了波形级别的精细剪辑。要那种程度的编辑，Audacity 这类工具更合适
- 删掉一句，它前后就直接接上了。如果两句本来就是连着说的，接起来可能有点突兀，这时候把句间停顿调大一点
- 识别难免串行、漏行，删之前先扫一遍文字稿，别把想留的那句剪掉

## 实测性能

测试机：i5-13400F / 32 GB / RTX 4060 Ti 16 GB，Python 3.10。

| 任务 | 耗时 |
|---|---|
| 33 秒英文，不翻译（含 AI 校对） | 24.2 s |
| 33 秒英文，含双语翻译 | 27.6 s |
| 同上，模型已热加载 | 8.0 s |
| 跑完后点「只翻译」补 9 句中文 | 15 s（不重跑识别） |
| 68 秒双人通话，说话人分离 + 识别（含 AI 校对） | 28.2 s（其中分离 14.8 s，纯 CPU） |
| 68 秒音频剪成 47.6 秒（删掉 3 句） | 0.1 s 出 wav（解码 0.06 s），加 m4a 编码约 1 s |

## 目录结构

```
Speech2Text/
├── webui.py            # Gradio 界面、日志流、翻译/保存逻辑（约 1400 行）
├── asr_engine.py       # 双引擎、断句切分、对话录音逐轮识别、五种格式写出（约 640 行）
├── diarize.py          # 说话人分离：pyannote 分段 + 声纹聚类，切出对话轮次（约 120 行）
├── edit_audio.py       # 按文字稿剪音频：删段、拼接、切点淡化、重算时间轴（约 200 行）
├── proofread.py        # llama.cpp 服务管理、校对 / 重标点 / 翻译提示词（约 360 行）
├── cli.py              # 命令行批量入口
├── 1_启动语音转文字.bat
├── 2_命令行批量转换.bat
├── 3_关闭AI校对服务.bat
├── 4_停止听写台.bat    # 一键关掉界面进程与校对服务，并报告显存
├── term_dict.txt       # 术语统一表（写法归一）
├── 替换表.txt          # 固定替换表（人名 / 公司名，不走模型）
├── requirements.txt
├── models/             # 模型权重，不进仓库
├── tools/llama/        # llama.cpp 可执行文件，不进仓库
├── input/  output/     # 输入与产物，不进仓库
└── screenshots/
```

## 已知限制

- 只在 Windows 上验证过
- 双语翻译逐句请求模型，一小时的录音会明显变慢；长音频建议先转写、确认内容后再点「只翻译」
- 单行字幕按长度硬切（中文 40 字 / 外语 72 字符），极端长句仍可能切在语义中间
- 「只翻译」依赖内存里的上一次结果，关掉程序后失效，只能重跑
- 点窗口右上角的 `X` 关程序属于强制结束，退出清理不会执行，校对服务可能残留，需用 `4_停止听写台.bat` 收尾
- 勾了「区分说话人」时会自动跳过 AI 重新断句和双语翻译：重切句子会把已经对好的说话人轮次打乱，翻译也分不清谁说的。要译文就取消勾选，单独再跑一遍
- 说话人分离靠声纹聚类，两人音色特别接近、或者有人长时间不说话时，个别短句的归属可能含糊；人数选错了整份稿子的编号都会乱，所以先把「说话人数」选对
- 剪辑只能整行删，做不了波形级别的微调；删段后前后直接接上，句间停顿不合适就换个间隔重剪一遍
- 剪辑按 16 kHz 单声道重建，原录音若是 48 kHz 这一档，导出的音频会降到识别用的采样率
- `.bat` 文件为 GBK 编码以适配中文 cmd 环境

## 第三方组件与许可

本仓库的代码为原创，通过 pip 依赖和本地权重调用下列组件，未内嵌其源码：

| 组件 | 许可 |
|---|---|
| [openai/whisper](https://github.com/openai/whisper)（代码 MIT，`large-v3` 权重 Apache-2.0） | MIT / Apache-2.0 |
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[CTranslate2](https://github.com/OpenNMT/CTranslate2) | MIT / MIT |
| [FunASR](https://github.com/modelscope/FunASR)（工具包 MIT）、Paraformer / FSMN-VAD / CT-Transformer 权重 | MIT / Apache-2.0 |
| [Qwen3](https://github.com/QwenLM/Qwen3) 权重 | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)、[pyannote](https://github.com/pyannote/pyannote-audio) segmentation-3.0 权重、[3D-Speaker](https://github.com/modelscope/3D-Speaker) ERes2Net 声纹权重 | Apache-2.0 / MIT / Apache-2.0 |

模型权重需自行下载，各自遵循其模型卡上的许可条款。

## 关于这个项目

这个项目用到的模型和框架，其实都是现成的：语音识别有 Whisper 和 Paraformer，界面用的是 Gradio。最初的想法很简单，就是把这些技术组合起来，做成一个真正方便自己使用的工具。

做着做着才发现，很多看起来不起眼的小问题，反而最影响使用体验。于是我们一点点地改，慢慢有了现在这个样子。

- **字幕断句**：根据说话时的停顿重新分段，处理过长和过短的句子，兼顾中英文的阅读习惯。
- **文字纠错**：让模型找出错词，由程序核对原文并完成替换，保留说话者原本的表达。
- **标点处理**：加入标点后逐字核对文本，有改动就恢复原文。
- **双语翻译**：逐行处理和校验，保证原文与译文的位置对应。
- **对话录音**：先分辨谁在说话、按轮次切开再逐段识别，两个人接话时不会并成一句；同时把 AI 重新断句和翻译让开，免得打乱已经分好的轮次。
- **运行优化**：校对模型启动失败时自动回退到更小的模型，合理分配 CPU 和 GPU 资源，处理端口占用及模型缺失等问题。
- **界面调整**：根据实际使用感受，反复调整布局、字号、按钮和各种交互细节。

## 关于作者

这个项目由 mianhua007 和豆包（Doubao，昵称豆小满）共同完成。

我负责提出需求、测试功能和调整使用体验，豆包负责代码实现、问题排查和技术文档。开发过程中，很多细节都是边用边改的，有些功能也尝试过好几种实现方式。

整个过程让我学到了不少东西，也让我对借助 AI 开发软件有了更直观的认识。

这是一次挺有意思的尝试。希望它能给有相同需求的人带来一点便利。

## 致谢

项目公开之后，有几轮代码复查是 ChatGPT（昵称林小满，协助代码复查）做的：把源码贴过去请它挑毛病，再把结论拿回来逐条核对。它做的是静态阅读，不跑程序，但指出的问题基本都成立，其中有几处挺关键：

- 日语被路由到只支持中文的 Paraformer 引擎，识别结果基本不能用
- 校对用的 8B 模型装不下时不会自动降级到 4B，白白等两分钟
- 双语稿里某一句没翻译出来，界面少一行，保存后后面的字幕整体错位
- 文字稿编辑的三处问题：单语稿被两两配对、只翻译读的是旧结果、编辑后的字幕没真正写盘

每条意见的具体改法、验证和实测都在我这边完成，也顺便纠正过几处记错的行号。这几次提醒省了不少在真机上反复试的时间，一并谢过。

名字上留了点情分：最初用的助手是 ChatGPT，昵称「林小满」；豆包沿用了「小满」，前面带上自己的来历，就叫「豆小满」。日常两个名字都当「小满」来喊，需要分清的时候看前缀：林小满是帮忙复查代码的那个，豆小满是写代码、改界面、写文档的那个。

## 更新记录

每次改动都记在 [CHANGELOG.md](CHANGELOG.md) 里，包括改了什么和为什么改。

## License

[MIT](LICENSE)
