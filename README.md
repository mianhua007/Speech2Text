# 听写台 · Speech2Text

完全跑在本机的语音 / 视频转文字工具。Whisper large-v3 与 Paraformer 双引擎自动选路，本地 Qwen3 模型负责逐句校对、中文断句重标点和中英双语翻译。**全程不联网，音频不出本机。**

由 mianhua007 与 豆包（Doubao）协作完成，分工见文末。

![主界面](screenshots/01-bilingual.png)

## 它解决什么问题

现成的转写工具通常卡在三件事上：上传云端（隐私）、断句生硬（一句话三十秒不断）、同音字连篇（改起来比重新听一遍还费劲）。这个项目把三个环节拼起来：

- **识别**：Whisper large-v3（CTranslate2 + CUDA，float16）/ Paraformer（CPU onnxruntime，中文口语更稳）
- **断句**：按真实停顿切分——间隙 ≥ 0.6 秒且已积累 ≥ 6 字才断，短句再合并，单行上限中文 40 字、外语 72 字符且按词边界切
- **校对**：本地 llama.cpp 起 Qwen3，只让它输出「错词->正词」替换对，程序逐条校验存在性后定点替换。模型没有权限重写你的句子
- **重标点**：整段交给模型加标点，校验条件是「去掉全部标点后与原文逐字相同」，不符则整块回退，宁可不动也不改字
- **翻译**：逐句送模型译中文，行数对不上就退化逐行，原文照抄的一律置空

## 功能

- **双引擎 + 自动语种检测**：短音频、混合语言自动判断；中文/粤语走 Paraformer，其他语种走 Whisper，也可手动指定
- **中文断句重建**：Whisper 给的流水句会被重新切成适合字幕的长度
- **AI 校对**：同音字、重复字、英文术语、专有名词。配合 `替换表.txt`（不走模型、秒级硬替换）和 `term_dict.txt`（统一写法）
- **中英双语对照**：外语音频一行原文、一行中文译文；文本可直接编辑，改完同步写回 SRT / LRC
- **只翻译按钮**：跑完发现忘了勾翻译，点一下只补译文，不重跑识别
- **五套输出**：txt / srt / lrc / tsv / json；双语时额外输出「原文」「译文」两套单语版
- **实时日志**：运行中每行末尾有跳动的小点，长时间任务不会看起来像卡死

## 界面

| 双语对照 | 生成文件 |
|---|---|
| ![](screenshots/01-bilingual.png) | ![](screenshots/04-files.png) |

| 空态（自动检测语种） | 只翻译按钮 |
|---|---|
| ![](screenshots/03-options.png) | ![](screenshots/02-translate-button.png) |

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
- **显存**：Qwen3-8B-Q4_K_M 约需 5 GB；装不下就把 `Qwen3-4B-Q4_K_M.gguf` 放进 models/，`_pick_model()` 会自动降级
- **磁盘**：模型约 10 GB

## 安装

### 1. 代码与依赖

```bat
git clone <this-repo> Speech2Text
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
```

faster-whisper 的模型直接下整个仓库的 `config.json`、`preprocessor_config.json`、`model.bin`、`tokenizer.json`、`vocabulary.json` 五个文件放进 `models/faster-whisper-large-v3/` 即可。

### 3. 校对 / 翻译服务（可选）

不装也能用，只是没有 AI 校对、重标点和双语翻译。装的话：

1. 从 [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) 下载 Windows CUDA 包，解压到 `tools/llama/`，确认里面有 `llama-server.exe`
2. 把 GGUF 模型放进 `models/`：

| 文件 | 大小 | 说明 |
|---|---|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4.68 GB | 首选，14B 实测更差已放弃 |
| `Qwen3-4B-Q4_K_M.gguf` | 2.33 GB | 显存不足时的降级项 |

### 4. 启动

双击 `1_启动语音转文字.bat`，浏览器打开 `http://127.0.0.1:7860`。

另有 `2_命令行批量转换.bat`（无界面批量跑）和 `3_关闭AI校对服务.bat`（释放显存）。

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

## 实测性能

测试机：i5-13400F / 32 GB / RTX 4060 Ti 16 GB，Python 3.10。

| 任务 | 耗时 |
|---|---|
| 33 秒英文，不翻译（含 AI 校对） | 24.2 s |
| 33 秒英文，含双语翻译 | 26.6 s |
| 同上，模型已热加载 | 8.0 s |
| 跑完后点「只翻译」补 9 句中文 | 15 s（不重跑识别） |

## 目录结构

```
Speech2Text/
├── webui.py            # Gradio 界面、日志流、翻译/保存逻辑（约 1250 行）
├── asr_engine.py       # 双引擎、断句切分、五种格式写出（约 570 行）
├── proofread.py        # llama.cpp 服务管理、校对 / 重标点 / 翻译提示词（约 360 行）
├── cli.py              # 命令行批量入口
├── 1_启动语音转文字.bat
├── 2_命令行批量转换.bat
├── 3_关闭AI校对服务.bat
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
- `.bat` 文件为 GBK 编码以适配中文 cmd 环境

## 第三方组件与许可

本仓库的代码为原创，通过 pip 依赖和本地权重调用下列组件，未内嵌其源码：

| 组件 | 许可 |
|---|---|
| [openai/whisper](https://github.com/openai/whisper)（代码 MIT，`large-v3` 权重 Apache-2.0） | MIT / Apache-2.0 |
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)、CTranslate2 | MIT / MPL-2.0 |
| [FunASR](https://github.com/modelscope/FunASR)（工具包 MIT）、Paraformer / FSMN-VAD / CT-Transformer 权重 | MIT / Apache-2.0 |
| [Qwen3](https://github.com/QwenLM/Qwen3) 权重 | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 |

模型权重需自行下载，各自遵循其模型卡上的许可条款。

## 这个项目的价值在哪

模型不是这里训的，Gradio 不是这里写的，Whisper 和 Paraformer 都是现成的。这个项目做的是两件更难被替代的事：**把四个互不相识的部件装成一台能用的机器**，以及**把每一处会出错的地方钉死**。

具体是这些：

1. **断句重建**。Whisper 原生分段经常一口气三十秒不断，Paraformer 交出来是整段流水。这里按真实语音停顿切（间隙 ≥ 0.6 秒且已积累 ≥ 6 字），短句再合并，超长句先按句末标点分句、单句仍超长才按词边界切——所以外语不会切在单词中间。
2. **不让模型改你的话**。让模型改错字不难，难的是让它改完仍然认得原文。这里的做法是：模型只输出「错词->正词」替换对，程序逐条回原文里校验是否存在，存在才替换，且长度限死在 12 字以内。模型没有权限重写句子、删内容、换说法——这是绝大多数"大模型润色字幕"方案的失败点。
3. **重标点必须可回退**。整段交给模型加标点后，校验条件是「去掉全部标点后与原文逐字相同」，不符就整块退回原样。宁可没有标点，也不许它改字。
4. **双语逐行对齐**。一次送 8 行进去，模型会合并成 5 行输出——这是实测过的。所以改成逐行送、逐行验，行数不对自动退化处理，原文照抄的译文一律置空，避免"英文一行中文一行"错位。
5. **工程上的可用性**。8B 装不进显存就自动降到 4B；双击 bat 先探测端口，避免重复启动报占用；Whisper 走 CUDA、Paraformer 留在 CPU，两个不抢显存；模型缺失时报清楚缺哪个，而不是丢一个 traceback。
6. **把 demo 表面改造成工具表面**。Gradio 默认长得像个演示页。这里解决的是具体问题：form 作用域把边框全清零（要更高特异性才画得回来）、上传文件后容器高度跳变、日志滚到底时首行被切掉（用遮罩渐隐）、hover 高亮被内联样式吃掉（改用 outline 叠加）、五个页签高度不一致。这些不是调颜色，是把一个组件库的默认观感掰成工具的样子。

## 关于作者与分工

这个项目由 **mianhua007** 与 **豆包（Doubao，昵称林小满）** 对着同一个屏幕逐轮改出来：

- **mianhua007** 负责"要什么"和"够不够好"：提出全部功能需求与验收标准，逐轮打磨界面（横平竖直、字号收敛两档、功能区卡片化、虚线框与悬停反馈、图标按钮位置），用真实音频验证结果，并做了每一个取舍——比如宁可多等 10 秒也要换更准的断句、翻译默认不自动勾选、保留 Whisper 语种下拉。
- **豆包** 负责"怎么做"：代码实现与算法设计（停顿断句、替换对校验、逐字比对回退、逐行翻译对齐）、Gradio 样式覆盖与调试、性能调优，以及本 README、部署说明与迁移文档。

分工的实质是：**判断、审美和验收标准来自人，实现、排错和重复劳动来自模型。**这个项目里没有一行是"模型自己决定要做成这样"的。

## License

[MIT](LICENSE)
