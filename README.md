# Irodori-TTS-v5-Small · Windows 便携 API

在 Windows x64 上运行本地日语语音合成服务。支持参考音频、情绪描述、OpenAI 兼容语音接口和 WebSocket 流式合成。标准 Small 模型默认使用 40 步 RF 推理，模型和 Codec 常驻单个进程。本版本未启用 SilentCipher 水印和 LoRA。其他语言的发音质量未经验证。

[接口兼容性](API_COMPATIBILITY.md) · [桌宠与流式协议](STREAMING.md) · [性能优化与回退](PERFORMANCE.md) · [便携包构建](PORTABLE_BUILD.md) · [第三方许可](licenses/THIRD_PARTY.md)

## 从 GitHub 源码启动

仓库仅包含源码、配置和声音预设示例。首次安装需联网，建议使用支持 CUDA 12.8 的 NVIDIA 驱动和至少 8 GB 显存。在 PowerShell 中依次执行以下命令，每一步成功后再继续。

```powershell
git clone https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API.git
cd Irodori-TTS-v5-Small-API
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\build_runtime.ps1
.\download_models.bat
.\run-small.bat
```

构建脚本会安装独立的 Python 3.12 运行环境并检查 CUDA。已有 `build_venv` 时可用 `.\check_env.bat` 检查环境。服务启动后访问 [健康检查](http://127.0.0.1:9880/healthz)，再按[合成与声音库](#合成与声音库)发送请求。服务无认证，建议保留默认的本机监听地址。

## 给台词指定情绪

在合成请求中加上 `emotion_text`。例如向 `POST /` 发送以下 JSON，只有 text 里的日语台词会被朗读。

```json
{
  "text": "今日は一緒に過ごせて、本当によかったよ。",
  "emotion_text": "开心，带着一点害羞",
  "seed": 42
}
```

可以同时传 `refer_wav_path`、多参考音频或预设名。常见中文词如开心、难过、温柔、生气、害羞、撒娇、紧张、惊喜、耳语、语速慢一点支持离线转换，可用逗号组合。完整词表见 [api/emotion.py](api/emotion.py)。自由描述推荐日语或英语，例如 `少し緊張しながらも、嬉しそうに話す`。无法完整匹配的中文描述会原样交给模型，效果没有保证。

三个 HTTP 合成接口和 WebSocket 的 `session.update.session` 都支持这个字段。流式合成时同一描述应用到每段。已有服务需重启后加载新代码。

## 使用已构建的便携包

1. 将完整 ZIP64 包解压到独立的可写目录。预留至少 12 GB 解压空间，若同时保存压缩文件建议留 22 GB。推荐 Windows x64、16 GB 以上内存、兼容 CUDA 12.8 的 NVIDIA 驱动和 8 GB 以上显存。8 GB 为建议值，实测设备为 RTX 5080 Laptop 16 GB。
2. **完整包可直接离线启动**。NoModel 包需联网双击 `download_models.bat`，看到全部校验通过再继续。`check_env.bat` 测试 CUDA，不会下载资源。无需安装 Python、Git、FFmpeg、CUDA Toolkit 或修改 PATH。
3. 双击 `run-small.bat`。首次启动可能需要等待驱动、杀毒软件及模型初始化。看到 `Application startup complete` 后打开 [健康检查](http://127.0.0.1:9880/healthz)。返回 JSON 表示预热已完成。用 Ctrl+C 停止。
4. 需要进一步减少推理显存时用 `run-small-lowvram.bat`，将 Codec 放到 CPU。服务运行后双击 `benchmark.bat`，在 `outputs/benchmark` 查看音频和 results.json。普通 API 请求只把结果交给调用方。

当前源码默认配置在 RTX 5080 Laptop 上预热后张量常驻约 2.65 GiB。连续合成不同长度的音频时，服务复用 CUDA 图和解码缓冲区。合成长句后，PyTorch 会保留部分空闲显存供后续请求使用。详见 [混合长度测试与回退设置](PERFORMANCE.md)。配套 Python 3.12.10、torch 和 torchaudio 2.10.0+cu128，包含 sm_120。没有强制启用独立 FlashAttention 或 torch.compile。使用上游 SDPA 路径和上下文 KV 缓存。

源码默认开启长句分块解码。启动后可通过 `/healthz` 的 `info.tiled_decoder` 查看本机是否通过 FP32 逐位自检。在 16 GiB 显卡上将 PyTorch 限制到 6 GiB 并模拟 8 GiB 卡的缓存策略，连续合成 10 条 60 秒音频的预留峰值约 5.1 GiB。尚未在实体 8 GiB 显卡上验证。测试方法、启动开销与关闭方式见 [长句解码测试](PERFORMANCE.md)。

## 配置、模型与修复

- 启动参数覆盖 `config.yaml`，再回退到内置默认值。例如 `run-small.bat -p 19880 --device cuda:0 --dtype bfloat16`。若 9880 已占用，脚本会退出，请使用其他端口。显式 `-a 0.0.0.0` 可开放监听。服务无认证，能读取本地音频，只能在可信环境使用。控制路由仅允许回环来源。
- `device` 可选 auto、cuda、cuda:0、cpu。auto 优先 CUDA。`dtype` 可选 auto、bfloat16、float32、float16。CPU 使用 float32。CUDA 默认优先 BF16，FP16 为本包扩展，仅验证了短句。显存不足时缩短输入或切换低显存版。驱动过旧时先升级驱动，CPU 可用 `run-small.bat --device cpu`。
- [锁定清单](models-lock.json) 含来源、提交、大小及 SHA256。主模型、随附 Tokenizer 和 Codec 权重来自 ModelScope 的 Aratako 仓库，与 Hugging Face 对照校验。ModernBERT 配置及参数在主检查点内。两份说明文件取自 Hugging Face。服务强制本地资源，外部下载由独立工具处理。
- `download_models.bat --verify` 仅离线校验。`download_models.bat --source auto` 自动修复，先用已核验的 ModelScope 文件，失败时回退 Hugging Face。`--source huggingface` 可补齐所有文件。`--source modelscope` 严格限定来源，两份说明文件若缺失需用 auto 补齐。工具保留中断的 .part，支持 Range、重试、显示进度与跳过已校验文件。也可执行 `build_venv\python.exe -X utf8 tools\download_models.py --verify`。

## 合成与声音库

在根目录打开 PowerShell，用以下请求建立第一条参考音频。示例使用 curl.exe 发送 UTF-8 文件以避免 Windows 引号转义。

```powershell
$body = '{"text":"今日は久しぶりにみんなで練習できて、本当に楽しかったね。","voice_caption":"明るく澄んだ若い女性の声","seed":42}'
[IO.File]::WriteAllText("$PWD\outputs\request.json", $body, [Text.UTF8Encoding]::new($false))
curl.exe -f -H "Content-Type: application/json" --data-binary "@outputs/request.json" http://127.0.0.1:9880/v1/irodori/synthesize -o outputs/ref.wav
```

以下 Python 示例使用上一步的文件。用包内 `build_venv\python.exe -X utf8` 运行。只使用已授权录音或自己的合成样本。

```python
from pathlib import Path
import requests
base = "http://127.0.0.1:9880"
def speak(route, filename, **body):
    r = requests.post(base + route, json=body, timeout=120)
    r.raise_for_status()
    Path(filename).write_bytes(r.content)
    print(r.headers["X-TTS-Stats"])

speak("/", "outputs/clone.wav", text="今日も一日お疲れさまでした。",
      text_language="ja", refer_wav_path="outputs/ref.wav", streaming_mode=False)
speak("/v1/irodori/synthesize", "outputs/style.wav",
      text="[cheerful and animated]おかえりなさい！ずっと待ってたよ！",
      reference_audio=["outputs/ref.wav", "outputs/clone.wav"],
      style_caption="明るく元気で、嬉しそうに話す", seed=42, num_steps=40)
speak("/v1/audio/speech", "outputs/example.mp3", model="irodori-tts-v5-small",
      input="今日はとても楽しかったね。", voice="example", response_format="mp3")
```

- `voice_caption` 描述音高、音色等人物特征，与参考音频二选一。仅有描述不能保证每次音色相同。需要固定音色时可将满意的结果保存为参考。`style_caption` 描述整句情绪和语气。文本可用 `[soft inhalation]` 或 `<whisper>おやすみ。</whisper>` 等标签。
- 复制 `voices/example` 为新目录，修改 `voice.json`，例如 `{"name":"myvoice","reference_audio":["ref1.wav","ref2.flac"],"voice_caption":"","style_caption":"穏やかに話す","language":"ja"}`。音频路径相对于该目录。未指定参考时会查找同目录 reference.wav。请将预设中的声音描述留空后再添加参考。每次列举和按名使用时重新扫描。`voices.default_voice` 控制默认预设。
- HTTP 直接给出路径时，相对路径基于服务根目录，也可使用 Windows 绝对路径。推荐清晰、无背景声的同一说话人 WAV、FLAC 或 MP3。参考按顺序拼接，默认逐条归一到 −16 dB 并限制峰值，检查点上限 120 秒。32 项 LRU 按路径、纳秒修改时间、大小、归一化参数和时长限制复用特征。
- `GET /v1/voices` 列举声音。`POST /change_refer` 传 `{"refer_wav_path":"outputs/ref.wav"}` 修改进程共享的默认参考，传 `{"reset":true}` 恢复。原生接口未指定预设时独立选择音色。

## 原生参数和旧客户端

`POST /v1/irodori/synthesize` 返回单段音频。默认 48 kHz 单声道 PCM16 WAV。校验复用上游 [请求定义](irodori_tts/request.py)，不开放服务器端任意张量反序列化、适配器目录或多候选输出。

| 参数 | 含义和默认值 |
|---|---|
| text、reference_audio | 日语文本，音频可传路径或路径数组。文本上限 1024 tokens，两种 caption 各 256 tokens |
| seed、num_steps | 种子默认随机。步数为正整数，默认 40，steps 是别名 |
| seconds、duration_scale | 默认预测时长，可指定正秒数。预测倍率默认 1，须大于 0 |
| min_seconds、max_seconds | 最短默认 0.5 秒，最长由检查点限制为 60 秒。超过上限请分句 |
| continuation_wav、original_text | 成对给出已有音频和原文，text 只写续句，返回新合成部分 |
| cfg_guidance_mode | independent 或 alternating，默认前者 |
| cfg_scale_text、cfg_scale_speaker、cfg_scale_voice、cfg_scale_style、cfg_scale_tag | 默认分别为 3、5、3、5、5。建议使用非负值，条件缺失时相应引导无效 |
| cfg_min_t、cfg_max_t | 默认 0.5 至 1.0，voice、style、tag 各自的 cfg_min_t_* 默认 0.7 |
| ref_normalize_db、ref_ensure_max、max_ref_seconds | 默认 −16、true、检查点限制。归一化目标传 null 可关闭，参考时长上限传非正值可解除 |
| speed、response_format | 保音调后处理 0.25–4 倍。支持 wav、mp3、flac、ogg、pcm |

BANDORI-PET 的 TTS 地址填 `http://127.0.0.1:9880/`，语言选 Japanese，开启流式。要边输入边播，请启动 [run-small-realtime.bat](run-small-realtime.bat)，关闭翻译并配置同名声音预设。见 [流式使用与实测](STREAMING.md)。默认健康检查不公布默认声音，桌宠会传角色参考路径。若需通过预设名选音色，可在配置中打开 `compatibility.advertise_default_voice` 并重启。非流式下 Qwen 的 `text` 请求返回音频 ID，OpenAI 的 `input` 请求直接返回音频。详见 [完整协议、错误与桌宠验收](API_COMPATIBILITY.md)。

## 常见问题与使用边界

- 501 表示 LoRA 不可用，请移除 lora_id。429 表示等待队列已满，504 表示排队超时。默认允许 16 条等待、120 秒排队，单模型串行执行。不要启动多个 Worker。
- 音频为空或报 400 时检查日语文本、文件是否在服务端存在，以及声音描述与参考是否冲突。需要修复模型时关闭服务再运行下载工具。不要只移动 build_venv 或 models 子目录。
- [上游代码](https://github.com/Aratako/Irodori-TTS)、[主模型](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) 和 [Codec 权重](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) 标注 MIT。不得在没有明确同意时克隆或冒充他人，不得用于欺骗和虚假信息。声音设计可能偶然接近真人。使用者负责取得授权并遵守当地规定。
- 压缩包仅作本机部署和备份，未公开上传。请阅读 [第三方许可和再分发限制](licenses/THIRD_PARTY.md)、[构建和迁移](PORTABLE_BUILD.md) 及 [变更记录](CHANGELOG.md)。
