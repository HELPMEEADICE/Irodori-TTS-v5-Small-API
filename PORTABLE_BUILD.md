# 便携构建和迁移验收

## 用户操作

完整包和 NoModel 包二选一，完整解压至独立的可写目录。不要在压缩文件管理器内直接运行。建议根路径短于 80 个字符，避免触及旧版解压器路径限制。校验压缩包可用 `Get-FileHash .\*.zip -Algorithm SHA256` 与 dist/SHA256SUMS.txt 逐项核对。运行 `check_env.bat` 测 CUDA，`download_models.bat --verify` 测本地模型。NoModel 包首次须用 `download_models.bat` 在线修复。双击 `run-small.bat` 启动，等待 /healthz 可以访问。

## 已执行的异地检查

2026 年 12 月 16 日，同一台 Windows x64 机器，测试目录包含空格和中文。先解压运行环境并独立复制程序与模型，再与开发目录同步移除 PEFT 和 Accelerate。未向两个参考项目写入文件。桌宠 ABI 的可选集成测试只读导入原桌宠，独立服务及 benchmark 不需要它。

| 项目 | 验收结果 |
|---|---|
| 路径 | 嵌入解释器 sys.executable 指向测试目录，sys.path 仅为包内标准库 ZIP、解释器目录、Lib/site-packages 与项目根目录 |
| 系统依赖 | 子进程 PATH 只保留 Windows 和 System32，未使用系统 Python、Git、CUDA Toolkit 或 Qwen 环境 |
| 显卡 | check_env.bat 通过，支持 sm_120 的 PyTorch CUDA 12.8，FP32、FP16、BF16 矩阵运算正确 |
| 六个模型资源 | 独立复制，不是软链接，SHA256 全通过。Tokenizer 与文本编码器未从全局缓存读取 |
| 断网条件 | 新建项目缓存，强制 Hub 和 Transformers 离线。服务进程通过 Python audit hook 拒绝外部 DNS 和 socket.connect。保留回环 HTTP。未禁用系统网卡，未做全系统抓包或物理拔网线测试 |
| BAT | 默认 127.0.0.1 端口 9880 启动并预热成功。重复启动提示 WinError 10048，不会终止已有服务。/control 的 exit 已验证 |
| 合成 | benchmark.bat 真实输出日语 WAV，中文和空格参考路径、混合参考、连续请求与并发通过，详见 BENCHMARK.md |
| API | 25 次独立 HTTP 调用通过。原桌宠的 HTTP 请求与原生播放解码通过。无第三方角色素材入包 |

异地副本 logs 目录的 path.log、check-final.log、models.log、port.log、final.log、final-client.log 和 idle.log 可供本机复核。记录及测试音频不随包分发。测试限于本机驱动及系统组件，其他机器、超长路径及真实 CUDA OOM 未验证。

## 开发者重建

- Python 3.12.10 官方 x64 embeddable，满足上游 Python >=3.12。`python312._pth` 只写相对路径，显式加入 Lib/site-packages 和 ..，不启用 import site。启动时使用 -B -s -X utf8。通过 `build_venv\python.exe -m pip` 操作包内 pip，不依赖 Scripts 目录的绝对路径启动器。
- 已交付的环境可用 `build_venv\python.exe -m pip check` 检查。另提供 `tools/build_runtime.ps1`，用于不含 build_venv 的独立源码副本。通过 PowerShell 运行，校验上游解释器与 pip，安装 requirements-lock.txt。此重建脚本做过语法检查，未重新执行全套在线安装。原始部署按同一版本分批安装并已测试。
- 代码基于 [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS/tree/11323a100b0cef526a836c9af6c6a058b677e3b8) 的推理模块，变更见 CHANGELOG.md。训练、Gradio、TorchCodec 和单独的 FlashAttention 均不需要。音频通过 SoundFile 和 PyAV 处理。
- 构建前确认 config.yaml、两个示例 voice.json 未含私有信息，dist 无需保留的同名文件。执行 `build_venv\python.exe -B -X utf8 tools\build_portable.py`。工具先验证模型，再压缩嵌入环境并生成两份 ZIP64 和摘要。模型按原始字节保存，避免低收益的重复压缩。需要至少 18 GB 可用空间。`--runtime-only` 和 `--reuse-runtime` 供分段构建使用，依赖变更后必须重新生成中间包。
- 清单限定六个模型资源，排除 Git 历史、训练目录、用户音频、日志、测试输出、缓存和字节码。打包前应人工确认源码目录中没有新放入的个人文件。依赖许可限制见 licenses/THIRD_PARTY.md，两个包均为私用备份。
