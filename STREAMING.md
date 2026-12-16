# 桌宠增量语音

桌宠地址填 http://127.0.0.1:9880/ ，选择 Japanese，打开流式。旧进程可能缓存过同一 URL 的流式拒绝，重启桌宠可清除。服务使用工作目录内的 Python 和权重。dist 未更新。

| 启动方式 | 桌宠行为 |
| --- | --- |
| run-small-realtime.bat 或 run-small.bat --realtime | 公布默认声音，自动按角色名匹配 voices 子目录中的预设。聊天增量文本通过 WebSocket 发送，收到第一段即可入队。不传桌宠本地音频路径。建议在 voices/角色名/voice.json 配置同名 name 和 reference_audio，并将 voice_caption 留空。未匹配使用 default，出厂 default 无固定音色 |
| run-small.bat | 保留桌宠原有角色 MP3 自动克隆。桌宠先等回复文本收完，再请求根接口，服务逐段合成和返回。其他调用方仍能直接用 WebSocket |

增量输入要求客户端产生 TTSInput。关闭翻译到所选语言，聊天窗口的 tts.request.before 插件订阅也可能阻止增量输入。预设模式的固定文本走 NDJSON。桌宠在 WebSocket 首包前失败可等待完整文本后转 HTTP，NDJSON 首包前失败可回退到 ID 下载，根接口流式被拒可去掉变速或重试 close。已发音后重放会重复内容，不能依赖自动重试。预设模式的原客户端没有传 speed_factor。

## 声音何时可用

标准 Small RF 每步更新整个目标序列。irodori_tts/model.py 中 JointAttention.geometry 将有效目标帧与条件拼入同一键掩码，目标帧之间没有因果遮罩。KV 缓存复用固定条件，不能冻结左侧的生成结果。irodori_tts/codec.py 的 decode_latent 一次调用 model.decode，包内 dacvae/model/dacvae.py 的 DecoderBlock 包含非因果膨胀残差卷积，独立切 latent 会丢上下文。早期 RF 步输出也仍在去噪。

本实现按短语独立执行时长预测、完整 40 步和 FP32 Codec。HTTP 先发出当前段再安排下一段。WebSocket 在推理同时继续接收文本。单一短句只有一包，须等该句完成。无法保证跨句语调、音色、停顿与整段一致，特别是无参考的声音设计。建议给固定参考。长词、数字及跨段标签可能被切开，复杂标签或要求精确整句时长时用非流式。短段密集、排队或高倍速可能造成播放间隙。

按句末标点、换行、至少六字符后的逗号或顿号提交。40 字内找不到边界时优先空格，否则硬切。WS 另在缓存至少 8 字且 350 ms 未收到输入时提交，结束时刷新尾句。每次最多 4096 字、128 个可读段。根接口仍先应用 cut_punc。chunk_size=8 为兼容字段，不控制 RF 帧数。

## 线路格式

* GET/POST / 使用 stream_mode=normal、media_type=ogg、stream_format=framed。application/octet-stream 中每个独立 Vorbis 文件前有四字节大端无符号长度。按长度重组，不依赖 HTTP 分块边界。未指定 framed 的 Ogg 为连续逻辑流。Qwen 源码直接发送 Ogg，桌宠额外支持上述长度封装。
* POST /v1/audio/speech 使用 text 和 stream=true 得到 application/x-ndjson，每行 {"output":{"audio":{"data":"…"}}}，内容为 Base64 单声道 PCM16LE 24000 Hz。stream=false 仍返回 ID。
* input 模式、根接口和原生接口可流式返回 48000 Hz 音频。推荐 response_format=pcm。多段 WAV 仅有一个 RIFF 头，长度字段为 0xffffffff，读到 EOF。FLAC 需 framed，MP3 建议 framed。多段不接受 seconds 或 continuation_wav。X-Sample-Rate 和 X-TTS-Segments 在首包前返回。首段失败返回 HTTP 错误，之后失败中断连接，接收方应核对段数。
* WS /api-ws/v1/realtime 收到 session.created 后 15 秒内发送 {"type":"session.update","session":{"model":"irodori-tts-v5-small","voice":"default","language_type":"Japanese","mode":"server_commit","continuous":true,"response_format":"pcm","sample_rate":24000}}。收到 session.updated 后发送多次 {"type":"input_text_buffer.append","text":"こんにちは。"}，最后发 {"type":"session.finish"}。并行接收 response.audio.delta 的 delta 字段，编码同 NDJSON。正常结束依次为 response.done（response.status 为 completed）、session.finished。无输入超时 120 秒。异常发 error.error.message（事件 type 为 error，字段 error.message）并关闭。response.cancel 或 session.cancel 丢弃后续段，返回 cancelled 和结束事件。桌宠取消时直接断连。
* 每段独立排入原有 FIFO。断开或取消会停止等待及后续调度。运行中的单段仍持锁至结束。healthz 中 inference_busy 为推理锁状态，jobs_finished 统计已退出的作业（含失败），pending 含运行和等待。仅在隔离测试实例上按差值归因。

## 复测

在项目根目录分别启动对应模式，加 -p 19889。下列脚本需要空闲独立测试实例。client.py 会修改并重置默认参考。桌宠测试用匹配其扩展的 Python 3.14，-I -B 只读导入，aiohttp 可从本项目 cache/clientdeps 加载。--play 使用默认设备实际播放，省略时仅解码。

```bat
build_venv\python.exe -B tests\test_queue.py
build_venv\python.exe -B tests\client.py --url http://127.0.0.1:19889
build_venv\python.exe -B tests\streaming.py http://127.0.0.1:19889
py -3.14 -I -B tests\bandori.py "C:\path\to\BANDORI-PET-REV" http://127.0.0.1:19889 --play
rem 改为 --realtime 模式后
curl.exe "http://127.0.0.1:19889/change_refer?refer_wav_path=outputs/benchmark/clone.wav"
py -3.14 -I -B tests\bandori.py "C:\path\to\BANDORI-PET-REV" http://127.0.0.1:19889 --ws --play
```

## 2026-12-16 本机结果

RTX 5080 Laptop，标准 Small RF 默认 40 步，CUDA BF16，CUDA FP32 Codec，端口 19889。原 TTSRequestWorker 和原生 prepare_playback、NativeOutput 实测。单位秒，从启动 worker.run（NDJSON 为进入 _run_qwen_http）到 audio_ready 回调、解码完成及末包回调，未含模型进程启动。每行是一次两段测试，非统计分位数。

| 路径 | 首包 | 可播放 | 末包 | 首段时长 |
|---|---:|---:|---:|---:|
| 根接口 MP3 参考 A，Ogg | 1.5280 | 1.5298 | 1.9586 | 1.2625 |
| 根接口 MP3 参考 B，Ogg | 0.9623 | 0.9634 | 1.5187 | 1.2003 |
| NDJSON example | 0.5390 | 0.5390 | 1.2344 | 1.3200 |
| WS 预热后首次引用 clone.wav | 2.1599 | 2.1600 | 2.7580 | 1.4000 |
| WS 取消测试后复用参考 | 0.6477 | 0.6477 | 1.1872 | 1.4000 |

HTTP 三次首包回调内入队后，healthz 均为忙且只结束 1 个作业，末包均为空闲且结束 2 个。WS 在第一包回调里才发送第二句并 finish。原生输出第二包入队前均未空闲，末包后轮询至排空。没有测扬声器物理延迟、主观音质或窗口 UI。日志见 logs/pet-stream.log、pet-ws.log、pet-ws-warm.log。

两路并发 NDJSON 首末包分别 0.932/1.934、1.335/2.403 秒，首段均 1.40 秒，种子不同且输出不同。原桌宠 --ws --cancel 在首段运行时取消，无音频回调，仅退出一个作业，随后正常播放。WS response.cancel、4097 字错误、停顿提交、HTTP 断开、WAV 流、25 次 HTTP 回归及模拟队列 429/504 和恢复通过。见 logs/streaming-test.log 和 logs/regression.log。