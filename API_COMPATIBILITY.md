# HTTP 迁移与兼容性矩阵

对照本机 Qwen 项目 `api-qwen.py` 的路由实现、`run-1.7b.bat` 的启动参数及 BANDORI-PET-REV 的 `bandori_audio/tts_manager.py`、`tts_realtime.py`。这里的兼容程度描述协议，声音、模型及采样机制不同。默认地址为 `http://127.0.0.1:9880`。只处理日语合成。

| 路由 | 程度 | 请求与成功响应 | 差异与错误 |
|---|---|---|---|
| GET /healthz | 映射兼容 | JSON 含 model、default_voice、capabilities，另有 info、pending | 默认 default_voice 为 null，continuous_text_to_audio 为 true |
| GET /v1/voices | 映射兼容 | data 数组，每项为 voice、speaker_name、supported_models | 从本地预设读取，无法调用 Qwen 训练角色 |
| POST /v1/audio/speech，text 模式 | 映射兼容 | model、text、voice、language_type、stream=false。返回 `{"output":{"audio":{"id":"…"}}}` | 无效 model、voice、文本等返回 400。允许缺省 voice。非流式返回 WAV ID，stream=true 逐段返回 NDJSON |
| GET /v1/audio/{audio_id} | 完全兼容 | 24 kHz、单声道 PCM16 WAV，audio/wav | 进程内最多 32 个，生成后 300 秒过期，失效 404 Audio unavailable |
| POST /v1/audio/speech，input 模式 | 新增 | input 优先于 text，voice 默认使用配置值。直接返回音频 | 无 ID，支持下表中的格式 |
| GET、POST / | 映射兼容 | text 必填，直接返回音频，默认 WAV | 空文本或找不到参考音频返回 400。允许纯声音设计。原接口非流式只输出 WAV |
| GET、POST /change_refer | 映射兼容 | refer_wav_path、prompt_text，成功返回 `{"code":0,"message":"Success"}` | 检查路径，缺失 400。新支持 JSON `{"reset":true}` 清除。所有客户端共享，重启失效 |
| GET、POST /control | 部分兼容 | command 为 restart 或 exit，先答复 JSON null 后执行 | 限本机回环地址，远程 403，未知命令 400 |
| GET /lora/list | 映射兼容 | active_lora_id、active_speaker、loras。固定空字典 | 无 Qwen 说话人，active_speaker 为 null；loras 始终为 {} |
| GET、POST /lora/switch、/lora/unload | 不支持 | 返回 501 | 桌宠忽略卸载响应，继续调用参考音频合成 |
| POST /v1/irodori/synthesize | 新增 | text 配合原生选项，直接返回音频 | 未指定 voice 时独立于默认预设和 /change_refer |
| WebSocket、NDJSON 与分段推理 | 支持 | /api-ws/v1/realtime、speech 和根接口 | 见 [流式协议和验收](STREAMING.md) |

## 参数与错误

GET 传 URL 编码的查询。POST 接受 UTF-8 JSON 对象、URL 编码表单或 multipart 文本字段，正文覆盖同名查询项。参考音频只传服务端本地路径，禁止 UNC，不接受上传数据或 URL。表单可以重复传 reference_audio。服务没有身份验证，允许读取本地音频，勿暴露在不可信网络。使用代理时不要转发控制路由。

| 字段 | 行为 |
|---|---|
| emotion_text、emotion、emo_text、instructions、instruct | 按列出顺序读取首个非空字符串，转换为原生 style_caption。显式非空 style_caption 优先，其次是情绪文本，再取预设语气。非法类型返回 400。仅控制说话方式，不参与朗读或参考文本匹配。适用于根路径、speech 的 input 和 text 模式、原生接口以及 WebSocket 的 session.update.session |
| model | speech 接受 irodori-tts-v5-small 和原服务唯一标识 qwen3-tts-1.7b。缺省选前者 |
| text、input | 字符串 1–4096 字符，拒绝纯空白。还受实际模型 token、时长上限约束 |
| text_language、text_lang、language_type、prompt_language、prompt_lang | 接收但不触发翻译或语言切换 |
| reference_audio、refer_wav_path、ref_audio_path、ref_wavs、ref_wav | 按列出次序取首个非空值。字符串或路径数组，相对项目根目录。推荐 WAV、MP3、FLAC |
| prompt_text | 接收但不用于克隆。音频续写另用 original_text |
| voice、speaker | 预设名，voice 优先。已给出参考音频时忽略旧 speaker。显式音频覆盖预设参考音频，voice_caption 与参考音频互斥 |
| cut_punc | 根路由按换行及指定的中日英文常见标点分句，忽略纯标点行，最多 64 段。结果按顺序拼接 |
| temperature、top_k、top_p、chunk_size | 接收并忽略。没有映射到扩散参数 |
| stream_mode、streaming_mode、stream | 缺省关闭，接受 false、0、off、close、c。任一为 true、normal、n 等开启流式，stream_format=framed 请求长度前缀 |
| speed、speed_factor | speed 优先，默认 1.0，范围 0.25–4。内置 PyAV 的 FFmpeg atempo 保音调变速，可能有微小长度差异；原生预测时长另用 duration_scale |
| response_format、media_type | 前者优先，默认 wav。wav 为 audio/wav；mp3 为 audio/mpeg；flac 为 audio/flac；ogg 为 Vorbis audio/ogg；pcm 为无头单声道小端有符号 16 位 audio/pcm |
| seed、num_steps、cfg_scale_text 等 | 交给 Irodori 推理层，见 README。seed 可复现采样条件，不保证跨显卡逐字节相同 |
| lora_id | 非空返回 501。仅基础模型，不加载任何适配器 |

非流式合成成功后 X-Sample-Rate 给出采样率，X-TTS-Stats 是紧凑 JSON，包含 queue_s、encoding_s、audio_s、segments 和引擎统计。分句时以秒计的各阶段合计，其余引擎字段取最后一段。根路由及管理路由错误为 code、message，/v1 路由错误为 detail。原 GET 自动校验数值可能返回 422，本服务忽略未使用的 Qwen 参数，实际使用的数值无效通常返回 400。队列满返回 429，排队超时 504，运行中模型不强行中断。

## 桌宠接入和验收

见 [流式启动、分段限制、回退与复测](STREAMING.md)。保留以下旧版基线供对照。

## 历史非流式版本验收记录

2026-12-16，测试端口 9880。RTX 5080 Laptop，CUDA BF16 模型、CUDA Codec，服务预热完成后执行。

| 测试 | 实测 |
|---|---|
| 原 TTSRequestWorker 首个角色，默认流式探测后回退 | 返回完整 WAV 380204 字节，原生播放包布局 48000 Hz × 1 |
| 第二个角色，换用另一临时 MP3，speed_factor=1.1 | WAV 325272 字节，原生播放包布局 48000 Hz × 1 |
| 原 _run_qwen_http，使用 qwen3-tts-1.7b 别名 | 流式失败后取得 ID，下载成功，原生播放包布局 24000 Hz × 1 |
| tests/client.py 独立脚本 | 25 次 HTTP 调用通过。含 GET 中文路径、JSON、表单、动态切换及重置、五种音频格式、错误状态检查 |

桌宠可选测试使用系统中与原扩展匹配的 Python 3.14 只读导入原代码。整合包自身及独立 HTTP 回归脚本使用包内 Python。未实测带窗口的桌宠播放、真实设备出声、等待完整 120 秒客户端超时。未使用第三方角色素材。

队列单独执行 `build_venv\python.exe tests\test_queue.py` 验证。该脚本在临时回环端口以阻塞测试函数替代模型，将等待位设置为 1，超时设为 0.5 秒。实测第三个请求立即返回 429，第二个等待超时返回 504，放行后首个与后续请求均返回 200。此项只验证 HTTP 调度逻辑，不纳入推理计时。

补充验证：tests/preset.py 在服务目录中临时新增、修改、删除中文路径 FLAC 预设，验证了热刷新、同一种子缓存命中及替换文件后的失效。卸载路由返回 501 后，原桌宠仍可完成参考音频合成。
