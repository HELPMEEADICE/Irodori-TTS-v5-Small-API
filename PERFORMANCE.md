# Windows 非流式推理优化

## 2026-12-17 · 60 秒长句的解码峰值

对照版本为 [b6b072f](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/b6b072f)。使用 RTX 5080 Laptop 16 GiB、40 步、BF16 主模型、FP32 GPU 解码和 48 kHz WAV。每轮独立启动服务，先合成一条 4.24 秒参考短句，再连续合成 10 条指定 60 秒的日语音频，轮换文本并使用种子 42–51。两轮交换新旧版顺序，耗时统计只计 60 秒请求。

旧版使用整卡。新版通过 `--simulate-8gb` 将 PyTorch 分配器实际限制在 6 GiB，模拟 8 GiB 的可用显存报告和 320 帧图缓存上限，给桌面和驱动留出 2 GiB 预算。这些限制只在测试进程内生效。**尚未在实体 8 GiB 卡上验证**。PyTorch 预留峰值包含活跃张量和空闲缓存，不包含驱动、桌面或其他程序的占用。

| 60 秒实测项目 | 旧版 | 分块版 |
|---|---:|---:|
| 解码器单测临时张量峰值 | 5280 MiB | 1065 MiB |
| 解码器单测中位耗时 | 419.39 ms | 418.97 ms |
| 服务推理已分配峰值 | 8030 MiB | 3815 MiB |
| 服务预留峰值，第一轮 / 第二轮 | 9260 / 9260 MiB | 5230 / 5210 MiB |
| 服务解码中位耗时 | 422.6 ms | 420.6 ms |
| 服务推理中位耗时 | 2.298 s | 2.208 s |
| HTTP 中位耗时 | 2.325 s | 2.226 s |

两轮限额测试均无 OOM 或分配重试，各轮第一条 60 秒请求完成后预留显存保持不变。20 对原始 FP32 波形和 WAV 的 SHA256 全部一致。显卡频率会波动，耗时差异不代表固定加速比。单测独立运行于整卡，使用 13 种长度逐样本比较，包括分块阈值两侧、末尾不整除和 1536 帧上限。1500 帧用 10 组随机输入交替顺序运行，计时跳过前两组。

### 连续变长与短句

- 默认整卡混跑 48 条 1.32–32 秒请求，预留峰值从 6856 降至 5222 MiB，已分配峰值从 5575 降至 4072 MiB。累计推理耗时为 40.97 秒，旧版两轮为 40.14 和 42.05 秒。原始波形、WAV、GPU 采样步数、图捕获和命中数逐条一致。
- 另测 1 条参考短句和 22 条 31–60 秒长句。默认整卡下，预留峰值从 9504 降至 5454 MiB，累计推理耗时旧版两轮为 32.47 和 33.00 秒，分块版为 30.64 秒。模拟 8 GiB 时，预留峰值 5426 MiB，累计 35.82 秒，无 OOM 或分配重试。小显存策略只缓存 320 帧以内的图，这组图命中从 8 次降到 0 次，捕获从 38 次增至 46 次。两种策略各 23 条的波形和 WAV 均与旧版一致。

### 工作方式与开销

- 仅对通过自检的单候选 CUDA FP32 融合解码器，在 385–1536 帧时分块执行最后两级上采样。前两级仍处理完整输入。每块两侧保留足够的卷积上下文，丢弃边缘后拼接有效样本，无交叉淡化。384 帧只限制解码池的预分配估算，不裁剪音频。
- 同一引擎串行复用采样步临时显存，包括小显存卡上不进入缓存的长句图。图状态和跨步输出独立保存。清空图缓存时一并释放临时池。
- 启动时用独立随机数生成器对 449 帧输入做一次 FP32 逐位自检。加载阶段已分配峰值从 2782 升至 4256 MiB，预热后两版均为已分配 2718、预留 3176 MiB。该检查只覆盖代表性输入，其他 GPU 和 cuDNN 组合可再运行下方单测。若布局不兼容或自检未通过，自动使用原整段解码，显存需求也会随之升高。
- 查看 `/healthz` 的 `info.tiled_decoder` 确认是否启用。设置 `model.tiled_decoder: false` 并重启可关闭分块。CPU 解码、关闭融合或关闭显存池复用时不启用分块。

### 复测长句

准备 `outputs/benchmark/声音 A.wav` 和本地模型。在实体 8 GiB 卡上可直接运行 `build_venv\python.exe -B -X utf8 tests\variable_http.py minute-local . --minute`，检查 `outputs/variable-minute-local.json` 中的峰值和耗时。可用以下 PowerShell 命令导出基线并复测。整段解码基线和解码器单测均需足够显存。

```powershell
New-Item -ItemType Directory -Force cache | Out-Null
git archive -o cache/baseb6.zip b6b072f api irodori_tts
Expand-Archive cache/baseb6.zip cache/baseb6
build_venv\python.exe -B -X utf8 tests\tiled_decoder.py
build_venv\python.exe -B -X utf8 tests\variable_http.py minute-base cache/baseb6 --minute
build_venv\python.exe -B -X utf8 tests\variable_http.py minute-tile . --minute --simulate-8gb --compare outputs/variable-minute-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py pools-long cache/baseb6 --over-30
build_venv\python.exe -B -X utf8 tests\variable_http.py tile-long . --over-30 --simulate-8gb --compare outputs/variable-pools-long.json
build_venv\python.exe -B -X utf8 tests\variable_http.py tile-long-normal . --over-30 --compare outputs/variable-pools-long.json
```

## 2026-12-17 · 混合长度连续推理的预留显存

在 RTX 5080 Laptop GPU（16 GiB）上与 [61c570f](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/61c570f) 对照。每次独立启动服务，保留 40 步采样、BF16 主模型、FP32 解码和 48 kHz WAV。混合测试每轮连续请求 48 次，时长 1.32–32 秒，按正序、倒序、再正序执行并轮换日语文本。第一轮先测旧版，第二轮先测新版。长句组先合成一条参考短句，再连续测试 31–60 秒音频。

| 实测项目 | 旧版 | 新版 |
|---|---:|---:|
| 两轮混合测试的最高预留显存 | 11102 MiB | 6856 MiB |
| 混合测试每次请求结束时的平均预留显存 | 9046 MiB | 6671 MiB |
| 混合测试的最高已分配显存 | 5576 MiB | 5575 MiB |
| 混合测试 96 条累计推理耗时 | 83.62 s | 82.19 s |
| 混合测试 HTTP 中位数 | 893.8 ms | 889.6 ms |
| 长句组最高预留显存 | 14174 MiB | 9504 MiB |
| 长句组最高已分配显存 | 8039 MiB | 8039 MiB |
| 长句组 23 条累计推理耗时 | 34.43 s | 32.47 s |

预留峰值使用 PyTorch 的 `max_memory_reserved()`，包含活跃张量和空闲缓存，不含其他进程和驱动占用。新版混合测试第 16、32、48 条完成时分别预留 6840、6852、6856 MiB。119 对原始 FP32 波形和 WAV 的 SHA256 全部一致，CUDA 图命中数、捕获数和 GPU 采样步数逐条一致。

累计推理耗时取响应头中的 `total_s`，从请求推理开始计至解码完成。混合测试第一轮为 41.66 → 40.14 秒，反向复测为 41.96 → 42.05 秒。GPU 频率有波动，整体未观察到持续减速。首次扩容需要分配显存，部分请求的解码用时会上升。例如长句组最后四条的解码合计为 1.61 → 1.86 秒，包含采样的推理合计为 8.77 → 8.58 秒。

### 实现与回退

- CUDA FP32 融合解码器使用独立显存池。单候选达到 96 帧后按需要扩容，预留约 12.5% 的帧数余量，按 16 帧对齐，最多按 1536 帧估算。按卷积工作区和激活大小准备两块可拆分显存。实际输入不补帧。池内显存不足时释放池并用原路径重试。
- 完整采样步的临时工作区在同一引擎内串行复用。状态和跨步输出单独保存。条件投影、位置和调制表使用独立池，旧图释放后才允许其他图使用该池。没有在每条请求后清空缓存。
- 需要 PyTorch 原生 CUDA 分配器。启动后可查看 `/healthz` 的 `info.decoder_pool` 和 `info.graph_pools`。将 `model.reuse_cuda_pools` 设置为 `false` 并重启可关闭两项优化。低显存模式的 CPU 解码不使用 CUDA 解码池。

### 复测

准备 `outputs/benchmark/声音 A.wav`，将旧提交的 `api` 和 `irodori_tts` 放入 `cache/base61c`。测试程序会启动独立的本地服务并在完成后关闭。

```bat
build_venv\python.exe -B -X utf8 tests\cuda_pools.py
build_venv\python.exe -B -X utf8 tests\long_graph_cache.py
build_venv\python.exe -B -X utf8 tests\variable_http.py mix-base cache/base61c --mixed
build_venv\python.exe -B -X utf8 tests\variable_http.py mix-pools . --mixed --compare outputs/variable-mix-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py mix-pools2 . --mixed --compare outputs/variable-mix-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py mix-base2 cache/base61c --mixed --compare outputs/variable-mix-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py base-long cache/base61c --over-30
build_venv\python.exe -B -X utf8 tests\variable_http.py pools-long . --over-30 --compare outputs/variable-base-long.json
```

## 2026-12-17 · 加载及推理显存

对照 [ec39b36](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/ec39b36)，在 RTX 5080 Laptop GPU（16 GiB）上分别启动新旧服务。使用默认 BF16 主模型、FP32 解码器、40 步采样和 48 kHz WAV。下表为 PyTorch 统计，单位为 MiB。

| 阶段 | 旧版 | 新版 | 减少 |
|---|---:|---:|---:|
| 权重加载阶段的已分配峰值 | 4689 | 2782 | 1907 |
| 预热结束时已分配 | 2778 | 2718 | 60 |
| 预热结束时预留 | 4896 | 3180 | 1716 |
| 31–40 秒组的最高已分配峰值 | 7044 | 6282 | 762 |
| 60 秒请求的已分配峰值 | 9154 | 8039 | 1115 |

加载时逐张量转换精度和设备，避免在显卡上同时放入完整的 FP32 主模型。CUDA 解码器仅加载原有单声道路径会用到的模块，省去约 56 MiB 权重。解码时按原顺序逐层执行，让上采样的输入在残差计算前释放。此改动依赖项目锁定的 DACVAE 结构，遇到不匹配的解码块会保留原结构。CPU 解码器不变。

预留显存包含可复用缓存，随请求顺序和回收时机变化。按每条请求结束时的统计，长句测试最大预留值从 14554 降至 14174 MiB，混合长度测试从 11934 升至 12852 MiB。为避免影响延迟，保留原有显存回收策略。

混合长度测试跑两轮，第二轮交换新旧服务的测试顺序。长句测试跑一轮。95 对请求的 WAV SHA256 全部一致，每对中新版的已分配显存峰值均更低。长句测试另比对了 23 对原始 FP32 波形的 SHA256，全部一致。95 条请求的累计引擎耗时（`total_s`）为 56.663 → 56.661 秒，累计 HTTP 耗时为 57.971 → 57.938 秒。整体速度持平，个别请求有波动。

| 分组 | 请求对数 | 旧版 HTTP 中位数 | 新版 HTTP 中位数 |
|---|---:|---:|---:|
| 混合测试中的短句 | 40 | 99.8 ms | 98.4 ms |
| 混合测试中的变长及自动时长 | 32 | 791.7 ms | 792.9 ms |
| 长句测试的首次参考短句 | 1 | 581.8 ms | 667.2 ms |
| 31–40 秒 | 18 | 1147.8 ms | 1144.1 ms |
| 42、48、55、60 秒 | 4 | 1830.0 ms | 1791.7 ms |

在 33、397、600、852 帧上分别测试 10 组随机输入，原始、融合、精简后融合三种解码路径的 FP32 波形均逐位一致。852 帧的解码临时显存峰值从 3600 降至 3001 MiB，融合解码耗时中位数从 269.0 变为 269.5 ms。

复测前准备好 `outputs/benchmark/声音 A.wav`，将旧版的 `api` 和 `irodori_tts` 目录放在 `cache/baseec39` 下。

```bat
build_venv\python.exe -B -X utf8 tests\move_module.py
build_venv\python.exe -B -X utf8 tests\decoder_compare.py
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-short-base cache/baseec39
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-short-new . --compare outputs/variable-mem-short-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-short-new2 . --compare outputs/variable-mem-short-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-short-base2 cache/baseec39 --compare outputs/variable-mem-short-base.json
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-base cache/baseec39 --over-30
build_venv\python.exe -B -X utf8 tests\variable_http.py mem-new . --over-30 --compare outputs/variable-mem-base.json
```

## 2026-12-17 · 30 秒以上长句

在 RTX 5080 Laptop GPU（16 GiB）上分别启动 [6e946b2](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/6e946b2) 和新版服务。保留 40 步采样、BF16 主模型、FP32 解码及 48 kHz WAV。先用同一参考音频合成一条短句，再交替变换日文文本和音频长度，最后连续生成 42、48、55、60 秒音频。计时不含启动及首次参考短句，包含每种新形状的校验和收取完整 WAV。

| 场景 | 旧版 RF | 新版 RF | 旧版 HTTP | 新版 HTTP |
|---|---:|---:|---:|---:|
| 31–40 秒，18 条均值 | 858.7 ms | 851.3 ms | 1153.9 ms | 1149.0 ms |
| 42 秒 | 1.133 s | 1.092 s | 1.500 s | 1.464 s |
| 48 秒 | 1.260 s | 1.327 s | 1.774 s | 1.750 s |
| 55 秒 | 20.238 s | 1.432 s | 23.918 s | 1.856 s |
| 60 秒 | 11.449 s | 1.632 s | 17.228 s | 2.109 s |

含首次短句的 23 对原始 FP32 波形及 WAV 的 SHA256 全部一致。31–40 秒组包括 6 条自动时长、8 条指定时长及 4 条固定 35 秒换种子请求。14 条 RF 采样更快，11 条 HTTP 更快。RF 中位数从 856.1 降至 847.1 ms，HTTP 中位数从 1165.9 降至 1153.1 ms。自动时长子组的 HTTP 平均耗时基本持平。测试期间显卡频率变化，未采用早期较慢的旧版预跑数据。

55 和 60 秒各测一次，旧版在连续变长时出现严重卡顿，PyTorch 预留显存最高达到 21154 MiB，新版最高为 14554 MiB。这两条的改善主要来自避免显存压力下的卡顿，不能外推到单独合成一条超长音频的场景。48 秒请求的 RF 耗时包含释放闲置显存的开销。

注意力的 Q、K、V、门控投影和 MLP 的两个输入投影分别使用批量矩阵乘法。原始线性层共用打包后的权重存储。此优化仅用于 CUDA 计算能力 12.0、PyTorch 2.10.0+cu128 的标准 Small BF16 采样图。每个新批量和帧数组合用第一层实际权重及随机输入对比两组投影的 BF16 位模式，校验失败时继续使用原始线性层。`model.long_projections: false` 可关闭，`/healthz` 中的 `info.long_projections` 表示此路径可用，不代表每种形状都通过了校验。

1280 维 AdaLN 归约和调制在同一 CUDA 内核中完成，沿用 `model.fused_adaln`。超过 1024 帧的单次采样图在构建前也检查可用显存，必要时释放 PyTorch 池中的闲置块。长图缓存上限不变。

复测前将旧版的 api 和 irodori_tts 放到 cache/base6e9，并准备 outputs/benchmark/声音 A.wav。旧版在连续超长音频测试中可能耗尽本机显存。

```bat
build_venv\python.exe -B -u -X utf8 tests\variable_http.py long-base cache/base6e9 --over-30
build_venv\python.exe -B -u -X utf8 tests\variable_http.py long-new . --over-30 --compare outputs/variable-long-base.json
```

## 2026-12-17 · 长句 RF 采样

在 RTX 5080 Laptop GPU 上用 [variable_http.py](tests/variable_http.py) 对比 [da182ac](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/da182ac) 与本次优化。保持 40 步、BF16 主模型、FP32 解码和 48 kHz WAV。每个服务单独启动并预热，计时含收取完整 WAV。使用 `--auto-long` 连测 24 条不同日文长句，实际音频 15.64–34.08 秒。第一轮先测旧版，第二轮先测新版，每轮都排除首次参考短句。

下表按生成音频时长分组，列出两轮平均耗时。每组 12 对请求。

| 音频时长 | 旧版 RF | 新版 RF | 旧版 HTTP | 新版 HTTP | HTTP 耗时降低 |
|---|---:|---:|---:|---:|---:|
| 15–20 秒 | 732.1 ms | 628.9 ms | 917.4 ms | 806.1 ms | 12.1% |
| 20–25 秒 | 957.2 ms | 910.2 ms | 1196.1 ms | 1147.6 ms | 4.1% |
| 25–30 秒 | 1041.5 ms | 999.1 ms | 1311.7 ms | 1268.1 ms | 3.3% |
| 30–35 秒 | 1264.7 ms | 1239.3 ms | 1562.8 ms | 1535.0 ms | 1.8% |
| 全部 | 998.9 ms | 944.4 ms | 1247.0 ms | 1189.2 ms | 4.6% |

48 对长句中，33 对 RF 采样更快，31 对 HTTP 更快。RF 中位数从 993.5 降至 976.7 ms，HTTP 中位数从 1240.4 变为 1243.7 ms。第一轮 HTTP 平均耗时降低 4.0%，第二轮降低 5.2%。分进程测试受显卡负载影响，单次请求可能变慢。含每轮首次参考短句共 50 对原始 FP32 波形和 WAV 的 SHA256 全部一致，另有 36 对混合请求的 WAV 逐字节一致。

注意力层一次拼接 K 和 V，保留 SDPA 的输入布局。64 和 128 维注意力头可在同一个 CUDA 内核中完成均方归约、归一化及旋转位置编码。1280 维 AdaLN 直接从 BF16 输入计算 FP32 归约，省去完整的 FP32 平方张量。启动时校验舍入结果，不匹配时回退。配置项 `model.fused_kv`、`model.fused_rotary`、`model.fused_adaln` 分别控制这些路径，`/healthz` 的 `info.fused_kv` 显示拼接内核是否启用。

在显存至少 15 GiB、驱动空闲至少 2 GiB 且 PyTorch 闲置至少 6 GiB 的设备上，如果已有更长的采样图，允许较短请求复用缓存显存，减少全局清理。长句测试中 PyTorch 预留显存最高值从 11878 增至 12870 MiB，已分配显存峰值均为 6419 MiB。

## 2026-12-17 · 长句 DACVAE 解码

在 RTX 5080 Laptop GPU 上用 [decoder_compare.py](tests/decoder_compare.py) 交替运行原版和融合版解码器。每个长度使用 10 对不同的随机输入，每对共用同一份潜变量，前两对仅预热。下表为 GPU 同步后的解码耗时中位数，40 对 FP32 输出逐位相同。

| 音频时长 | 原版 | 融合版 | 耗时降低 |
|---|---:|---:|---:|
| 1.32 秒 | 14.28 ms | 13.68 ms | 4.2% |
| 15.88 秒 | 126.29 ms | 114.72 ms | 9.2% |
| 24.00 秒 | 184.21 ms | 166.60 ms | 9.6% |
| 34.08 秒 | 298.16 ms | 274.57 ms | 7.9% |

另用下节的 `--auto-long` 脚本与 [5888cd4](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/5888cd4) 分进程对测。首次参考短句与 24 条自动时长长句的 FP32 波形和 WAV 均逐字节相同。24 条长句的解码均提速，中位数从 232.77 降至 214.49 ms，WAV 编码从 5.63 降至 2.26 ms。两轮 RF 采样中位数分别为 992 和 1028 ms，HTTP 总耗时中位数为 1276 和 1275 ms。显卡频率有波动，端到端耗时未见明显改善。

保留 FP32 卷积形状，把第一层偏置与 Snake 激活合并，第二层偏置与残差加法合并。Snake 最后的乘加按照预热后 TorchScript 的单次舍入执行。启动时逐层对照原版，自检失败自动回退。可用 `model.fused_decoder: false` 关闭，或在 `/healthz` 的 `info.fused_decoder` 查看启用状态。

Windows 上通过兼容性检查的 libsndfile 1.2.2 环境对原速、48 kHz、至少 65536 个采样的单声道 WAV 和 PCM 使用分块转换。用 [audio_pcm.py](tests/audio_pcm.py) 检查边界值、随机浮点位模式和跨块输出。

## 2026-12-17 · 长句自动时长预测与采样

在 RTX 5080 Laptop GPU 上分别启动 [1bd1007](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/1bd1007) 和新版 HTTP 服务。先用同一参考音频合成一条短句，再轮换 24 条不同的日文长句，每条 3–6 句，不指定秒数。实际音频 15.64–34.08 秒，均为 40 步、BF16 主模型、FP32 Codec 和 48 kHz WAV。含首次短句的 25 对原始 FP32 波形和 WAV 文件分别按 SHA256 对比，全部一致。

| 24 条长句的中位数 | 旧版 | 新版 | 耗时降低 |
|---|---:|---:|---:|
| HTTP 请求到收完 WAV | 905.9 ms | 875.2 ms | 3.4% |
| 时长预测（含条件编码） | 30.9 ms | 24.1 ms | 22.2% |
| RF 采样 | 659.8 ms | 637.8 ms | 3.3% |

这轮 24 条长句均未命中完整采样图，逐条 HTTP 耗时均下降。解码中位数从 196.8 ms 到 197.8 ms。不同进程的计时会受显卡频率和负载影响。

普通单条文本通过 CPU 上的 token 判断是否需要解析标记。带作用域或方括号标记的文本继续走完整时长预测流程。采样时提前提交已就绪的 CUDA 图，并融合门控残差和注意力门控。对 64 和 128 维注意力头，按原始 FP32 求和顺序计算均方值，启动自检不一致时回退。这些内核分别沿用 `fused_adaln`、`fused_swiglu` 和 `fused_rotary` 开关。

复测前将旧版的 api 和 irodori_tts 目录放入 cache/base1bd，准备 outputs/benchmark/声音 A.wav，然后依次执行

```bat
build_venv\python.exe -B -u -X utf8 tests\variable_http.py auto-old cache/base1bd --auto-long
build_venv\python.exe -B -u -X utf8 tests\variable_http.py auto-new . --auto-long --compare outputs/variable-auto-old.json
```

## 2026-12-17 · 复用文本、参考音频编码和采样位置

在 RTX 5080 Laptop GPU 上用 [speed_compare.py](tests/speed_compare.py) 交替调用 [393c58c](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/393c58c) 和新版引擎，34 对原始 FP32 波形的 SHA256 和采样率全部一致。下表为 40 步、BF16 主模型、FP32 Codec、48 kHz 的引擎耗时中位数，不含 HTTP 和 WAV 封装。另测了首次参考、切换音色和两种 23 步调度。

| 场景 | 对数 | 旧版 | 新版 | 耗时降低 |
|---|---:|---:|---:|---:|
| 无参考同一短句，换种子 | 10 | 122.8 ms | 112.5 ms | 8.4% |
| 同一文本和参考音频，4.24 秒，排除首次 | 10 | 228.6 ms | 190.1 ms | 16.9% |
| 同一参考音频，逐次加长文本，自动时长 | 6 | 453.7 ms | 431.2 ms | 5.0% |
| 同一参考音频，固定 16 秒 | 4 | 604.0 ms | 579.9 ms | 4.0% |

单条请求分别保留最近一次文本和参考声音的编码。文本按完整 token 序列匹配，声音按参考缓存中的张量对象匹配。关闭 `cache.enabled` 或将 `cache.max_entries` 设为 0 可禁用这两项复用。无前文时，时长预测和生成共享分词结果。CUDA 采样图对每个分支只计算一次位置、旋转因子和注意力掩码，命中图时按本次输入刷新。

[variable_http.py](tests/variable_http.py) 分进程对测的 36 对 WAV 也全部逐字节一致。连续变更文本并指定 15–32 秒时长的 12 条请求，中位耗时从 886 降至 851 ms。自动预测时长的 4 条长句从 923 变为 929 ms，未观察到提速。分进程测试受 GPU 状态影响较大，重复短句的收益以交替调用结果为参考。

## 2026-12-16 · Windows 非流式推理优化

本次只修改开发目录，原 dist 压缩包仍是旧版本。当前运行入口为 run-small.bat。配置、权重和推理口径保持标准 Small、主模型 BF16、Codec FP32、40 步、48 kHz WAV，单模型串行。

### 连续变长的长句和无参考短句

本轮在 RTX 5080 Laptop GPU 上按相同顺序运行两个单独的服务进程，保留默认 40 步、BF16 主模型、FP32 编解码器和 48 kHz WAV。比较[上一版](https://github.com/HELPMEEADICE/Irodori-TTS-v5-Small-API/commit/2c6d0d6d3e96917e5230c2125b4ca5206033fb0e)和本轮优化版，36 对 HTTP 请求的 WAV SHA256 全部相同，36 对的端到端耗时均降低。另有[标准回归](tools/benchmark.py)的 15 个 WAV 与历史基准逐字节一致。

| HTTP 场景 | 请求数 | 旧版中位数 | 新版中位数 | 耗时降低 |
|---|---:|---:|---:|---:|
| 每次切换文本及指定时长，15–32 秒 | 12 | 928 ms | 841 ms | 9.4% |
| 换文本并自动预测时长，15.88–33.60 秒 | 4 | 1006 ms | 947 ms | 5.9% |
| 无参考短句，换种子 | 14 | 198 ms | 117 ms | 40.8% |
| 完成长句后再测同一短句 | 6 | 172 ms | 126 ms | 26.5% |

计时包含请求和收取 WAV，不含进程启动。指定时长的 12 条都未命中完整采样步图，采样中位数 669 → 602 ms，解码 160 → 161 ms。换文本和长度时，输入条件形状相同的分支可以共享投影图，每次都刷新输入和 KV。形状不匹配时仍会构图。响应头 X-TTS-Stats 中 graph_prepare_ms 记录准备各阶段图的主机耗时，已计入采样，本组中位数约 35 ms。

此前短句回退仅测两次。扩大样本后发现旧版即使两张采样图都命中，仍会反复运行无输入的音色、风格、说话人及前文编码器。现在首次仍完整预热，之后单请求的空条件直接生成相同形状的全掩码占位张量。第一组短句时长预测中位数由 67.8 降至 15.2 ms，采样由 114.8 降至 88.1 ms，排队和线程调度中位数合计低于 0.1 ms。这说明了可消除的开销，无法据此确定历史上两次请求波动的唯一原因。

CUDA 路径保留原始 FP32 均方归约和 BF16 舍入。减少 RMSNorm 的中间张量读写，融合 AdaLN 的逐元素运算。SwiGLU 使用当前 PyTorch 对全部 65536 种 BF16 位模式算出的 SiLU 表，再乘另一分支。配置 model.fused_adaln、model.fused_swiglu 可分别关闭新内核，编译或启动校验失败时走 PyTorch。/healthz 的 info 显示实际启用情况。

测试期间 GPU 运行状态有变化，最早的旧版指定时长中位数为 1342 ms，复测为 928 ms。表中只用相邻的复测基线和最终轮，避免夸大收益。数据只代表本机和所测输入。复测时将提交 2c6d0d6 的 api 和 irodori_tts 目录放入 cache/varbase。先准备 outputs/benchmark/声音 A.wav，再依次执行以下测试。脚本会自动启停本地服务。

```bat
build_venv\python.exe -B -u -X utf8 tests\variable_http.py old-check cache/varbase
build_venv\python.exe -B -u -X utf8 tests\variable_http.py new-check . --compare outputs/variable-old-check.json
```

## 上一轮 · HTTP 首次参考延迟和长句

RTX 5080 Laptop GPU，保持 40 步、BF16 主模型、FP32 编解码器和 48 kHz。用本轮开始前的旧版服务和新版服务先后在空闲端口跑同一组 25 条 HTTP 请求，WAV SHA256 全部一致。两个模型同时驻留时，33 秒组曾挤满显存，已排除该轮数据。下表按单服务实测，含 HTTP 传输，排除启动和预热。不同轮次会受硬件负载影响。

| 场景 | 样本数 | 旧版 ms | 新版 ms | 耗时变化 |
|---|---:|---:|---:|---:|
| 首次使用声音 A | 1 | 1175 | 729 | −38.0% |
| 换成声音 B | 1 | 933 | 502 | −46.2% |
| 双参考 | 1 | 972 | 524 | −46.1% |
| 16 秒，首次 | 1 | 1088 | 1049 | −3.6% |
| 16 秒，换种子中位数 | 6 | 1154 | 1027 | −11.0% |
| 33.24 秒，首次 | 1 | 1953 | 1909 | −2.3% |
| 33.24 秒，换种子中位数 | 6 | 1960 | 1774 | −9.5% |
| 17 到 20 秒逐条换时长，中位数 | 4 | 1159 | 1163 | +0.3% |
| 无参考短句，中位数 | 2 | 298 | 329 | +10.3% |

短句仅两次，不能推断稳定变化。每次换长度仍须重新构图。另跑完整回归，前 12 条串行请求中位数 532 ms，长文 1.518 秒，15 个 WAV 全部与 outputs/benchmark 一致。峰值张量占用 6335 MiB。此前第一轮和第二轮同套串行中位数为 560、526 ms，均与历史 WAV 一致。

### 变慢的原因与处理

- 首次参考、切换和双参考的时长预测由 451、467、455 ms 降至 55、58、49 ms。独立测量 116、121、222 帧参考的说话人编码，同一线程首次约 413–431 ms，复用约 7–14 ms，换线程会重新付出该开销。关闭 cuDNN 改变了说话人状态。现在启动、预热和推理使用同一专用线程，单条 BF16 推理仅给参考和前文编码器的注意力 Q/K/V 补齐至 64 的倍数，屏蔽补齐位置并截回原长。仅处理不超过 256 个编码位置的输入。环境变量 `IRODORI_SDPA_BUCKETS=0` 可关闭这项优化。
- 新版 25 条串行请求的排队、等待工作线程、音频编码中位数分别为 0.016、0.098、3.29 ms。响应头 X-TTS-Stats 中 `queue_s` 表示等待串行锁，`worker_wait_s` 表示取得锁至线程开始执行，`worker_s` 包括推理和音频编码。并发用户仍需排队。上轮长句的一次 3.499 秒主要耗费在采样和解码，当时没有同步记录显卡状态，无法把该次波动归因于某个硬件因素。
- 旧版 320 帧以上每次都要捕获两张图。现在显存总量至少 12 GiB、缓存容量至少 2 时，321–1024 帧的完整步图可共用现有 LRU，最多保留两张长句图，每张 KV 上限 128 MiB。冷构图要求驱动空闲至少 4 GiB，若不足且 PyTorch 有足够的闲置预留内存，先尝试释放再复查。命中时无需清缓存。16 秒和 33.24 秒组均在首次后连续命中 6 次，采样中位数分别从 981、1662 ms 降至 855、1469 ms。解码基本持平。
- 在 CUDA BF16 图模式使用可选的 RMSNorm 后处理与旋转位置编码融合内核，保留原始归约和中间 BF16 舍入。缺少编译依赖或启动校验失败时回退 PyTorch。可在 `config.yaml` 设置 `model.fused_rotary: false`，重启后检查 /healthz 的 info.fused_rotary。另试过融合 DACVAE Snake 激活，实际波形不一致，已撤回。

### 复测本轮

仓库不包含本机 outputs 和 cache 目录。先运行 benchmark.bat 生成参考音频，两个版本使用相同的参考文件。单独启动旧版服务（提交 d7dbdb9），用新版 tests/http_compare.py 加参数 `--output outputs/long-old.json` 生成基线。停止旧版并启动新版服务后，执行以下对照命令。最后三个独立测试可在关闭服务后运行。

```bat
build_venv\python.exe -B -X utf8 tests\http_compare.py --output outputs/recheck-long.json --compare outputs/long-old.json
build_venv\python.exe -B -X utf8 tests\graph_refresh.py
build_venv\python.exe -B -X utf8 tests\step_options.py
build_venv\python.exe -B -X utf8 tests\test_queue.py
build_venv\python.exe -B -X utf8 tests\long_graph_cache.py
build_venv\python.exe -B -X utf8 tests\cuda_attention.py
```

## 前一轮 · 复用时间条件和参考条件投影图

本机 RTX 5080 Laptop GPU，默认 40 步。新旧引擎在同一进程中同时驻留，逐对交换执行顺序，计时覆盖 Engine.synthesize 到返回 CPU 波形，不含模型加载和 HTTP。34 对原始波形 SHA256 与采样率全部一致。[原始记录](outputs/speed-ab.json)

| 场景 | 对数 | 上一版中位数 | 本版中位数 | 耗时降低 |
|---|---:|---:|---:|---:|
| 预热后短句，换种子 | 10 | 394 ms | 300 ms | 23.9% |
| 4.24 秒参考克隆，换种子，排除首次 | 10 | 517 ms | 436 ms | 15.6% |
| 同一参考，改变文本和自动时长 | 6 | 1199 ms | 819 ms | 31.8% |
| 指定 16 秒 | 4 | 1576 ms | 1453 ms | 7.8% |

另有首次克隆、切换参考、23 步 sway 与 linear 各一对。首次克隆在本次运行中为 1344 → 567 ms，单次结果受执行顺序和首次加载影响。16 秒组仅两对更快，测量后段有其他进程启动，长句收益尚不稳定。两份引擎共用 GPU，不能用这份记录估计单服务显存。

完整采样步图在开启跨请求缓存、32–64 步时按实际时间序列和引导分支数复用 AdaLN 投影。保留原矩阵乘的批量大小，图淘汰后不再持有无用户的表。其他步数仍在图内计算时间条件。短音频的条件 KV 投影单独捕获，每次刷新输入并重放。CUDA 库在运行时首次构图前预热，捕获失败时保留原有回退路径。另合并采样前的设备同步，共享旋转位置因子和对齐掩码，在加载时折叠固定编解码器的权重归一化，并批量检测尾部静音。接近静音阈值的输入可能受浮点归约顺序影响。

单独启动本版 HTTP 服务，[完整基准](outputs/speed-http/results.json) 的前 12 条串行请求中位数为 871 ms，15 个 WAV 均与 outputs/benchmark 逐字节一致。预热后张量占用 2780 MiB，整轮峰值 6351 MiB。相同形状切换参考和恢复、8 组采样参数对照均通过。[另外 19 条请求](outputs/speed-perf.json) 与[上轮记录](outputs/gpu-perf.json) 的 WAV 哈希全部一致。换种子中位数为 452 ms，换文本为 423 ms。HTTP 记录来自不同轮次，整套串行请求比上轮第二次测得的 687 ms 慢，不能据此推断所有场景都提速。

复测需要两个源码目录、足够同时容纳两个引擎的显存，以及已有的合成参考。开发机的旧版 api 和 irodori_tts 已备份在 cache/speedbase。用以下命令覆盖本轮对照记录。

```bat
build_venv\python.exe -B -X utf8 tests\speed_compare.py cache\speedbase
```

## 上一轮 · 将完整 Euler 步放到 GPU

开启 `model.gpu_steps` 后，GPU 负责每一步的时间索引、噪声状态、速度预测、CFG 合并和 Euler 更新。CPU 在开始前分配条件分支、提交图重放命令，每步仍有一次启动调用，但不再在步间读取张量或逐项提交运算。等待采样及解码结束时用阻塞 CUDA 事件释放 CPU。文本处理、首次构图、参考文件读取、音频封装和 HTTP 仍需要 CPU。

在同一进程交替测试新旧模式，固定 4.24 秒参考克隆，每对使用相同种子，逐对换种子。排除首对建图后每种模式取 9 次中位数。下表为引擎计时，不含 HTTP。

| 指标 | 原速度网络图 | 完整采样步图和阻塞等待 |
|---|---:|---:|
| 推理线程实际消耗的 CPU 时间 | 531.25 ms | 93.75 ms |
| 缓存命中后 40 步循环的主机提交时间 | 6.487 ms | 0.224 ms |
| 合成总耗时 | 531.44 ms | 527.42 ms |

线程 CPU 时间用 time.thread_time 测量，含驱动忙等，受 Windows 时钟粒度限制，不是全机 CPU 百分比。两种方式 10 对原始波形的 SHA256 全部相同。[对照数据](outputs/gpu-ab.json) 和 [仅改变图、未改等待方式的中间实验](outputs/gpu-no-wait.json) 表明，减少线程占用主要得益于阻塞等待。提交用时不包括图准备、执行或同步，仅在热缓存条件下作比较。新图在首次遇到某个形状时需先初始化 CUDA 库并捕获图。

服务启动预热后，[第一轮](outputs/gpu/results.json) 前 12 条串行请求的中位数为 1.269 秒，[复测](outputs/gpu-warm/results.json) 为 0.687 秒。两轮各 15 个 WAV 均与上一版逐字节相同。额外 [19 次请求](outputs/gpu-perf.json) 与上一版哈希均一致，10 条换种子中位数 0.531 秒，8 条换文本中位数 0.546 秒。未发现稳定的端到端加速。原 HTTP 对照表保留在下方供比较。

运行 `build_venv\python.exe -B -X utf8 tests\gpu_steps.py` 可在服务关闭时单独复测，需要已有 outputs/benchmark 的合成声音 A。运行中的默认端口服务可用 tests/step_options.py 校验不同步数、引导强度及时间表。响应头 X-TTS-Stats 的 gpu_steps 表示放入完整采样步图的步数，dispatch_ms 为循环提交耗时。仅适用于单候选 CUDA BF16 独立引导，需开启原有 CUDA 图与上下文缓存，步数至少 12，动态 speaker_kv_scale、时间分数重缩放和回调等特殊路径沿用原实现。设置 model.gpu_steps 为 false 并重启可恢复上一版调度。

## 为什么同样的短句会从 1.2 秒变为 2.5 秒

首轮短句 API 1.253 秒，RF 采样约 1.07 秒。之前的异地复测对应为 2.501 秒、2.336 秒。两轮差额集中在采样。历史日志未记录逐线程核心编号，无法断定历史上每一次变慢时的 CPU 调度。此次在同一服务环境、同一推理进程用相同种子和同一参考音频复现了两个速度区间。固定测试进程的可用核心，完成后恢复亲和性。此项为引擎直接调用，不含 HTTP。每组 6 次，表内均为中位数。

| i9-14900HX 逻辑处理器 | 合成秒 | 采样秒 | GPU 利用率 | 显存时钟 MHz | GPU 功耗 W | GPU 温度 ℃ |
|---|---:|---:|---:|---:|---:|---:|
| 性能核 0–15 | 1.099 | 0.978 | 59% | 14001 | 43.82 | 52.56 |
| 能效核 16–31 | 2.480 | 2.277 | 22% | 9001 | 32.48 | 53.69 |

两组均禁用 CUDA Graphs，浮点波形的 SHA256 前 16 位一致。性能核能更快提交大量细小 CUDA 运算，能效核下 GPU 利用率明显更低。未发现 GPU 热降频证据。未改变全机电源策略、GPU 频率或驱动。看 [引擎日志](logs/probe.log) 中的 trial2、trial3 和 [性能核遥测](logs/trial2-gpu.csv)、[能效核遥测](logs/trial3-gpu.csv)。无绑核的 original 组同一次进程中也出现了从约 2.48 秒变到 1.17 秒的现象。

## 修改和回退

- `model.performance_cores` 默认 true。Windows 混合架构机器按系统 CPU Set 的 EfficiencyClass 选择高性能核心，限定 CUDA 合成线程，在 finally 恢复原亲和性。普通 CPU、多处理器组、无法识别拓扑或无法设置时沿用系统调度。未硬编码本机的 CPU 编号。
- `model.cuda_graphs` 默认 true。在 CUDA BF16、独立 CFG、开启上下文缓存且步数至少 12 时复用速度网络的计算图。交替引导、动态 speaker_kv_scale 及其他不符合条件的请求走常规计算。捕获失败时退回常规路径。时间步、初始噪声、条件输入每次更新，未缓存最终音频。没有减少采样步数、改变权重、切换量化或替换注意力内核。
- `model.graph_cache_entries` 默认 4，上限 8。仅保留不超过 320 帧且每个分支 KV 不超过 48 MiB 的图，其余仅在单次合成内复用。0 仅关闭跨请求保留。模型运行时每个请求串行使用图。命中时刷新条件、掩码、位置和 KV。独立测试中保持输入形状不变并换参考音频，得到不同结果，切回后恢复原始 WAV。详见 [测试日志](logs/refresh.log)。
- 各层共享位置旋转因子和掩码。普通生成复用时长预测时已经编码的文本、声音和风格条件；有前文的续写仍分别编码。避免每步将 CUDA 时间标量读回 CPU。
- 对性能敏感的程序可以查看响应头 X-TTS-Stats 中的 performance_cores、graph_hits、graph_captures 和 cache_hit。后者仅表示参考音频缓存。需要对照时可关闭前两个配置开关再重启，其余等价计算复用仍保留。

## 完整 HTTP 对照

[旧记录](outputs/benchmark/results.json) 为上次无压缩任务的复测，[本次结果](outputs/fast/results.json) 来自端口 19883 的真实服务。不同轮次会受到机器负载影响。12 条串行请求中位耗时 2.556 → 0.735 秒，减少 71.2%。最后三条为并发请求，统计含排队。15 个 WAV 逐文件 SHA256 与原输出一致。首次使用新参考、新长度或新形状会产生额外开销。

| 用例 | 音频秒 | 原 API 秒 | 当前 API 秒 | 当前实时倍数 | 图命中 | 新捕获 |
|---|---:|---:|---:|---:|---:|---:|
| short | 1.32 | 2.501 | 0.419 | 3.15 | 2 | 0 |
| 声音 A | 4.64 | 2.526 | 0.755 | 6.15 | 0 | 3 |
| 声音 B | 4.84 | 2.542 | 0.711 | 6.81 | 0 | 3 |
| clone | 4.24 | 2.577 | 1.683 | 2.52 | 0 | 2 |
| repeat | 4.24 | 2.483 | 0.556 | 7.63 | 2 | 0 |
| switch | 3.92 | 2.612 | 1.207 | 3.25 | 0 | 2 |
| back | 4.24 | 2.490 | 0.570 | 7.43 | 2 | 0 |
| multi | 5.12 | 2.577 | 1.192 | 4.29 | 0 | 2 |
| emotion | 2.88 | 2.532 | 0.716 | 4.02 | 0 | 3 |
| continuation | 5.16 | 2.570 | 0.829 | 6.22 | 0 | 2 |
| control | 4.00 | 3.172 | 0.608 | 6.58 | 0 | 2 |
| long | 33.24 | 5.045 | 2.121 | 15.67 | 0 | 2 |
| parallel0 | 4.24 | 3.334 | 0.633 | 6.69 | 0 | 2 |
| parallel1 | 4.24 | 6.646 | 1.182 | 3.59 | 2 | 0 |
| parallel2 | 4.24 | 10.008 | 1.714 | 2.47 | 2 | 0 |

本轮模型加载 12.91 秒，预热 2.12 秒，均不含程序导入。预热后张量显存 3115 MiB，长文峰值 6666 MiB，PyTorch 最大预留 10496 MiB。原始相应数值为 3103、6623、9862 MiB。预留内存含可复用缓存，不等于正在使用的张量。

另测 10 条同文本同参考但不同种子、指定 4.24 秒的请求，中位数 0.537 秒。8 条不同日语台词复用同一参考、自动时长，全部重新捕获图，中位数 0.526 秒。三版优化间这 19 项输出哈希逐项相同。见 [额外测试](outputs/performance.json)。不能将热缓存耗时当作首次克隆耗时。

## 复测

在项目目录启动服务后，以下命令默认连接 9880。测试使用已有 outputs/benchmark 中的合成参考。若这些文件不存在，先执行 benchmark.bat。保留原始记录时请给基准程序另指定输出目录。

```bat
benchmark.bat --output outputs/recheck
build_venv\python.exe -B -X utf8 tests\performance.py --out outputs/recheck-perf.json
build_venv\python.exe -B -X utf8 tests\graph_refresh.py
build_venv\python.exe -B -X utf8 tests\client.py
```

tests/client.py 会重置动态参考。回归验证限本机与所测输入，未验证其他型号显卡或跨驱动的逐字节一致性。

[流式首包、末包、播放队列和并发结果](STREAMING.md)
