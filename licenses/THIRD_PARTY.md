# 第三方许可和分发边界

本目录记录本机便携副本的组成及核查依据。两种压缩包均含原生 DLL。即使删掉模型，仍需审查运行环境的再分发条款。当前未公开上传，未完成面向第三方的二进制分发授权核准。请将压缩包用于本机部署和备份。对外提供给他人前，包括私下转发，请先完成以下核查。

- [Python 包清单](PYTHON_PACKAGES.md) 列出嵌入式环境中扫描到的发行包、版本、许可声明及文件。保留 build_venv/LICENSE.txt 和各包 dist-info、授权文件、NOTICE、作者及免责声明。清单中的 dacvae.txt 为 Apache 2.0 通用全文，同种许可复用该文本。
- [原生库记录](NATIVE_LIBS.txt) 包含实际加载的 avcodec DLL 返回的版本、编译配置和许可信息，以及主要音频和 CUDA 目录的 DLL 文件名。包的 Python 层元数据未必覆盖其中所有原生组件。
- MIT、BSD、ISC 类组件需按原文保留版权、条件及免责声明，涉及禁止背书的条款也应遵守。Apache 2.0 组件需保留适用的 NOTICE、许可和归属声明，修改文件应标明变更。certifi、tqdm 涉及 MPL 2.0，应按适用条款向接收方提供受覆盖文件源码及获取说明。保留 Python 本体 PSF 及随附许可。嵌入包中的 Microsoft 运行库另按相应微软许可核查。

## 模型与语音

[Irodori 源码](Irodori-MIT.txt)、[主模型](Irodori-TTS-v5-Small.md)及 [Codec 权重](Semantic-DACVAE-Japanese-32dim.md) 声明 MIT。保留这些材料和授权声明，核对模型卡的附加使用要求。未经明确同意不得克隆或冒充他人，不得用合成语音误导或传播虚假信息。纯文字生成的声音可能与真人偶然相似。授权应涵盖实际使用和传播范围。模型清单记录主权重及同仓库的 Tokenizer，文本编码器随权重加载。底层 [ModernBERT 日语模型](ModernBERT-ja.md) 在权重元数据指定的 77675fc96a7e445e982e2ba90246b816efc74ec6 版本声明 [MIT](ModernBERT-MIT.txt)。DACVAE 实现的 [Apache 2.0 许可](dacvae.txt) 与 Codec 权重分别适用。

## PyTorch 与 NVIDIA

torch 和 torchaudio 2.10.0+cu128 的 BSD 条款与 PyTorch 内嵌第三方组件条款应同时保留，详见清单中的 LICENSE 和 NOTICE。torch/lib 包含 CUDA 12.8 运行库、cuDNN 9.10.2.21 和其他 NVIDIA DLL。请按 [CUDA 12.8 EULA 及附件 A](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) 与 [cuDNN 9.10.2 EULA 和补充条款](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/eula.html) 分别核对每个文件。仅在授权范围内随具备实质功能的应用分发，确保接收方条款、组件访问和用途符合 NVIDIA 要求。尤其要核实 cupti、nvperf_host、NVRTC 等工具或相关组件，未列为可分发的开发工具不得直接打包给他人。当前未确认所有 DLL、开发文件与头文件均符合这些条件。

## 音频编解码

PyAV 19.1.0 为 BSD-3-Clause。实际 libavcodec 63.24.100 自报 LGPL 3 或更高版本，构建参数含共享库、version3、libx264 和 libx265，目录中也有 x264 和 x265 DLL。这些外部编码器的许可及与 FFmpeg 的组合条款必须另行核实，不能仅依据 DLL 返回值认定整体可按 LGPL 分发。参考 [FFmpeg 官方说明](https://ffmpeg.org/legal.html)。即便应用只处理音频，随包提供的视频库仍需审查。建议公开发行时使用经过授权核查的构建，保留对应构建配置、源码、补丁和各组件声明，同时核查适用的编解码专利要求。

SoundFile 的 libsndfile 带有 _soundfile_data/COPYING，soxr 带有 LGPL 2.1 及相关声明。分发时按适用版本附带许可和版权声明，允许用户替换相应共享库并进行许可规定的调试，提供符合条款的对应源码获取方式。已附 [LGPL 2.1](LGPL-2.1.txt)、[LGPL 3](LGPL-3.0.txt)、[GPL 3](GPL-3.0.txt) 和 [MPL 2.0](MPL-2.0.txt) 全文。当前未随包提供这些二进制的完整对应源码，也未作源码供应承诺。公开分发前应落实相应义务，并核对 NumPy、SciPy、llvmlite 等包内第三方数值库和运行库声明。

