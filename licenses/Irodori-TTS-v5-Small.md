---
license: mit
language:
- ja
pipeline_tag: text-to-speech
tags:
- speech
- voice
- tts
- arxiv:2612.20156
base_model:
- Aratako/Irodori-TTS-v4.1-Small
---

# Irodori-TTS-v5-Small

[![arXiv](https://img.shields.io/badge/arXiv-2612.20156-b31b1b.svg)](https://arxiv.org/abs/2612.20156) [![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/Aratako/Irodori-TTS) [![Demo Space](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/Aratako/Irodori-TTS-v5-Small-Demo)

**Irodori-TTS-v5-Small** is a Japanese Text-to-Speech model based on a Rectified Flow Diffusion Transformer (RF-DiT) architecture. One model takes **Text (with tags) + Reference Speech + Voice Caption + Style Caption + Preceding Audio**, enabling zero-shot voice cloning, text-based voice design, style control, and continuation of an existing recording.

Delivery is controlled at three ranges: a **Voice caption** or **reference audio** chooses the speaker, a **Style caption** describes how the whole utterance is delivered, and **tags** written inside the text control delivery and non-verbal sounds locally, at the place where they are written.

v5 is the largest update to Irodori-TTS so far: the architecture, the training data, and the control interface have all been reworked, and tag-based control, separate Voice and Style captions, continuation, and 60-second generation are new in this version.

## 🌟 Key Features

  * **Voice Design:** Describe the speaker in a free-form Voice caption, in Japanese or English, and generate a voice without any reference audio.
  * **Voice Cloning:** Condition generation on one or more reference clips, with up to 120 seconds of combined reference audio.
  * **Style Captions:** Describe the emotion, pace, and manner of the whole utterance in words. A Style caption works with a designed voice and with a cloned voice.
  * **Tag-based Control:** Write free-form tags such as `[soft breathy giggle]` or `[calm, matter-of-fact]`, and scoped tags such as `<whisper>...</whisper>`, directly in the text. The strength of the tags has its own guidance scale.
  * **Continuation:** Give an existing recording and its transcript, and generate the speech that follows it in the same voice and recording conditions.
  * **Up to 60 Seconds per Generation:** A single generation covers up to 60 seconds of audio; longer texts can be generated piece by piece with continuation.
  * **Flow Matching TTS:** Rectified Flow Diffusion Transformer over continuous DACVAE latents for high-quality Japanese speech synthesis.
  * **Integrated Watermarking:** Integrates [SilentCipher](https://github.com/sony/silentcipher) to apply robust, invisible audio watermarks directly to generated outputs, promoting responsible AI usage.

## ✨ What's New in v5

This version introduces the following changes over Irodori-TTS-v4.1-Small:

  * **Updated Architecture:** Captions now have their own encoder backbone, the Voice caption and the Style caption are separate conditions, a new encoder reads the preceding audio of a continuation, and the Duration Predictor is aware of tags. See Architecture below.
  * **More and Higher-quality Training Data:** The model was trained on a larger and cleaner Japanese speech dataset.
  * **Up to 60 Seconds:** The maximum length of a single generation is extended to 60 seconds.
  * **Fine-grained Tag Control:** Emoji-based control is replaced by tags in the same format as [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3): free-form `[...]` tags for delivery and non-verbal sounds, and scoped `<tag>...</tag>` tags for exact spans. How strongly tags act can be adjusted with a dedicated CFG scale.
  * **Separate Voice and Style Control:** The single caption of v4 is split into a Voice caption (who speaks) and a Style caption (how it is spoken), each with its own guidance scale.
  * **Continuation:** The model can continue a given audio clip.

> **Note for v4 users:** Emojis are no longer control tokens; use tags instead. A request takes its voice from one source, so reference audio and a Voice caption cannot be given together. To change the delivery of a cloned voice, combine reference audio with a Style caption and tags.

---

## 🏗️ Architecture

![Architecture of Irodori-TTS v5](https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/architecture.svg)

The model (approximately 1.19B parameters) consists of the following components:

1.  **Text Encoder:** A fine-tuned Japanese ModernBERT backbone followed by a learned projector. Scoped tags are control tokens appended to its vocabulary.
2.  **Caption Encoder:** A second fine-tuned ModernBERT backbone with its own weights. The Voice caption and the Style caption are encoded separately and have separate projectors, so each can be dropped or guided on its own.
3.  **Speaker Reference Encoder:** Encodes patched reference audio latents for speaker identity conditioning, supporting up to 120 seconds of combined reference audio.
4.  **Prefix Encoder:** Encodes the latents of the preceding audio for continuation, on the same time axis as the generated audio.
5.  **Diffusion Transformer:** Joint-attention DiT blocks that attend to the target frames and to all five conditions, with Low-Rank AdaLN, half-RoPE, and SwiGLU MLPs.
6.  **Duration Predictor:** Predicts the output length as a sum of per-token durations from the encoded text and the speaker, Voice, and Style conditions. A free-form tag counts as one event, and a scoped tag changes the rate of the text it encloses.

Audio is represented as continuous latent sequences via the [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) codec (32-dim, 25 frames per second), enabling high-quality 48kHz waveform reconstruction.

A detailed description is available in [docs/architecture.md](https://github.com/Aratako/Irodori-TTS/blob/main/docs/architecture.md).

---

## 🎧 Audio Samples

### 1. Voice Design (Text + Voice Caption + Style Caption)
Generate a voice from a description, without any reference audio. Captions can be written in Japanese or English.

| Text (Input) | Voice Caption | Style Caption | Generated Audio |
| :--- | :--- | :--- | :--- |
| 本日はお越しいただき、誠にありがとうございます。どうぞごゆっくりお過ごしください。 | 温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。 | 落ち着いた丁寧な話し方。一定のペースで、明瞭に語る。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/design_1.wav"></audio> |
| 本日はお越しいただき、誠にありがとうございます。どうぞごゆっくりお過ごしください。 | A young woman with a bright, clear, slightly high-pitched voice. | Cheerful and energetic, speaking briskly with crisp articulation. | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/design_2.wav"></audio> |
| 本日はお越しいただき、誠にありがとうございます。どうぞごゆっくりお過ごしください。 | 温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。 | 明るく元気な話し方。テンポはやや速めで、はきはきと発音する。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/design_3.wav"></audio> |

### 2. Tags (Text with Tags)
Control delivery and non-verbal sounds at the place where a tag is written. Free-form tags `[...]` are short English descriptions; scoped tags enclose the exact words they apply to.

| Text (with Tags) | Generated Audio |
| :--- | :--- |
| 手続きは以上です。何かあれば、いつでも聞いてくださいね。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/tag_1_plain.wav"></audio> |
| [calm, matter-of-fact]手続きは以上です。[pause][gentle, reassuring]何かあれば、いつでも聞いてくださいね。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/tag_1_tagged.wav"></audio> |
| [hesitant, shy]あの……[soft inhale]これ、受け取ってもらえますか。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/tag_2.wav"></audio> |
| [soft breathy giggle]もう、そんなこと言って。&lt;whisper&gt;ここだけの話だよ。&lt;/whisper&gt; | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/tag_3.wav"></audio> |
| [stern, commanding]いいか、&lt;emphasis&gt;必ず時間通りに&lt;/emphasis&gt;来い。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/tag_4.wav"></audio> |

### 3. Voice Cloning (Text + Ref Speech)
Clone a voice from reference audio.

| Text (Input) | Ref Audio | Generated Audio |
| :--- | :--- | :--- |
| おはようございます。今日も一日、よろしくお願いします。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_ref1.wav"></audio> | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_1.wav"></audio> |
| おはようございます。今日も一日、よろしくお願いします。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_ref2.wav"></audio> | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_2.wav"></audio> |

### 4. Long-form Generation and Continuation
Generate up to 60 seconds in one pass, or continue an existing clip.

| Text (Input) | Preceding Audio | Generated Audio |
| :--- | :--- | :--- |
| [calm, measured narration]その町には、夜になると灯りのともる小さな古本屋があった。店主の老人は、客が来ても顔を上げず、いつも同じ椅子で本を読んでいる。[pause]ある雨の晩、ひとりの少年が店の戸を開けた。[hesitant, shy]あの……[soft inhalation]探している本があるんです。[calm narration]老人はゆっくりと眼鏡を外し、初めて客の顔を見た。[warm, reassuring]&lt;slow&gt;どんな本かな。&lt;/slow&gt;題名がわからなくても構わないよ。[calm narration]少年は濡れた鞄から、一枚の古い写真を取り出した。そこに写っていたのは、&lt;emphasis&gt;この店の前に立つ&lt;/emphasis&gt;若い頃の老人と、見知らぬ女性だった。[long pause][calm, reflective narration]&lt;soft&gt;老人は何も言わず、ただ長いあいだ、その写真を見つめていた。&lt;/soft&gt; | — | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/long_1.wav"></audio> |
| [amused]机の引き出しを開けたら、小学生のときの日記が出てきたんです。[soft breathy chuckle]&lt;emphasis&gt;全然&lt;/emphasis&gt;読めない字で。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/continuation_prefix.wav"></audio><br>[relaxed, conversational]この前、久しぶりに実家に帰ったんですよ。[audible inhalation]そしたら、部屋が昔のまま残っていて。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/continuation_1.wav"></audio> |

### 5. Combined Control (Text with Tags + Ref Speech + Style Caption)
Combine the controls: a cloned voice, a Style caption for the overall mood, and tags for what changes within the utterance.

| Text (with Tags) | Ref Audio | Style Caption | Generated Audio |
| :--- | :--- | :--- | :--- |
| [cheerful, animated]おはようございます！今日も一日、よろしくお願いします。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_ref1.wav"></audio> | 明るく元気な話し方。テンポはやや速めで、はきはきと発音する。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/combined_1.wav"></audio> |
| &lt;whisper&gt;[low, tense]……静かに。[pause]誰か来るわ……&lt;/whisper&gt; | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/clone_ref1.wav"></audio> | 緊張感のある抑えた話し方。声をひそめて、ゆっくりと話す。 | <audio controls src="https://huggingface.co/Aratako/Irodori-TTS-v5-Small/resolve/main/samples/combined_2.wav"></audio> |

---

## 🚀 Usage

For inference code, installation instructions, and training scripts, please refer to the GitHub repository:

👉 **[GitHub: Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)**

  * **[Inference and control guide](https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md)** — how to write tags and captions, how to choose reference audio, and how to adjust the guidance scale of each input.
  * **[Frequent tags](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tags.csv)** — free-form tags that are frequent in the training data, with a frequency tier. The Gradio web UI of the repository suggests them while you type.
  * **[Tag examples](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md)** — about 100 ready-to-copy texts with tags, grouped by use (narration, conversation, emotions, non-verbal sounds, scoped tags, close-mic and whispered speech, long texts, and a section of adult examples).
  * **[Parameter reference](https://github.com/Aratako/Irodori-TTS/blob/main/docs/parameters.md)** — every inference option and its default.

Related checkpoints:

  * **[Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)** — a MeanFlow-distilled model that generates in a few steps without classifier-free guidance. It does not support voice design.
  * **[Aratako/Irodori-TTS-v5-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized)** — torchao quantized variants for lower-memory inference.

### Tags

Writing no tags at all tends to give a flat reading, because most of the training data is tagged. Even one delivery tag at the beginning of the text, such as `[calm, measured narration]`, makes a difference. Free-form tags are not limited to a fixed list, but descriptions that are frequent in the training data work more reliably than rare ones.

### Long-reference Voice Cloning

For long-reference voice cloning, using multiple shorter clips from the same speaker is recommended. The model was trained by randomly concatenating multiple short utterances from each speaker, and the reference-length benchmark below follows the same construction. Inference also accepts a single uninterrupted long recording, but the benefit of that input format has not been evaluated and may differ from the reported results.

## 📊 Benchmarks

The five-seed evaluations use the consecutive base sampling seeds 0 through 4. Values are the mean and population standard deviation across these five seeds.

The Joyo Kanji Yomi Benchmark, JSUT, and JVS datasets were not included in the training data.

### Japanese Reading

Japanese reading was evaluated with no reference audio, captions, or tags, FP32 inference, 40 RF steps, and text CFG 3.0.

#### Joyo Kanji Yomi Benchmark: Parakeet Edition

This evaluation uses [Joyo Kanji Yomi Benchmark: Parakeet Edition](https://github.com/Parakeet-Inc/Joyo-Kanji-Yomi-Benchmark-Parakeet-Edition), covering 13,536 sentences and 4,512 kanji-reading pairs. These values should not be directly compared with the original-edition Joyo results in the v4-Small and v4.1-Small model cards.

| Model | Reading accuracy ↑ | Target Kana-CER ↓ | Sentence Kana-CER ↓ | Text CER ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Irodori-TTS-v4.1-Small | 93.42 ± 0.04% | 6.88 ± 0.08% | 1.25 ± 0.01% | 4.68 ± 0.06% |
| Irodori-TTS-v4-Large | 92.80 ± 0.08% | 7.96 ± 0.36% | 1.51 ± 0.06% | 4.87 ± 0.08% |
| **Irodori-TTS-v5-Small** | **95.09 ± 0.09%** | **4.49 ± 0.08%** | **0.75 ± 0.01%** | **3.96 ± 0.01%** |

#### JSUT BASIC5000

| Model | Sentence Kana-CER ↓ | Standard CER ↓ |
| :--- | ---: | ---: |
| Irodori-TTS-v4.1-Small | 3.43 ± 0.01% | 7.22 ± 0.12% |
| Irodori-TTS-v4-Large | 3.67 ± 0.03% | 7.30 ± 0.01% |
| **Irodori-TTS-v5-Small** | **3.18 ± 0.02%** | **6.82 ± 0.04%** |

v5-Small has lower reading error rates than both v4 models on every metric of both benchmarks.

### Voice Cloning and Reference Length

Voice cloning was evaluated on JVS using all 100 speakers, five target texts, and five synthesis seeds. Independently encoded reference utterances from each speaker were concatenated into nested one-clip, approximately 30-second, approximately 60-second, and 120-second conditions. Similarity was measured against a fixed centroid of ten held-out natural utterances per speaker, so longer conditioning references did not change the scoring target. Generation used FP32 inference, 40 RF steps, text CFG 3.0, and speaker CFG 5.0, with no captions or tags.

| Model / Reference | JVS CAM++ cosine ↑ | JVS CAM++ top-1 ↑ | JVS ERes2Net cosine ↑ | JVS ERes2Net top-1 ↑ |
| :--- | ---: | ---: | ---: | ---: |
| v4-Small, one clip | 0.6610 ± 0.0013 | 84.60 ± 0.55% | 0.6551 ± 0.0013 | 79.52 ± 0.99% |
| v4-Large, one clip | 0.6711 ± 0.0019 | 87.00 ± 0.59% | 0.6676 ± 0.0013 | 79.80 ± 0.61% |
| **v5-Small, one clip** | **0.6942 ± 0.0011** | **93.96 ± 0.93%** | **0.6861 ± 0.0012** | **90.60 ± 0.36%** |
| v4-Small, ~30 seconds | 0.7521 ± 0.0008 | 98.56 ± 0.20% | 0.7416 ± 0.0004 | 97.44 ± 0.15% |
| v4-Large, ~30 seconds | 0.7593 ± 0.0011 | 99.48 ± 0.27% | 0.7474 ± 0.0014 | 97.92 ± 0.27% |
| **v5-Small, ~30 seconds** | **0.7709 ± 0.0008** | **99.60 ± 0.13%** | **0.7603 ± 0.0006** | **98.48 ± 0.41%** |
| v4-Small, ~60 seconds | 0.7646 ± 0.0003 | 99.56 ± 0.23% | 0.7523 ± 0.0002 | 98.32 ± 0.52% |
| v4-Large, ~60 seconds | 0.7700 ± 0.0011 | 99.60 ± 0.18% | 0.7566 ± 0.0008 | 98.32 ± 0.32% |
| **v5-Small, ~60 seconds** | **0.7793 ± 0.0007** | **99.84 ± 0.23%** | **0.7678 ± 0.0009** | **99.16 ± 0.34%** |
| v4-Small, 120 seconds | 0.7753 ± 0.0009 | 99.76 ± 0.23% | 0.7626 ± 0.0008 | 98.84 ± 0.41% |
| v4-Large, 120 seconds | 0.7788 ± 0.0005 | 99.64 ± 0.15% | 0.7640 ± 0.0010 | 98.76 ± 0.15% |
| **v5-Small, 120 seconds** | **0.7869 ± 0.0006** | **99.92 ± 0.10%** | **0.7741 ± 0.0006** | **99.56 ± 0.23%** |

v5-Small achieves the highest mean speaker similarity and top-1 accuracy at all four reference lengths with both speaker encoders. The largest gain is with a single short clip, where CAM++ top-1 accuracy rises from 84.60% (v4-Small) to 93.96%. Longer references still help: most of the gain from extending the reference is already present at approximately 30 seconds.

Whisper CER on the generated clips, used as a content-accuracy guardrail, stayed between 2.73% and 2.92% for v5-Small across the four reference lengths.

The v4-Small values are taken from the [v4-Small model card](https://huggingface.co/Aratako/Irodori-TTS-v4-Small). See [VOICE_CLONING_BENCHMARK.md](https://huggingface.co/Aratako/Irodori-TTS-v4-Small/blob/main/VOICE_CLONING_BENCHMARK.md) for the dataset, reference construction, evaluation protocol, and limitations.

## 📊 Training Data & Annotation

The model was trained on a larger and higher-quality Japanese speech dataset than v4. Each clip is annotated with tags in its transcript and with several Voice captions and Style captions, written in Japanese and in English and in a range of styles (full sentences, keyword lists, instructions). Tags describe delivery and non-verbal sounds in short English phrases.

The tags and initial captions were generated and labeled using a fine-tuned model based on [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), newly built for this version. Subsequently, the captions were rephrased and refined using [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).

## ⚠️ Limitations

  - **Primarily Japanese:** The model is intended for Japanese text. A small amount of English speech was included in the training data, so English text can be given, but its quality has not been evaluated and is expected to be lower than for Japanese. Captions can be Japanese or English, and free-form tags are written in English.
  - **Voice Cloning:** Speaker similarity is substantially lower with a single short reference clip than with longer references; approximately 30 seconds or more of reasonably clean reference speech is recommended. Long references were trained and evaluated as several short utterances of one speaker concatenated together; the effect of a single uninterrupted long recording has not been evaluated. The reference also carries its manner of speaking and recording conditions into the result.
  - **Conditioning Conflicts:** Contradictory instructions between reference audio, captions, and tags may result in unstable audio quality, unnatural artifacts, or one condition overriding the other.
  - **Tag Control:** The effect of a tag varies with context and is not always consistent, and tags that are rare in the training data are less reliable. Text without any tags tends to be read flatly.
  - **Kanji Reading:** Reading accuracy has improved over v4, but uncommon names, specialized terminology, and context-dependent readings may still be pronounced incorrectly.
  - **Evaluation Scope:** Voice design, style captions, tag control, and continuation were not evaluated with automatic benchmarks. No large-scale human MOS, naturalness, prompt-adherence, or speaker-similarity evaluation was conducted. Automatic benchmark scores do not fully represent human perception.

## 📜 License & Ethical Restrictions

### License

This model is released under **[MIT](https://choosealicense.com/licenses/mit/)**.

### Ethical Restrictions

In addition to the license terms, the following ethical restrictions apply:

1.  **No Impersonation:** Do not use this model to clone or impersonate the voice of any individual (e.g., voice actors, celebrities, public figures) without their explicit consent.
2.  **No Misinformation:** Do not use this model to generate deepfakes or synthetic speech intended to mislead others or spread misinformation.
3.  **Voice Generation Disclaimer:** When generating speech purely from text or captions without using reference audio, it is possible that the generated voice may coincidentally resemble that of a real person. This is strictly a probabilistic artifact within the latent space. The model was not trained with the intent of reproducing specific individuals.
4.  **Liability Disclaimer:** The developers assume no liability for any misuse of this model. Users are solely responsible for ensuring their use of the generated content complies with applicable laws and regulations in their jurisdiction.

## 🙏 Acknowledgments

This project builds upon the following works:

  - [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — Architecture and training design reference
  - [DACVAE](https://github.com/facebookresearch/dacvae) — Audio VAE
  - [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m) — Pretrained Japanese text and caption encoder
  - [SilentCipher](https://github.com/sony/silentcipher) — Audio watermarking integration

We would also like to extend our special thanks to [gabrielclark3330](https://huggingface.co/gabrielclark3330) and [kikouousya](https://huggingface.co/kikouousya) for supporting this project.

## 🖊️ Citation

If you use Irodori-TTS in your research or project, please cite it as follows:

```bibtex
@misc{irodorittsv5,
  title         = {{Irodori-TTS} v5 Technical Report},
  author        = {Chihiro Arata},
  year          = {2026},
  eprint        = {2612.20156},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.20156}
}
```
