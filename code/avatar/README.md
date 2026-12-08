# Avatar: video diffusion and real-time avatars

Code for the “视频与数字人” category. Every script runs on CPU in seconds to tens of seconds (PyTorch / NumPy / Matplotlib, no extra packages) and writes its figures into `assets/<post>/`.

| File | Post | What it does |
|---|---|---|
| `video_basics.py` | [视频生成基础](https://chaowang15.github.io/deep-learning/video-diffusion-basics/) | optical-flow and attention-cost hand checks, zero-initialized `TemporalAttention`, identity-initialized `Conv2Plus1D`, I3D inflation; flicker toy: independent vs screen-space vs flow-aligned correlated noise under flow-warped error |
| `video_backbone.py` | [视频基础模型底座](https://chaowang15.github.io/deep-learning/video-dit-vae/) | causal 3D conv with a streaming cache, `1+4k` causal VAE, 3D patchify, `RoPE3D`, `VideoDiTBlock`, `MiniVideoDiT` with a Flow Matching loss |
| `fast_video_exp.py` | [实时视频扩散的关键技术](https://chaowang15.github.io/deep-learning/fast-video-diffusion/) | exposure bias and rolling KV cache, CFG distillation, DMD, 4-bit quantization toys |
| `face_models.py` | [数字人基础](https://chaowang15.github.io/deep-learning/talking-head-basics/) | 2D Umeyama similarity alignment (SVD vs complex closed form), a synthetic toy 3DMM with PCA, closed-form MAP / ridge landmark fitting (lambda sweep, alternating pose/shape), jaw rotation vs blendshape chord |
| `streaming_kv_sim.py` | [开源实时数字人架构深挖](https://chaowang15.github.io/deep-learning/realtime-avatar-open-arch/) | RoPE position remapping for the sink frame; clean vs noisy KV cache (History Corrupt) |
| `mini_streaming_avatar.py` | [从零实现流式音频驱动数字人](https://chaowang15.github.io/deep-learning/streaming-avatar-from-scratch/) | `RollingKVCache`, `RollingRoPE3D`, block-causal attention, temporally local audio cross-attention, 2–4 step streaming generation, a Self-Forcing + DMD training step |
| `distill_dmd_toy.py` | [视频少步蒸馏实战](https://chaowang15.github.io/deep-learning/video-distillation-from-scratch/) | 2D toy: 20-step teacher → 2-step students (MSE regression vs DMD) → 4-bit PTQ vs QAT |
| `audio_basics_figs.py` | [音频驱动与口型同步](https://chaowang15.github.io/deep-learning/audio-driven-lipsync/) | synthetic speech-like signal, NumPy STFT and log-mel, checked against `torch.stft` |
| `audio_alignment_sim.py` | [音频驱动与口型同步](https://chaowang15.github.io/deep-learning/audio-driven-lipsync/) | 16 kHz → 50 Hz → 25 fps → latent-frame index check; look-ahead vs latency under co-articulation |
| `personal_style_sim.py` | [特定说话人实时数字人定制](https://chaowang15.github.io/deep-learning/personal-avatar-finetuning/) | LoRA rank vs full fine-tuning on a synthetic speaker's habits: fit vs generalization |
| `pipeline_preprocess_sim.py` | [特定说话人 2D 视频数字人定制管线](https://chaowang15.github.io/deep-learning/avatar-data-and-finetune-pipeline/) | preprocessing tools (crop smoothing, VAD, `1+4k` slicer, held-out split, sync filter) and a layer-wise LoRA injector |
| `gesture_multimodal_sim.py` | [从头像到半身与手部动作](https://chaowang15.github.io/deep-learning/upper-body-hand-avatar/) | one audio → many gestures: regression averages modes, a generative model keeps them; hand detail under an 8× VAE |
| `pipeline_latency_sim.py` | [端到端实时交互数字人工程](https://chaowang15.github.io/deep-learning/realtime-avatar-system/) | discrete-event simulation of the streaming pipeline: first-frame latency, stalls, barge-in |

```bash
python code/avatar/video_backbone.py
python code/avatar/mini_streaming_avatar.py
python code/avatar/audio_basics_figs.py
# ... the others are run the same way from the repo root
```
