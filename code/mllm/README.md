# mllm/: a mini LLaVA

Code for the post [多模态 LLM：LLaVA](https://chaowang15.github.io/deep-learning/llava/). Pure PyTorch, CPU. Reuses `code/vitclip/clip.py` (CLIP) and `code/llm/llama.py` (Llama).

| File | What it does |
|---|---|
| `shapes.py` | synthetic "shapes world": 32x32 images with 1-3 colored shapes, captions, six question types, word vocabulary, chat format and answer-only loss labels |
| `model.py` | tiny CLIP / Llama configs, LLaVA patch features (penultimate layer, no [CLS]), projectors (linear, MLP, mean-pool to 1 token, 4-query resampler), the `MLLM` wrapper and greedy answering |
| `exp.py` | `clip` (stage 0a, ~3 min), `llm` (stage 0b, text-only, ~5 min), `runs [names]` (stage 1 + stage 2 for each configuration, ~2.5 min each) |
| `figs.py` | figures in `assets/llava/` |

```bash
python3 exp.py clip && python3 exp.py llm && python3 exp.py runs && python3 figs.py
```
Checkpoints go to `/tmp/mllm/`; results to `assets/llava/*.json`.
