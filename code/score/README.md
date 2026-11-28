# Score SDE experiments

Experiments for the blog post `score-sde`. CPU only. Convention (same as the DDPM / DDIM / flow-matching posts):
t=0 data, t=1 noise, x_t = alpha_t x0 + sigma_t eps; the network predicts eps and the score is -eps_hat / sigma_t.

```bash
cd code/score
python3 toy_exp.py       # 2-D Gaussian mixtures with closed-form scores (~9 min):
                         #   E1 Langevin vs annealed Langevin (exact score), E2 single-noise DSM error,
                         #   E3 VP/VE SDE: reverse SDE / PF-ODE Euler / Heun / PC vs NFE, learned vs exact score,
                         #   E4 exact log-likelihood through the PF-ODE
python3 toy_figs.py      # toy_langevin.png, toy_score_error.png, toy_samplers.png, toy_paths.png
python3 fmnist_sde.py    # FashionMNIST, no training: the flow-matching U-Net sampled with ODE vs SDE (eta family), ~20 min
```

`fmnist_sde.py` needs `/tmp/unet_cont.pt` (`code/dit/train_unet_cont.py`, which continues `code/flow/fmnist_fm.py`)
and `/tmp/fmnist_clf.pt` (`code/dit/classifier.py`). Checkpoints go to `/tmp`; figures and JSON go to `assets/score-sde/`.
The SVG figures on the page (`assets/score-sde/_fig_*.svg`, inlined into the page) were generated from exact 1-D
Gaussian-mixture computations.
