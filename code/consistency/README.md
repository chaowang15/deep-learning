# Consistency model experiments

Experiments for the blog post `consistency-models`. CPU only. Path x_t = (1 - t) x0 + t eps (t=0 data, t=1 noise),
consistency model f_theta(x, t) = x - t F_theta(x, t), teacher ODE dx/dt = v_phi(x, t) from the flow-matching post.

```bash
cd code/consistency
python3 toy_cm.py        # 2-D 8 Gaussians (~6 min): CD with N = 4/20/80, CT (N curriculum 10->80, mu = 0.95; mu = 0; fixed N),
                         # vs teacher Euler and 2-Rectified Flow. Needs /tmp/flow_toy.pt (code/flow/toy_exp.py)
python3 toy_figs.py      # toy_grid.png
python3 cd_fmnist.py 1500 20 1 cd   # FashionMNIST consistency distillation, ~16 min alone. Needs /tmp/unet_cont.pt
python3 eval_fmnist.py   # teacher Euler 1/2/4/8/50 vs consistency model 1/2/4 steps; fmnist_samples.png (TAG=cd by default)
```

`cd_fmnist.py` args: steps, N (number of intervals), W (teacher CFG scale; 1 = none, >1 = LCM-style guided teacher), tag.
Scoring uses `/tmp/fmnist_clf.pt` (`code/dit/classifier.py`). Checkpoints go to `/tmp`; figures and JSON to
`assets/consistency-models/`. `_fig_cf.svg` (inlined in the page) comes from exact PF-ODE trajectories of a 1-D mixture.
