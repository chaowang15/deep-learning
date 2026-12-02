---
date: 2026-11-28 15:38:00 -0800
tags: [Diffusion, Consistency Models, Distillation, Sampling]
keywords: >-
  consistency models, consistency function, self-consistency, consistency distillation, consistency training, iCT, pseudo-Huber, EMA target, multistep consistency sampling, latent consistency model, LCM, LCM-LoRA, CFG distillation, skipping step, sCM, progressive distillation, Reflow, DMD, few-step generation, PyTorch.
summary: >-
  Consistency models compress diffusion sampling into one or two steps. Every point on a probability flow ODE trajectory leads to the same endpoint, so the model learns the map from any point straight to that endpoint. Covers consistency distillation, teacher-free consistency training, EMA targets, iCT, LCM, LCM-LoRA and sCM, with 2-D and FashionMNIST experiments.
layout: note
lang: en
title: "Consistency models: from the probability flow ODE to one- and two-step generation"
description: "Consistency models from scratch: the consistency function, consistency distillation and consistency training, improved training techniques, latent consistency models (LCM, LCM-LoRA), continuous-time consistency models, with PyTorch experiments distilling a flow matching teacher into a one-step generator."
---

<style>
.ddpm-fig{margin:1.2em 0}
.ddpm-fig svg{width:100%;height:auto;display:block;max-width:760px;margin:0 auto}
.ddpm-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:13px;fill:#202124}
.ddpm-fig svg .sm{font-size:11.5px;fill:#667085}
.ddpm-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
</style>

# Consistency models: from the probability flow ODE to one- and two-step generation

[The score SDE post](/deep-learning/en/score-sde/) showed that the deterministic samplers of diffusion models and flow matching (see [the flow matching post, Section 4](/deep-learning/en/flow-matching/#4-flow-matching)) both solve the same **probability flow ODE**: start from noise $$x_1$$ and integrate the velocity field to $$t = 0$$ to get data $$x_0$$. The solution of an ODE is unique, so there is a well-defined map "noise → data". The catch is that this map can only be computed by integrating step by step, which usually takes 20–50 network calls.

**Consistency models** [[1]](#ref-1) learn this map directly. More precisely, they learn the function $$f(x_t, t)$$ that "jumps from **any point** $$(x_t, t)$$ on an ODE trajectory to the endpoint $$x_0$$ of that trajectory". Once trained, a single network call $$f(x_1, 1)$$ generates a sample from noise. For better quality, you can add noise again and jump again, trading two or three steps for quality.

Training does not require first generating many "noise–data" pairs. It only uses one plain property: **points on the same trajectory must jump to the same endpoint**. This is called self-consistency, and it gives the model its name.

## References

This post mainly follows the original consistency models paper [[1]](#ref-1), its improved version [[2]](#ref-2), and LCM [[3]](#ref-3), which applies the idea to Stable Diffusion. Specific sources are cited in the text as [n].

- <a id="ref-1"></a>**[1] Main paper**: Yang Song, Prafulla Dhariwal, Mark Chen, Ilya Sutskever. *Consistency Models*. ICML 2023. [arXiv:2303.01469](https://arxiv.org/abs/2303.01469)
- <a id="ref-2"></a>**[2] Making teacher-free training work (iCT)**: Yang Song, Prafulla Dhariwal. *Improved Techniques for Training Consistency Models*. ICLR 2024. [arXiv:2310.14189](https://arxiv.org/abs/2310.14189)
- <a id="ref-3"></a>**[3] Applied to Stable Diffusion (LCM)**: Simian Luo, Yiqin Tan, Longbo Huang, Jian Li, Hang Zhao. *Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference*. 2023. [arXiv:2310.04378](https://arxiv.org/abs/2310.04378)
- <a id="ref-4"></a>**[4] A plug-and-play acceleration module (LCM-LoRA)**: Simian Luo, Yiqin Tan, Suraj Patil, Daniel Gu, Patrick von Platen, Apolinário Passos, Longbo Huang, Jian Li, Hang Zhao. *LCM-LoRA: A Universal Stable-Diffusion Acceleration Module*. 2023. [arXiv:2311.05556](https://arxiv.org/abs/2311.05556)
- <a id="ref-5"></a>**[5] The continuous-time version (sCM)**: Cheng Lu, Yang Song. *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models*. ICLR 2025. [arXiv:2410.11081](https://arxiv.org/abs/2410.11081)
- <a id="ref-6"></a>**[6] An earlier distillation method (progressive distillation)**: Tim Salimans, Jonathan Ho. *Progressive Distillation for Fast Sampling of Diffusion Models*. ICLR 2022. [arXiv:2202.00512](https://arxiv.org/abs/2202.00512)

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| 1 | Background | Why few-step generation; the consistency function | Points on one trajectory share the same endpoint |
| 2 | Notation | Straight-line path; $$f_\theta(x, t) = x - t\,F_\theta(x, t)$$ |
| 3 | Consistency models | A parameterization that guarantees the boundary condition; one- and multi-step sampling |
| 4 | Consistency distillation (CD) | The teacher takes one small step; the student gives the same endpoint at the two neighboring points |
| 5 | Consistency training (CT) | No teacher: use the conditional path instead; improvements in iCT |
| 6 | LCM and LCM-LoRA | Latent space, distilling CFG at the same time, skipping steps |
| 7 | Further developments | Continuous-time sCM, trajectory models, MeanFlow |
| 8 | Implementation | Loss, target network, sampling |
| 9 | Experiments | 2-D; distilling from flow matching on FashionMNIST |
| 10–12 | Summary, self-check, key takeaways | |

### Prerequisites

- **The probability flow ODE**: the deterministic samplers of diffusion models and flow matching both solve it, and "the same starting point always ends at the same endpoint". See [the score SDE post, Section 6](/deep-learning/en/score-sde/#6-the-probability-flow-ode).
- **Straight-line paths and velocity fields** $$x_t = (1-t)x_0 + t\epsilon$$ and $$dx/dt = v(x_t, t)$$, and how Reflow straightens trajectories to enable one-step generation: see [the flow matching post, Section 4](/deep-learning/en/flow-matching/#4-flow-matching) and [Section 5](/deep-learning/en/flow-matching/#5-rectified-flow-straight-paths-and-reflow). The experiments here use the network trained in the flow matching post as the teacher.
- **DDIM**: deterministic ODE sampling cuts the number of steps from thousands to a few dozen. See [the DDIM post](/deep-learning/en/ddim/).
- **CFG** (see [the DDPM post, Section 10.2](/deep-learning/en/ddpm-from-scratch/#102-classifier-free-guidance-cfg)): $$\hat v_u + w(\hat v_c - \hat v_u)$$, see [the flow matching post, Section 7.3](/deep-learning/en/flow-matching/#73-sampling-euler-heun-and-cfg). It makes every step cost two network calls.
- **Another family of distillation methods, DMD** (distribution matching distillation): see [the real-time video diffusion post](/deep-learning/en/fast-video-diffusion/#4-dmd-distribution-matching-distillation).

## 1. Background

### 1.1 Why few-step generation

The sampling cost of a diffusion model = number of steps × network calls per step × compute per call. Take Stable Diffusion 1.5 (see [the overall flow in the Stable Diffusion post](/deep-learning/en/stable-diffusion/)): 50 DDIM steps with CFG means 100 U-Net calls (see [the neural network basics post, Section 12.2](/deep-learning/en/nn-basics/#122-u-net)). Video models and real-time avatars have even tighter latency budgets and can afford only a few calls per frame. There are roughly four routes to fewer steps:

| Route | Approach | Typical steps | Cost |
|---|---|---|---|
| Better ODE solvers | DPM-Solver and higher-order multistep methods; the network is unchanged | 10–20 | Hard to go lower; the error grows sharply |
| Progressive distillation [[6]](#ref-6) | The student imitates two teacher steps in one, and this is repeated to halve the steps | 4–8 | Many rounds of training |
| Straightening the trajectories | Reflow: retrain on pairs generated by the model itself ([the flow matching post, Section 5.3](/deep-learning/en/flow-matching/#53-reflow-retraining-with-the-models-own-pairing)) | 1–4 | Needs a large set of generated pairs first |
| **Consistency models** | Directly learn the map "any point → trajectory endpoint" | 1–4 | One-step quality is below the multistep teacher |
| Distribution matching / adversarial | DMD, ADD (SDXL-Turbo): only require the student's output distribution to match the data, with no pointwise correspondence | 1–4 | More complex training; needs extra networks |

The first three routes all try to "solve the same ODE faster", and so do consistency models: they still learn the endpoint map of the teacher's ODE, just without integrating step by step. The last route gives up pointwise correspondence and matches only distributions, so the student can even beat the teacher (see [the DMD section of the real-time video diffusion post](/deep-learning/en/fast-video-diffusion/#4-dmd-distribution-matching-distillation)).

### 1.2 The consistency function

Draw all trajectories of the probability flow ODE (figure below). Each trajectory starts from some noise at $$t = 1$$ and ends at some data point at $$t = 0$$. Define the **consistency function**

$$
f(x_t, t) = \text{the position at } t = 0 \text{ of the trajectory through the point } (x_t, t)
$$

It has two properties:

1. **Boundary condition**: $$f(x_0, 0) = x_0$$. We are already at the endpoint, so there is nowhere to go.
2. **Self-consistency**: for any two points $$(x_t, t)$$ and $$(x_{t'}, t')$$ on the same trajectory, $$f(x_t, t) = f(x_{t'}, t')$$.

<figure class="ddpm-fig">
<svg viewBox="0 0 760 345" role="img" aria-label="Probability flow ODE trajectories and the consistency function">
  <defs><marker id="cfa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e0662b"/></marker></defs>
  <polyline points="109.4,280.0 109.3,278.0 109.1,276.0 108.9,273.9 108.6,271.9 108.3,269.9 107.9,267.9 107.5,265.9 107.0,263.9 106.4,261.8 105.8,259.8 105.1,257.8 104.3,255.8 103.4,253.8 102.5,251.8 101.6,249.7 100.5,247.7 99.5,245.7 98.4,243.7 97.3,241.7 96.2,239.7 95.1,237.6 94.1,235.6 93.2,233.6 92.3,231.6 91.5,229.6 90.9,227.6 90.4,225.5 90.0,223.5 89.8,221.5 89.8,219.5 89.9,217.5 90.2,215.5 90.6,213.4 91.2,211.4 91.9,209.4 92.7,207.4 93.6,205.4 94.6,203.4 95.7,201.3 96.7,199.3 97.8,197.3 98.9,195.3 100.0,193.3 101.1,191.3 102.1,189.2 103.0,187.2 103.9,185.2 104.7,183.2 105.4,181.2 106.1,179.2 106.7,177.1 107.2,175.1 107.6,173.1 108.0,171.1 108.2,169.1 108.4,167.1 108.6,165.0 108.6,163.0 108.6,161.0 108.5,159.0 108.2,157.0 107.9,155.0 107.4,152.9 106.7,150.9 105.9,148.9 104.9,146.9 103.7,144.9 102.3,142.9 100.7,140.8 98.8,138.8 96.7,136.8 94.4,134.8 91.8,132.8 89.1,130.8 86.3,128.7 83.4,126.7 80.4,124.7 77.5,122.7 74.8,120.7 72.3,118.7 70.0,116.6 68.1,114.6 66.6,112.6 65.5,110.6 65.0,108.6 65.0,106.6 65.5,104.5 66.5,102.5 68.0,100.5 69.9,98.5 72.1,96.5 74.6,94.5 77.4,92.4 80.2,90.4 83.2,88.4 86.1,86.4 88.9,84.4 91.7,82.4 94.2,80.3 96.6,78.3 98.7,76.3 100.6,74.3 102.3,72.3 103.7,70.3 105.0,68.2 106.0,66.2 106.9,64.2 107.6,62.2 108.1,60.2 108.6,58.2 108.9,56.1 109.2,54.1 109.4,52.1 109.6,50.1 109.7,48.1 109.8,46.1 109.9,44.0 109.9,42.0 109.9,40.0" fill="none" stroke="#d0d5dd" stroke-width="1.5"/><polyline points="639.7,280.0 639.8,278.0 639.8,276.0 639.9,273.9 640.0,271.9 640.1,269.9 640.2,267.9 640.3,265.9 640.4,263.9 640.6,261.8 640.8,259.8 641.0,257.8 641.2,255.8 641.4,253.8 641.7,251.8 642.0,249.7 642.4,247.7 642.8,245.7 643.2,243.7 643.6,241.7 644.2,239.7 644.7,237.6 645.3,235.6 646.0,233.6 646.7,231.6 647.5,229.6 648.3,227.6 649.2,225.5 650.2,223.5 651.2,221.5 652.2,219.5 653.3,217.5 654.5,215.5 655.7,213.4 657.0,211.4 658.3,209.4 659.7,207.4 661.1,205.4 662.5,203.4 663.9,201.3 665.4,199.3 666.9,197.3 668.3,195.3 669.8,193.3 671.2,191.3 672.7,189.2 674.0,187.2 675.4,185.2 676.6,183.2 677.8,181.2 679.0,179.2 680.0,177.1 681.0,175.1 681.8,173.1 682.6,171.1 683.2,169.1 683.7,167.1 684.1,165.0 684.3,163.0 684.5,161.0 684.5,159.0 684.3,157.0 684.1,155.0 683.7,152.9 683.2,150.9 682.6,148.9 681.8,146.9 681.0,144.9 680.0,142.9 679.0,140.8 677.8,138.8 676.6,136.8 675.4,134.8 674.0,132.8 672.7,130.8 671.3,128.7 669.8,126.7 668.4,124.7 666.9,122.7 665.4,120.7 664.0,118.7 662.5,116.6 661.1,114.6 659.7,112.6 658.3,110.6 657.0,108.6 655.7,106.6 654.5,104.5 653.4,102.5 652.2,100.5 651.2,98.5 650.2,96.5 649.2,94.5 648.3,92.4 647.5,90.4 646.7,88.4 646.0,86.4 645.3,84.4 644.7,82.4 644.2,80.3 643.7,78.3 643.2,76.3 642.8,74.3 642.4,72.3 642.0,70.3 641.7,68.2 641.4,66.2 641.2,64.2 641.0,62.2 640.8,60.2 640.6,58.2 640.4,56.1 640.3,54.1 640.2,52.1 640.1,50.1 640.0,48.1 639.9,46.1 639.8,44.0 639.8,42.0 639.7,40.0" fill="none" stroke="#d0d5dd" stroke-width="1.5"/>
  <polyline points="639.5,242.5 634.2,241.6 628.9,240.6 623.6,239.7 618.3,238.8 613.0,238.0 607.7,237.2 602.4,236.3 597.1,235.6 591.8,234.8 586.5,234.1 581.2,233.4 575.9,232.7 570.6,232.1 565.3,231.5 560.0,230.9 554.8,230.3 549.5,229.8 544.2,229.3 538.9,228.9 533.6,228.5 528.3,228.1 523.0,227.8 517.7,227.5 512.4,227.2 507.1,227.0 501.8,226.8 496.5,226.6 491.2,226.5 485.9,226.4 480.6,226.3 475.3,226.2 470.0,226.2 464.7,226.2 459.5,226.2 454.2,226.2 448.9,226.3 443.6,226.3 438.3,226.4 433.0,226.5 427.7,226.6 422.4,226.7 417.1,226.9 411.8,227.0 406.5,227.2 401.2,227.4 395.9,227.5 390.6,227.7 385.3,228.0 380.0,228.2 374.7,228.4 369.4,228.7 364.1,228.9 358.9,229.2 353.6,229.5 348.3,229.8 343.0,230.1 337.7,230.4 332.4,230.7 327.1,231.1 321.8,231.4 316.5,231.8 311.2,232.2 305.9,232.6 300.6,233.1 295.3,233.5 290.0,234.0 284.7,234.5 279.4,235.0 274.1,235.5 268.8,236.0 263.5,236.5 258.3,237.1 253.0,237.7 247.7,238.3 242.4,238.9 237.1,239.5 231.8,240.2 226.5,240.9 221.2,241.5 215.9,242.2 210.6,243.0 205.3,243.7 200.0,244.4 194.7,245.2 189.4,246.0 184.1,246.8 178.8,247.6 173.5,248.4 168.2,249.3 162.9,250.2 157.7,251.0 152.4,251.9 147.1,252.8 141.8,253.7 136.5,254.7 131.2,255.6 125.9,256.6 120.6,257.5 115.3,258.5 110.0,259.5" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,216.2 634.2,215.6 628.9,214.9 623.6,214.2 618.3,213.6 613.0,213.0 607.7,212.3 602.4,211.8 597.1,211.2 591.8,210.6 586.5,210.1 581.2,209.5 575.9,209.0 570.6,208.6 565.3,208.1 560.0,207.7 554.8,207.2 549.5,206.8 544.2,206.5 538.9,206.1 533.6,205.8 528.3,205.5 523.0,205.3 517.7,205.0 512.4,204.8 507.1,204.6 501.8,204.5 496.5,204.4 491.2,204.3 485.9,204.2 480.6,204.2 475.3,204.2 470.0,204.3 464.7,204.3 459.5,204.5 454.2,204.6 448.9,204.7 443.6,204.9 438.3,205.2 433.0,205.4 427.7,205.7 422.4,205.9 417.1,206.3 411.8,206.6 406.5,206.9 401.2,207.3 395.9,207.6 390.6,208.0 385.3,208.4 380.0,208.8 374.7,209.2 369.4,209.6 364.1,210.0 358.9,210.5 353.6,210.9 348.3,211.4 343.0,211.8 337.7,212.3 332.4,212.7 327.1,213.2 321.8,213.7 316.5,214.2 311.2,214.7 305.9,215.2 300.6,215.7 295.3,216.2 290.0,216.8 284.7,217.3 279.4,217.8 274.1,218.4 268.8,219.0 263.5,219.5 258.3,220.1 253.0,220.7 247.7,221.3 242.4,221.9 237.1,222.5 231.8,223.2 226.5,223.8 221.2,224.4 215.9,225.1 210.6,225.7 205.3,226.4 200.0,227.1 194.7,227.8 189.4,228.5 184.1,229.2 178.8,229.9 173.5,230.6 168.2,231.3 162.9,232.0 157.7,232.8 152.4,233.5 147.1,234.3 141.8,235.0 136.5,235.8 131.2,236.6 125.9,237.3 120.6,238.1 115.3,238.9 110.0,239.7" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,193.8 634.2,193.3 628.9,192.8 623.6,192.4 618.3,191.9 613.0,191.5 607.7,191.1 602.4,190.7 597.1,190.3 591.8,189.9 586.5,189.5 581.2,189.1 575.9,188.8 570.6,188.4 565.3,188.1 560.0,187.8 554.8,187.4 549.5,187.1 544.2,186.9 538.9,186.6 533.6,186.3 528.3,186.1 523.0,185.9 517.7,185.6 512.4,185.5 507.1,185.3 501.8,185.1 496.5,185.0 491.2,184.9 485.9,184.8 480.6,184.7 475.3,184.6 470.0,184.6 464.7,184.6 459.5,184.6 454.2,184.7 448.9,184.7 443.6,184.8 438.3,185.0 433.0,185.1 427.7,185.3 422.4,185.6 417.1,185.8 411.8,186.1 406.5,186.5 401.2,186.8 395.9,187.2 390.6,187.6 385.3,188.1 380.0,188.6 374.7,189.1 369.4,189.6 364.1,190.1 358.9,190.7 353.6,191.2 348.3,191.8 343.0,192.4 337.7,193.0 332.4,193.6 327.1,194.2 321.8,194.8 316.5,195.4 311.2,196.0 305.9,196.6 300.6,197.2 295.3,197.8 290.0,198.4 284.7,199.0 279.4,199.6 274.1,200.2 268.8,200.8 263.5,201.4 258.3,202.0 253.0,202.6 247.7,203.2 242.4,203.8 237.1,204.4 231.8,205.0 226.5,205.6 221.2,206.2 215.9,206.8 210.6,207.4 205.3,208.0 200.0,208.5 194.7,209.1 189.4,209.7 184.1,210.3 178.8,210.9 173.5,211.5 168.2,212.1 162.9,212.7 157.7,213.3 152.4,213.9 147.1,214.5 141.8,215.0 136.5,215.6 131.2,216.2 125.9,216.8 120.6,217.4 115.3,218.0 110.0,218.6" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,176.9 634.2,176.6 628.9,176.3 623.6,176.0 618.3,175.7 613.0,175.4 607.7,175.1 602.4,174.9 597.1,174.6 591.8,174.3 586.5,174.1 581.2,173.8 575.9,173.6 570.6,173.3 565.3,173.1 560.0,172.9 554.8,172.6 549.5,172.4 544.2,172.2 538.9,172.0 533.6,171.7 528.3,171.5 523.0,171.3 517.7,171.1 512.4,170.9 507.1,170.8 501.8,170.6 496.5,170.4 491.2,170.2 485.9,170.1 480.6,169.9 475.3,169.8 470.0,169.6 464.7,169.5 459.5,169.3 454.2,169.2 448.9,169.1 443.6,169.0 438.3,168.9 433.0,168.8 427.7,168.7 422.4,168.6 417.1,168.5 411.8,168.5 406.5,168.4 401.2,168.4 395.9,168.3 390.6,168.3 385.3,168.3 380.0,168.3 374.7,168.3 369.4,168.3 364.1,168.4 358.9,168.4 353.6,168.5 348.3,168.6 343.0,168.7 337.7,168.9 332.4,169.1 327.1,169.3 321.8,169.5 316.5,169.8 311.2,170.1 305.9,170.4 300.6,170.8 295.3,171.2 290.0,171.7 284.7,172.1 279.4,172.6 274.1,173.1 268.8,173.6 263.5,174.2 258.3,174.7 253.0,175.3 247.7,175.8 242.4,176.4 237.1,176.9 231.8,177.4 226.5,178.0 221.2,178.5 215.9,179.0 210.6,179.5 205.3,179.9 200.0,180.4 194.7,180.9 189.4,181.3 184.1,181.7 178.8,182.1 173.5,182.5 168.2,182.9 162.9,183.3 157.7,183.7 152.4,184.0 147.1,184.4 141.8,184.7 136.5,185.0 131.2,185.3 125.9,185.6 120.6,185.9 115.3,186.2 110.0,186.5" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,160.0 634.2,159.9 628.9,159.7 623.6,159.6 618.3,159.5 613.0,159.3 607.7,159.2 602.4,159.1 597.1,158.9 591.8,158.8 586.5,158.7 581.2,158.5 575.9,158.4 570.6,158.3 565.3,158.1 560.0,158.0 554.8,157.8 549.5,157.7 544.2,157.5 538.9,157.4 533.6,157.2 528.3,157.1 523.0,156.9 517.7,156.7 512.4,156.5 507.1,156.4 501.8,156.2 496.5,156.0 491.2,155.8 485.9,155.6 480.6,155.4 475.3,155.1 470.0,154.9 464.7,154.7 459.5,154.4 454.2,154.1 448.9,153.9 443.6,153.6 438.3,153.3 433.0,152.9 427.7,152.6 422.4,152.2 417.1,151.9 411.8,151.5 406.5,151.1 401.2,150.6 395.9,150.2 390.6,149.7 385.3,149.2 380.0,148.7 374.7,148.2 369.4,147.6 364.1,147.1 358.9,146.5 353.6,145.9 348.3,145.3 343.0,144.7 337.7,144.1 332.4,143.4 327.1,142.8 321.8,142.2 316.5,141.5 311.2,140.9 305.9,140.3 300.6,139.7 295.3,139.0 290.0,138.4 284.7,137.8 279.4,137.2 274.1,136.6 268.8,136.0 263.5,135.4 258.3,134.8 253.0,134.2 247.7,133.6 242.4,133.1 237.1,132.5 231.8,132.0 226.5,131.4 221.2,130.9 215.9,130.4 210.6,129.8 205.3,129.3 200.0,128.8 194.7,128.3 189.4,127.8 184.1,127.4 178.8,126.9 173.5,126.4 168.2,125.9 162.9,125.5 157.7,125.0 152.4,124.6 147.1,124.2 141.8,123.8 136.5,123.3 131.2,122.9 125.9,122.5 120.6,122.1 115.3,121.7 110.0,121.3" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,145.0 634.2,145.0 628.9,145.0 623.6,145.0 618.3,145.0 613.0,145.0 607.7,145.0 602.4,145.0 597.1,145.0 591.8,145.0 586.5,145.0 581.2,144.9 575.9,144.9 570.6,144.9 565.3,144.8 560.0,144.8 554.8,144.7 549.5,144.6 544.2,144.5 538.9,144.5 533.6,144.4 528.3,144.3 523.0,144.1 517.7,144.0 512.4,143.9 507.1,143.7 501.8,143.5 496.5,143.4 491.2,143.2 485.9,143.0 480.6,142.8 475.3,142.5 470.0,142.3 464.7,142.0 459.5,141.7 454.2,141.4 448.9,141.1 443.6,140.8 438.3,140.4 433.0,140.1 427.7,139.7 422.4,139.3 417.1,138.9 411.8,138.5 406.5,138.0 401.2,137.6 395.9,137.1 390.6,136.6 385.3,136.1 380.0,135.6 374.7,135.1 369.4,134.6 364.1,134.1 358.9,133.6 353.6,133.1 348.3,132.6 343.0,132.0 337.7,131.5 332.4,131.0 327.1,130.4 321.8,129.9 316.5,129.4 311.2,128.8 305.9,128.3 300.6,127.8 295.3,127.2 290.0,126.7 284.7,126.1 279.4,125.6 274.1,125.1 268.8,124.5 263.5,124.0 258.3,123.5 253.0,123.0 247.7,122.4 242.4,121.9 237.1,121.4 231.8,120.8 226.5,120.3 221.2,119.8 215.9,119.3 210.6,118.7 205.3,118.2 200.0,117.7 194.7,117.2 189.4,116.7 184.1,116.1 178.8,115.6 173.5,115.1 168.2,114.6 162.9,114.1 157.7,113.5 152.4,113.0 147.1,112.5 141.8,112.0 136.5,111.5 131.2,111.0 125.9,110.5 120.6,109.9 115.3,109.4 110.0,108.9" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,128.1 634.2,128.3 628.9,128.5 623.6,128.7 618.3,128.8 613.0,129.0 607.7,129.1 602.4,129.2 597.1,129.4 591.8,129.5 586.5,129.6 581.2,129.7 575.9,129.8 570.6,129.8 565.3,129.9 560.0,129.9 554.8,130.0 549.5,130.0 544.2,130.0 538.9,130.0 533.6,130.0 528.3,129.9 523.0,129.9 517.7,129.8 512.4,129.8 507.1,129.7 501.8,129.6 496.5,129.4 491.2,129.3 485.9,129.2 480.6,129.0 475.3,128.8 470.0,128.6 464.7,128.4 459.5,128.2 454.2,127.9 448.9,127.7 443.6,127.4 438.3,127.1 433.0,126.8 427.7,126.5 422.4,126.2 417.1,125.8 411.8,125.5 406.5,125.2 401.2,124.8 395.9,124.5 390.6,124.1 385.3,123.7 380.0,123.3 374.7,122.9 369.4,122.6 364.1,122.2 358.9,121.8 353.6,121.4 348.3,121.0 343.0,120.5 337.7,120.1 332.4,119.7 327.1,119.3 321.8,118.9 316.5,118.4 311.2,118.0 305.9,117.6 300.6,117.1 295.3,116.7 290.0,116.2 284.7,115.8 279.4,115.3 274.1,114.8 268.8,114.4 263.5,113.9 258.3,113.4 253.0,112.9 247.7,112.4 242.4,111.9 237.1,111.4 231.8,110.9 226.5,110.4 221.2,109.9 215.9,109.4 210.6,108.9 205.3,108.3 200.0,107.8 194.7,107.3 189.4,106.7 184.1,106.2 178.8,105.6 173.5,105.0 168.2,104.5 162.9,103.9 157.7,103.3 152.4,102.7 147.1,102.1 141.8,101.5 136.5,100.9 131.2,100.3 125.9,99.7 120.6,99.1 115.3,98.5 110.0,97.9" fill="none" stroke="#2a6fdb" stroke-width="2.4"/><polyline points="639.5,111.2 634.2,111.6 628.9,111.9 623.6,112.3 618.3,112.6 613.0,112.9 607.7,113.2 602.4,113.4 597.1,113.7 591.8,114.0 586.5,114.2 581.2,114.4 575.9,114.6 570.6,114.8 565.3,115.0 560.0,115.1 554.8,115.3 549.5,115.4 544.2,115.5 538.9,115.6 533.6,115.7 528.3,115.8 523.0,115.8 517.7,115.8 512.4,115.8 507.1,115.8 501.8,115.8 496.5,115.8 491.2,115.7 485.9,115.7 480.6,115.6 475.3,115.5 470.0,115.4 464.7,115.3 459.5,115.2 454.2,115.0 448.9,114.9 443.6,114.7 438.3,114.5 433.0,114.4 427.7,114.2 422.4,114.0 417.1,113.8 411.8,113.6 406.5,113.3 401.2,113.1 395.9,112.9 390.6,112.6 385.3,112.4 380.0,112.2 374.7,111.9 369.4,111.6 364.1,111.4 358.9,111.1 353.6,110.8 348.3,110.5 343.0,110.2 337.7,109.9 332.4,109.6 327.1,109.3 321.8,109.0 316.5,108.6 311.2,108.3 305.9,107.9 300.6,107.6 295.3,107.2 290.0,106.8 284.7,106.4 279.4,106.1 274.1,105.6 268.8,105.2 263.5,104.8 258.3,104.4 253.0,103.9 247.7,103.5 242.4,103.0 237.1,102.5 231.8,102.1 226.5,101.6 221.2,101.0 215.9,100.5 210.6,100.0 205.3,99.5 200.0,98.9 194.7,98.3 189.4,97.8 184.1,97.2 178.8,96.6 173.5,96.0 168.2,95.4 162.9,94.7 157.7,94.1 152.4,93.5 147.1,92.8 141.8,92.1 136.5,91.5 131.2,90.8 125.9,90.1 120.6,89.4 115.3,88.7 110.0,88.0" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,88.8 634.2,89.3 628.9,89.9 623.6,90.4 618.3,90.9 613.0,91.4 607.7,91.9 602.4,92.4 597.1,92.8 591.8,93.3 586.5,93.7 581.2,94.1 575.9,94.4 570.6,94.8 565.3,95.1 560.0,95.4 554.8,95.7 549.5,96.0 544.2,96.3 538.9,96.5 533.6,96.8 528.3,97.0 523.0,97.2 517.7,97.4 512.4,97.5 507.1,97.7 501.8,97.8 496.5,97.9 491.2,98.0 485.9,98.1 480.6,98.2 475.3,98.3 470.0,98.4 464.7,98.4 459.5,98.5 454.2,98.5 448.9,98.5 443.6,98.5 438.3,98.5 433.0,98.5 427.7,98.5 422.4,98.5 417.1,98.5 411.8,98.5 406.5,98.4 401.2,98.4 395.9,98.3 390.6,98.2 385.3,98.2 380.0,98.1 374.7,98.0 369.4,97.9 364.1,97.8 358.9,97.7 353.6,97.5 348.3,97.4 343.0,97.2 337.7,97.1 332.4,96.9 327.1,96.7 321.8,96.5 316.5,96.3 311.2,96.1 305.9,95.8 300.6,95.6 295.3,95.3 290.0,95.0 284.7,94.8 279.4,94.4 274.1,94.1 268.8,93.8 263.5,93.4 258.3,93.0 253.0,92.6 247.7,92.2 242.4,91.8 237.1,91.4 231.8,90.9 226.5,90.4 221.2,89.9 215.9,89.4 210.6,88.9 205.3,88.3 200.0,87.7 194.7,87.2 189.4,86.6 184.1,85.9 178.8,85.3 173.5,84.6 168.2,84.0 162.9,83.3 157.7,82.6 152.4,81.9 147.1,81.1 141.8,80.4 136.5,79.6 131.2,78.8 125.9,78.0 120.6,77.2 115.3,76.4 110.0,75.5" fill="none" stroke="#98a2b3" stroke-width="1.2"/><polyline points="639.5,70.0 634.2,70.8 628.9,71.5 623.6,72.2 618.3,72.9 613.0,73.6 607.7,74.2 602.4,74.8 597.1,75.4 591.8,76.0 586.5,76.6 581.2,77.1 575.9,77.7 570.6,78.2 565.3,78.6 560.0,79.1 554.8,79.5 549.5,80.0 544.2,80.4 538.9,80.7 533.6,81.1 528.3,81.5 523.0,81.8 517.7,82.1 512.4,82.4 507.1,82.7 501.8,83.0 496.5,83.3 491.2,83.5 485.9,83.8 480.6,84.0 475.3,84.2 470.0,84.5 464.7,84.7 459.5,84.9 454.2,85.1 448.9,85.2 443.6,85.4 438.3,85.6 433.0,85.7 427.7,85.9 422.4,86.0 417.1,86.1 411.8,86.3 406.5,86.4 401.2,86.5 395.9,86.6 390.6,86.6 385.3,86.7 380.0,86.8 374.7,86.8 369.4,86.8 364.1,86.9 358.9,86.9 353.6,86.9 348.3,86.8 343.0,86.8 337.7,86.8 332.4,86.7 327.1,86.6 321.8,86.5 316.5,86.4 311.2,86.3 305.9,86.1 300.6,85.9 295.3,85.8 290.0,85.6 284.7,85.3 279.4,85.1 274.1,84.8 268.8,84.5 263.5,84.2 258.3,83.9 253.0,83.5 247.7,83.2 242.4,82.8 237.1,82.4 231.8,81.9 226.5,81.4 221.2,81.0 215.9,80.4 210.6,79.9 205.3,79.3 200.0,78.8 194.7,78.2 189.4,77.5 184.1,76.9 178.8,76.2 173.5,75.5 168.2,74.8 162.9,74.0 157.7,73.3 152.4,72.5 147.1,71.7 141.8,70.9 136.5,70.0 131.2,69.2 125.9,68.3 120.6,67.4 115.3,66.5 110.0,65.5" fill="none" stroke="#98a2b3" stroke-width="1.2"/>
  <circle cx="110.0" cy="97.9" r="5" fill="#e0662b"/>
  <text x="106.0" y="83.9" text-anchor="middle">x₀ = f(·)</text>
  <circle cx="587.1" cy="129.6" r="4.5" fill="#2a6fdb"/><path d="M587.1,129.6 Q348.5,57.9 116.0,93.9" fill="none" stroke="#e0662b" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#cfa)"/><text x="587.1" y="149.6" text-anchor="middle" class="sm">(x₁, 1)</text><circle cx="401.5" cy="124.8" r="4.5" fill="#2a6fdb"/><path d="M401.5,124.8 Q255.7,57.9 116.0,93.9" fill="none" stroke="#e0662b" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#cfa)"/><text x="401.5" y="144.8" text-anchor="middle" class="sm">(x_t, t)</text><circle cx="242.6" cy="112.0" r="4.5" fill="#2a6fdb"/><path d="M242.6,112.0 Q176.3,57.9 116.0,93.9" fill="none" stroke="#e0662b" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#cfa)"/><text x="242.6" y="132.0" text-anchor="middle" class="sm">(x_t′, t′)</text>
  <line x1="110" y1="294" x2="640" y2="294" stroke="#98a2b3"/>
  <text x="110" y="312" text-anchor="middle" class="sm">t = 0 (data)</text>
  <text x="640" y="312" text-anchor="middle" class="sm">t = 1 (noise)</text>
  <text x="380" y="332" text-anchor="middle" class="sm">Gray: probability flow ODE trajectories (1-D bimodal data, exact score). The three blue points share one endpoint (orange).</text>
</svg>
<figcaption>The consistency function: any point on a trajectory maps to the endpoint of that trajectory. A consistency model learns the orange dashed arrows, while an ODE solver can only walk along the blue line one small step at a time.</figcaption>
</figure>

The converse also holds: a function that satisfies the boundary condition and is constant on every trajectory is the consistency function. Training a consistency model means using these two conditions to constrain a network.

### 1.3 What you should know after reading

After reading this post you should know: what the consistency function is, how a parameterization guarantees the boundary condition, how to train it using only the self-consistency of two neighboring points (with a single teacher step, or with no teacher at all), why we need an [EMA](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters) target network, why the number of intervals $$N$$ involves a trade-off, and how LCM applies all this to Stable Diffusion.

The rest is organized as follows. [Section 3](#3-consistency-models) defines consistency models, gives the parameterization and sampling, and checks them with a 1-D Gaussian worked by hand. [Section 4](#4-consistency-distillation-cd) and [Section 5](#5-consistency-training-ct-no-teacher-needed) cover consistency distillation and teacher-free consistency training. [Section 6](#6-lcm-applying-consistency-distillation-to-stable-diffusion) is LCM, and [Section 7](#7-further-developments) surveys further developments. [Section 8](#8-implementation) gives the implementation, and [Section 9](#9-experiments) verifies it with 2-D and FashionMNIST experiments.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$t \in [0, 1]$$ | Time; $$t=0$$ is data, $$t=1$$ is noise | `t` | `[B]` |
| $$x_t = (1-t)x_0 + t\epsilon$$ | Straight-line path (same as flow matching and SD3) | `x_t` | `[B, C, H, W]` |
| $$v_\phi(x_t, t)$$ | The teacher's velocity field, with parameters $$\phi$$ frozen | `teacher(x, t, y)` | `[B, C, H, W]` |
| $$f(x_t, t)$$ | The (true) consistency function: the endpoint of the teacher's ODE trajectory | none | |
| $$f_\theta(x_t, t)$$ | The consistency model (the student) | `consistency_fn(student, x, t, y)` | `[B, C, H, W]` |
| $$F_\theta(x_t, t)$$ | The raw output of the student network | `student(x, t, y)` | `[B, C, H, W]` |
| $$\theta^-$$ | Parameters of the target network (an EMA of $$\theta$$, or a stop-gradient copy) | `target` | |
| $$\mu$$ | EMA coefficient of the target network | `MU` | float |
| $$0 = t_0 < t_1 < \cdots < t_N = 1$$ | Time discretization with $$N$$ intervals | `ts`, `N` | `[N+1]` |
| $$d(\cdot, \cdot)$$ | Distance function (L2, L1, LPIPS, pseudo-Huber) | `F.mse_loss` | |
| $$w$$ | CFG strength; $$w = 1$$ is plain conditional generation ([Section 6](#6-lcm-applying-consistency-distillation-to-stable-diffusion)) | `W` | float |
| $$m,\ \sigma_d$$ | Mean and standard deviation of the 1-D data distribution in the worked example | `m`, `sd` | float |

In this post $$\mu$$ only denotes the EMA coefficient of the target network (see [the neural network basics post, Section 7.3](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters)). The LCM paper writes CFG as $$(1+\omega)\epsilon_c - \omega\epsilon_u$$, which corresponds to $$w = 1 + \omega$$ here.

**Comparison with the original paper's notation.** The original paper [[1]](#ref-1) uses the EDM parameterization: $$x_t = x_0 + t\epsilon$$, $$t \in [\epsilon, T]$$, $$\epsilon = 0.002$$, $$T = 80$$, with the boundary condition at $$t = \epsilon$$, and it writes the probability flow ODE as $$dx/dt = -t\nabla\log p_t(x)$$. This post keeps the straight-line path used throughout this series, with $$t \in [0, 1]$$ and the boundary condition at $$t = 0$$. The two derivations are entirely parallel, and [Section 3.2](#32-parameterization-making-the-boundary-condition-hold-automatically) compares the two parameterizations. The "$$\epsilon$$" in the original paper is the minimum time, not the noise $$\epsilon$$.

## 3. Consistency models

### 3.1 The learning goal

A consistency model $$f_\theta(x_t, t)$$ should approximate the true consistency function $$f$$. If we had many "(start, endpoint)" pairs from the teacher ODE, we could regress on them directly. But generating pairs means solving the ODE for every sample, which is expensive (this is what Reflow does). Consistency models use only two **local** constraints instead:

1. **Boundary condition** $$f_\theta(x, 0) = x$$: guaranteed directly by the parameterization ([Section 3.2](#32-parameterization-making-the-boundary-condition-hold-automatically)), so nothing needs to be learned;
2. **Self-consistency**: for two **neighboring** times $$t_n < t_{n+1}$$ on an ODE trajectory, require $$f_\theta(x_{t_{n+1}}, t_{n+1}) = f_\theta(x_{t_n}, t_n)$$.

A pair of neighboring points needs only one small ODE step ([Section 4](#4-consistency-distillation-cd)), or no teacher at all ([Section 5](#5-consistency-training-ct-no-teacher-needed)). The boundary condition pins down the value at $$t_0 = 0$$, and self-consistency then propagates it segment by segment to $$t_1, t_2, \dots, t_N = 1$$. This is just mathematical induction: once every segment is aligned, the value along the whole trajectory equals the endpoint.

### 3.2 Parameterization: making the boundary condition hold automatically

If the network outputs $$f_\theta$$ directly, then at $$t = 0$$ its output must equal its input exactly, which is hard to learn. The original paper uses a **skip connection**:

<span id="eq-1"></span>

$$
f_\theta(x, t) = c_{\text{skip}}(t)\,x + c_{\text{out}}(t)\,F_\theta(x, t),\qquad c_{\text{skip}}(0) = 1,\ c_{\text{out}}(0) = 0
\tag{1}
$$

Whatever the network $$F_\theta$$ outputs, $$f_\theta(x, 0) = x$$ at $$t = 0$$. On the straight-line path we take

<span id="eq-2"></span>

$$
f_\theta(x_t, t) = x_t - t\,F_\theta(x_t, t)
\tag{2}
$$

that is, $$c_{\text{skip}} = 1$$ and $$c_{\text{out}} = -t$$. This choice has two advantages:

- **It has the same form as the teacher's output.** One Euler step of the teacher straight to $$t = 0$$ is $$x_t - t\,v_\phi(x_t, t)$$ (the $$\hat x_0$$ in Eq. (8) of the flow matching post). So when we initialize $$F_\theta$$ from the teacher network, the student starts out equal to "one Euler step of the teacher", and training only has to correct it.
- **The meaning is clear.** By [Eq. (2)](#eq-2), $$F_\theta = (x_t - f_\theta)/t$$ is the **average velocity** for going from $$x_t$$ to the endpoint: displacement divided by time. The teacher predicts the **instantaneous velocity** $$v$$, while the consistency model predicts the average velocity over the whole segment. When the trajectory is straight the two are equal, and one Euler step is enough. When the trajectory is curved they differ, and that difference is exactly what the consistency model has to learn.

| | This post (straight-line path) | Original paper (EDM, $$x_t = x_0 + t\epsilon$$) |
|---|---|---|
| Time range | $$[0, 1]$$ | $$[\epsilon, T]$$, $$\epsilon = 0.002$$, $$T = 80$$ |
| $$c_{\text{skip}}(t)$$ | $$1$$ | $$\dfrac{\sigma_d^2}{(t-\epsilon)^2 + \sigma_d^2}$$ |
| $$c_{\text{out}}(t)$$ | $$-t$$ | $$\dfrac{\sigma_d\,(t-\epsilon)}{\sqrt{\sigma_d^2 + t^2}}$$ |
| Boundary condition | $$f_\theta(x, 0) = x$$ | $$f_\theta(x, \epsilon) = x$$ |

The original paper's coefficients come from EDM's network preconditioning. They keep the variance of the network's input and output at about 1 for all $$t$$ ($$\sigma_d = 0.5$$ is the standard deviation of the data).

#### Worked example: the consistency function of a 1-D Gaussian

The data is a 1-D Gaussian $$\mathcal{N}(m, \sigma_d^2)$$ with $$m = 2$$, $$\sigma_d = 0.5$$, and the straight-line path $$x_t = (1-t)x_0 + t\epsilon$$. Then $$x_t$$ is also Gaussian, with mean $$(1-t)m$$ and standard deviation $$s_t = \sqrt{(1-t)^2\sigma_d^2 + t^2}$$. In one dimension the probability flow ODE keeps each point's "standard score" unchanged (trajectories never cross, so relative positions are preserved), so the consistency function has a closed form:

$$
f(x_t, t) = m + \sigma_d\,\frac{x_t - (1-t)m}{s_t}
$$

1. **Start from noise.** Take $$x_1 = -1.2$$ ($$s_1 = 1$$): $$f(x_1, 1) = 2 + 0.5 \times (-1.2) = 1.4$$. This is the result of one-step generation.
2. **Another point on the same trajectory.** At $$t = 0.5$$ this trajectory is at $$x_{0.5} = 0.5 \times 2 + s_{0.5}\times(-1.2)$$ with $$s_{0.5} = \sqrt{0.0625 + 0.25} = 0.559$$, so $$x_{0.5} = 0.329$$.
3. **Self-consistency.** $$f(0.329, 0.5) = 2 + 0.5 \times \frac{0.329 - 1}{0.559} = 2 - 0.6 = 1.4$$, the same as in step 1.
4. **Comparison: one Euler step.** At $$t = 1$$, $$x_1 = \epsilon$$ is independent of $$x_0$$, and the velocity field is $$v(x_1, 1) = \mathbb{E}[\epsilon - x_0 \mid x_1] = x_1 - m$$. One Euler step gives $$x_1 - v(x_1, 1) = m = 2$$: **it lands on the mean no matter where it starts**. One Euler step gives the "average answer", while the consistency function gives "the actual endpoint of this trajectory".

Step 4 explains why multistep samplers get blurry with few steps: one Euler step equals the $$\mathbb{E}[x_0 \mid x_t]$$ given by Tweedie's formula (see [the math foundations post, Section 10.4](/deep-learning/en/math-foundation/#104-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score)), which is the average over all possible $$x_0$$ ([the score SDE post, Section 3.2](/deep-learning/en/score-sde/#32-denoising-score-matching)).

#### A minimal version: one-step generation and checking self-consistency

Using the closed-form consistency function above, generate samples from noise in one step and verify self-consistency:

```python
import torch

m, sd = 2.0, 0.5                                    # data distribution N(2, 0.5²)

def s(t): return ((1 - t) ** 2 * sd ** 2 + t ** 2) ** 0.5     # std of x_t
def f(x, t): return m + sd * (x - (1 - t) * m) / s(t)         # consistency fn (closed form)

eps = torch.randn(100_000)                          # noise at t = 1
x0 = f(eps, 1.0)                                    # one-step generation
print(x0.mean(), x0.std())                          # about 2.00, 0.50: the data distribution

x_half = 0.5 * m + s(0.5) * (x0 - m) / sd           # same trajectory, at t = 0.5
print((f(x_half, 0.5) - x0).abs().max())            # about 0: self-consistency

v1 = eps - m                                        # velocity field at t = 1: E[ε − x0 | x_1]
print((eps - v1).std())                             # 0: one Euler step sends all samples to 2
```

The consistency function of real data has no closed form, so we fit it with a network $$f_\theta$$. The following sections show how to train it using only "boundary condition + self-consistency".

### 3.3 Sampling

**One-step sampling.** Draw $$\epsilon \sim \mathcal{N}(0, I)$$ and output $$f_\theta(\epsilon, 1)$$. One network call.

**Multistep sampling.** When the one-step result is not good enough, we can add noise to it again, up to some intermediate time $$\tau$$, and use $$f_\theta$$ to jump back to the endpoint:

<span id="eq-3"></span>

$$
\hat x_0 \leftarrow f_\theta(\epsilon, 1);\qquad
\text{for } \tau \in \{\tau_1 > \tau_2 > \cdots\}:\quad
x_\tau = (1-\tau)\,\hat x_0 + \tau\,z,\ \ z \sim \mathcal{N}(0, I);\quad
\hat x_0 \leftarrow f_\theta(x_\tau, \tau)
\tag{3}
$$

Each re-noising uses **fresh** random noise $$z$$, so multistep sampling is stochastic, much like ancestral sampling in DDPM (see [the overall structure in the diffusion principles post](/deep-learning/en/diffusion-study/#11-what-a-diffusion-model-does)). The intuition: the first step gets the result roughly right but with errors in the details. Adding a little noise "wipes out" the details while keeping the overall structure, and then we jump once more from this less noisy point. The smaller $$\tau$$ is, the less the second step changes. On CIFAR-10, the original paper [[1]](#ref-1) reports an FID (see [the evaluation metrics post, Section 5](/deep-learning/en/metrics/#5-fid)) of 3.55 for one-step consistency distillation and 2.93 for two steps.

> **Pitfalls**
> - Multistep sampling is not "two steps along the ODE": each step jumps straight to the endpoint and then re-noises. So more steps are not guaranteed to be monotonically better, and the choice of $$\tau$$ matters (the original paper picks it with a greedy search).
> - In [Eq. (2)](#eq-2), $$t$$ multiplies the network output, not the input. Writing $$x_t - F_\theta(x_t, t)$$ loses the boundary condition: at $$t = 0$$ the output no longer equals the input.

## 4. Consistency distillation (CD)

### 4.1 The loss

Given a trained teacher (either a noise-predicting diffusion model or a velocity-predicting flow matching model, since both define a probability flow ODE), consistency distillation [[1]](#ref-1) builds a training example at each step as follows:

1. Draw data $$x_0$$, noise $$\epsilon$$, and an interval index $$n \in \{0, \dots, N-1\}$$;
2. Add noise along the forward path to the later time: $$x_{t_{n+1}} = (1 - t_{n+1})\,x_0 + t_{n+1}\,\epsilon$$;
3. Use the **teacher's ODE solver** to take one step back from $$t_{n+1}$$ to the earlier time:

<span id="eq-4"></span>

$$
\hat x_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1})\,v_\phi(x_{t_{n+1}}, t_{n+1})
\tag{4}
$$

(This is the Euler method; the original paper uses Heun's method.) Now $$(x_{t_{n+1}}, t_{n+1})$$ and $$(\hat x_{t_n}, t_n)$$ lie approximately on the same teacher trajectory, so we ask the student to give the same endpoint at both:

<span id="eq-5"></span>

$$
\mathcal{L}_{\text{CD}} = \mathbb{E}\Big[\lambda(t_n)\; d\big(f_\theta(x_{t_{n+1}}, t_{n+1}),\ f_{\theta^-}(\hat x_{t_n}, t_n)\big)\Big]
\tag{5}
$$

**Why the earlier-time term uses $$\theta^-$$.** The earlier time is closer to the endpoint, so the student is more accurate there (at $$t_0$$ it is exactly right by the boundary condition). We therefore treat it as the "target" and only pull the later-time output toward it. The target network's parameters $$\theta^-$$ receive no gradient and are updated by an exponential moving average:

<span id="eq-6"></span>

$$
\theta^- \leftarrow \mu\,\theta^- + (1 - \mu)\,\theta
\tag{6}
$$

The original paper uses $$\mu = 0.95$$ for CD. If both sides used $$\theta$$ and we backpropagated through both, the easiest solution would be for $$f_\theta$$ to output the same constant for every input. Self-consistency would be satisfied perfectly, the boundary condition would constrain it only at the single point $$t=0$$, and training would collapse. Stop-gradient and EMA (see [the neural network basics post, Section 7.3](/deep-learning/en/nn-basics/#73-ema-a-moving-average-of-the-parameters)) make information flow only from $$t_0$$ outward to later times.

**Distance function.** The original paper compares L2, L1 and LPIPS (a perceptual distance), and LPIPS works best on images. $$\lambda(t_n)$$ is a per-interval weight; taking it to be 1 is fine for CD.

### 4.2 Why this learns the teacher's endpoint map

Theorem 1 of the original paper: if the loss reaches 0 and the local error of the ODE solver is $$O((\Delta t)^{p+1})$$ (with $$p = 1$$ for Euler), then

$$
\sup_{n, x}\ \big\lVert f_\theta(x, t_n) - f(x, t_n)\big\rVert = O\big((\Delta t)^p\big),\qquad \Delta t = \max_n (t_{n+1} - t_n)
$$

The proof is the induction from [Section 3.1](#31-the-learning-goal): the error at $$t_0$$ is 0. From $$t_n$$ to $$t_{n+1}$$, the student's error = its error at $$t_n$$ + the solver's one-step error, which is $$O((\Delta t)^{p+1})$$. Summing over $$N \approx 1/\Delta t$$ segments gives a total error of $$O((\Delta t)^p)$$. This is the same order as the global error of "running this solver for $$N$$ steps": **what a consistency model learns is the endpoint map that the teacher gets from an $$N$$-step solver**, compressed into a single network call.

### 4.3 The trade-off in the number of intervals N

The larger $$N$$ is, the shorter each segment, the smaller the teacher's one-step error, and the closer the learned map is to the true ODE endpoint. But each training sample then constrains only a short segment, and the signal has to propagate through more segments to get from $$t_0$$ to $$t = 1$$, so training is slower and depends more on the stability of the target network. The original paper uses $$N = 18$$ for CD on CIFAR-10. [Section 9.1](#91-2-d-distillation-reflow-and-few-step-sampling-of-the-teacher) compares $$N = 4, 20, 80$$ on 2-D data.

## 5. Consistency training (CT): no teacher needed

### 5.1 Replacing the teacher with the conditional path

In [Eq. (4)](#eq-4) the teacher only supplies the direction for one step from $$x_{t_{n+1}}$$ toward $$t_n$$, namely the velocity field $$v(x_{t_{n+1}}, t_{n+1}) = \mathbb{E}[\epsilon - x_0 \mid x_{t_{n+1}}]$$. During training we actually know the pair $$(x_0, \epsilon)$$ that produced $$x_{t_{n+1}}$$, so we can substitute the **conditional velocity** $$\epsilon - x_0$$:

<span id="eq-7"></span>

$$
\hat x_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1})(\epsilon - x_0) = (1 - t_n)\,x_0 + t_n\,\epsilon
\tag{7}
$$

In other words, **noising the same pair $$(x_0, \epsilon)$$ to the two times $$t_n$$ and $$t_{n+1}$$** gives a training pair with no teacher network at all. This is consistency training (CT) [[1]](#ref-1).

It is the same trick as "replace the marginal velocity with the conditional velocity" in [the flow matching post, Section 4.3](/deep-learning/en/flow-matching/#43-the-conditional-flow-matching-loss): the conditional velocity is an unbiased estimate of the marginal velocity, because $$\mathbb{E}[\epsilon - x_0 \mid x_t] = v(x_t, t)$$. The original paper states this in an equivalent way (under the EDM parameterization, $$-(x_t - x_0)/t^2$$ is an unbiased estimate of the score). The paper also proves that in the limit $$\Delta t \to 0$$, CT and CD have the same loss gradient.

### 5.2 Why CT is harder

Unbiased does not mean low variance. The teacher's velocity $$v$$ is an average over all possible $$(x_0, \epsilon)$$, while $$\epsilon - x_0$$ is a single sample from it and is very noisy. Every training pair in CD lies approximately on one ODE trajectory. A CT training pair lies on one **straight line** (the conditional path), while ODE trajectories are curved, so the two points are not on the same ODE trajectory. This bias can be ignored only when $$\Delta t$$ is very small, but a small $$\Delta t$$ weakens the training signal.

The original paper's remedy is to vary $$N$$ and $$\mu$$ during training: start with a small $$N$$ (long intervals, strong signal, large bias) and gradually increase $$N$$ (smaller bias). On CIFAR-10, one-step CT reaches an FID of 8.70, clearly worse than the 3.55 of CD.

### 5.3 iCT: improved consistency training

Song and Dhariwal [[2]](#ref-2) analyzed the problems of CT and proposed several improvements that let CT beat CD for the first time (one-step FID 2.51 on CIFAR-10 and 3.25 on ImageNet 64×64):

1. **Remove the EMA of the target network**: $$\mu = 0$$, $$\theta^- = \text{stopgrad}(\theta)$$. Their analysis is that the argument for CT being equivalent to CD as $$\Delta t \to 0$$ requires the target to be the stop-gradient $$\theta$$ itself, so EMA is not theoretically necessary. In experiments, together with the changes below, removing it works better.
2. **Pseudo-Huber distance** $$d(x, y) = \sqrt{\lVert x - y\rVert^2 + c^2} - c$$: it behaves like L2 for small errors and like L1 for large ones, so it is insensitive to a few outlier training pairs. LPIPS is no longer needed (LPIPS uses a network trained on ImageNet, which raises the suspicion of "leakage" into FID).
3. **A curriculum that doubles the number of intervals**: $$N$$ starts at 10 and doubles every fixed number of steps, up to 1280.
4. **The sampling distribution over time**: the interval index is no longer drawn uniformly, but from a log-normal distribution that favors medium noise levels.
5. **Weight** $$\lambda(t_n) = 1/(t_{n+1} - t_n)$$: the shorter the interval, the smaller the difference between the two outputs, so the weight scales it up accordingly.

> **Pitfalls**
> - The two times in CT must use the **same** $$\epsilon$$ ([Eq. (7)](#eq-7)). If you draw the noise separately, there is no correspondence between the two points, and the loss just pushes the output toward the mean.
> - Do not generalize "remove the EMA" to CD: iCT's analysis is about CT, and CD still uses an EMA target network.
> - In CD the student network is usually initialized from the teacher ([Section 3.2](#32-parameterization-making-the-boundary-condition-hold-automatically)), while CT starts from random initialization.

## 6. LCM: applying consistency distillation to Stable Diffusion

LCM (Latent Consistency Models) [[3]](#ref-3) applies consistency distillation to latent text-to-image models such as Stable Diffusion. It generates 768×768 images in 2–4 steps, and training takes only about 32 A100 GPU hours. It makes three changes on top of CD.

**1. Distill in latent space.** The teacher is the U-Net of [Latent Diffusion](/deep-learning/en/latent-diffusion/), and the student learns the consistency function on the latents of the VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)). This is not essentially different from CD in pixel space.

**2. Distill CFG at the same time.** Text-to-image generation needs CFG, and CFG calls the network twice per step. In LCM, the teacher step in [Eq. (4)](#eq-4) follows the **guided ODE**:

<span id="eq-8"></span>

$$
\tilde\epsilon_\phi(z_t, c, w) = \epsilon_\phi(z_t, \varnothing) + w\,\big(\epsilon_\phi(z_t, c) - \epsilon_\phi(z_t, \varnothing)\big)
\tag{8}
$$

Eq. (8) uses this series' CFG notation, where $$w = 1$$ is plain conditional generation. The student learns the endpoint map of this "augmented ODE". The guidance strength is drawn at random from an interval during training: the LCM paper writes guidance as $$(1+\omega)\,\epsilon_c - \omega\,\epsilon_u$$ with $$\omega \in [2, 14]$$, which is $$w = 1 + \omega \in [3, 15]$$ in this post's notation. The drawn strength is fed to the student as an extra condition (like the timestep embedding). At sampling time the student is called once and no second CFG call is needed, and $$w$$ is an input that directly controls the guidance strength.

**3. Skipping steps.** SD has 1000 discrete timesteps, and neighboring ones are almost identical, so by the analysis in [Section 4.3](#43-the-trade-off-in-the-number-of-intervals-n) the signal is too weak. LCM lets the teacher skip $$k = 20$$ timesteps at a time (using DDIM or DPM-Solver as the solver), that is, $$t_{n+k} \to t_n$$, which is equivalent to $$N = 50$$.

**LCM-LoRA** [[4]](#ref-4) restricts the trainable parameters of the distillation to [LoRA](/deep-learning/en/lora/). The resulting LoRA weights can be seen as an "acceleration vector" that can be added directly to other fine-tuned versions of the same base model (all kinds of style models), so they can generate in about 4 steps without redistilling. This is why LCM is widely used in the community.

The teacher step in the FashionMNIST experiment of this post is also written in a CFG form (`teacher_step` in [Section 8](#8-implementation)); with $$w = 1$$ it reduces to the unguided case.

## 7. Further developments

| Method | Change | Notes |
|---|---|---|
| sCM [[5]](#ref-5) | Continuous-time ($$N \to \infty$$) consistency models | As $$\Delta t \to 0$$, the discrete loss becomes a constraint on the time derivative of $$f_\theta$$ along the trajectory. With a new path parameterization (TrigFlow) and several tricks for stable training, it scales to 1.5B parameters and reaches a two-step FID of 1.88 on ImageNet 512×512 |
| Consistency trajectory models (CTM) | Learn jumps between arbitrary times $$t \to s$$, not only to the endpoint | Consistency models (jump only to 0) and ODE solvers (take only a small step) are its two extremes |
| MeanFlow | Directly learn the average velocity over an interval | As [Section 3.2](#32-parameterization-making-the-boundary-condition-hold-automatically) noted, $$F_\theta$$ is the average velocity over $$[0, t]$$. MeanFlow generalizes it to any interval $$[r, t]$$ and replaces the target network with an identity |
| Distribution matching (DMD), adversarial (ADD) | No pointwise correspondence | Only require the student's output distribution to match the teacher's (or the data's); see [the real-time video diffusion post](/deep-learning/en/fast-video-diffusion/#4-dmd-distribution-matching-distillation) |

Real systems often combine these methods. For example, first run consistency distillation to get a few-step student, then fine-tune it with a distribution matching or adversarial loss to recover the detail lost in one-step generation.

## 8. Implementation

The code in this section comes from the FashionMNIST experiment in [Section 9.2](#92-fashionmnist-distilling-from-a-flow-matching-teacher). The teacher is the class-conditional Tiny U-Net from the [flow matching](/deep-learning/en/flow-matching/) post ($$v_\phi(x_t, t, y)$$). The student and the target network have the same structure as the teacher and are initialized from its weights.

### 8.1 The consistency function and one teacher step

```python
def consistency_fn(net, x, t, y):
    """Eq. (2): f_θ(x, t) = x − t F_θ(x, t). At t = 0 it equals x whatever the net outputs."""
    return x - t.view(-1, 1, 1, 1) * net(x, t, y)


@torch.no_grad()
def teacher_step(teacher, x, t, t_prev, y, w):
    """Eq. (4): one Euler step of the teacher ODE from t to t_prev < t.

    With w ≠ 1 it uses CFG (Eq. (8) of LCM).
    """
    if w == 1.0:
        v = teacher(x, t, y)
    else:
        null = torch.full_like(y, teacher.null_class_id)
        vc, vu = teacher(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).chunk(2)
        v = vu + w * (vc - vu)
    return x + (t_prev - t).view(-1, 1, 1, 1) * v
```

### 8.2 The loss and the target network

```python
def cd_loss(student, target, teacher, x0, y, ts, w):
    B = x0.shape[0]
    n = torch.randint(0, N, (B,))                          # interval [t_n, t_{n+1}], t_0 = 0
    t_hi, t_lo = ts[n + 1], ts[n]
    z = torch.randn_like(x0)
    # x_{t_{n+1}}: add noise along the forward path
    x_hi = (1 - t_hi).view(-1, 1, 1, 1) * x0 + t_hi.view(-1, 1, 1, 1) * z
    x_lo = teacher_step(teacher, x_hi, t_hi, t_lo, y, w)  # x̂_{t_n}: one teacher step
    with torch.no_grad():
        tgt = consistency_fn(target, x_lo, t_lo, y)          # f_{θ⁻}(x̂_{t_n}, t_n)
    return F.mse_loss(consistency_fn(student, x_hi, t_hi, y), tgt)  # Eq. (5), d = L2, λ = 1


# In the training loop, after each optimizer step on the student, update the target (Eq. (6))
with torch.no_grad():
    for pt, ps in zip(target.parameters(), student.parameters()):
        pt.mul_(MU).add_(ps, alpha=1 - MU)  # θ⁻ ← μ θ⁻ + (1 − μ) θ
```

Consistency training (CT) changes only one line: `x_lo` no longer comes from the teacher, but is obtained by noising to `t_lo` with the same `z` ([Eq. (7)](#eq-7)):

```python
# noise the same pair (x0, z) to t_n; no teacher needed
x_lo = (1 - t_lo).view(-1, 1, 1, 1) * x0 + t_lo.view(-1, 1, 1, 1) * z
```

### 8.3 Sampling

```python
@torch.no_grad()
def cm_sample(net, eps, y, taus=()):
    """Eq. (3): one-step jump to the endpoint; for each τ in taus, re-noise to τ and jump."""
    x = consistency_fn(net, eps, torch.ones(len(eps)), y)
    for tau in taus:
        z = torch.randn_like(x)                                  # fresh noise each time
        x_tau = (1 - tau) * x + tau * z
        x = consistency_fn(net, x_tau, torch.full((len(eps),), tau), y)
    return x
```

### 8.4 Summary of the pipeline

The full pipeline of consistency distillation, from preparation to sampling:

| Step | What to do | Formula |
|---|---|---|
| Prepare | A trained teacher $$v_\phi$$; copy it to initialize the student $$F_\theta$$ and the target network $$F_{\theta^-}$$ | |
| Sample | $$x_0, \epsilon$$, interval $$n$$; $$x_{t_{n+1}} = (1-t_{n+1})x_0 + t_{n+1}\epsilon$$ | |
| Teacher step | $$\hat x_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1})\,v_\phi$$ (optionally with CFG) | [Eq. (4)](#eq-4), (8) |
| Loss | $$d\big(f_\theta(x_{t_{n+1}}, t_{n+1}),\ f_{\theta^-}(\hat x_{t_n}, t_n)\big)$$, with gradients only for $$\theta$$ | [Eq. (2)](#eq-2), (5) |
| Update | The optimizer updates $$\theta$$; $$\theta^- \leftarrow \mu\theta^- + (1-\mu)\theta$$ | [Eq. (6)](#eq-6) |
| Sample | $$f_\theta(\epsilon, 1)$$; re-noise and jump again if needed | [Eq. (3)](#eq-3) |

## 9. Experiments

### 9.1 2-D: distillation, Reflow and few-step sampling of the teacher

**Setup.** The data is the "8 Gaussians" from the [flow matching](/deep-learning/en/flow-matching/) post (a ring of radius 3, each Gaussian with standard deviation 0.15), and the teacher is the 1-Rectified Flow velocity field trained in that post (a three-layer MLP). The student networks have the same structure as the teacher:

- **CD**: the student is initialized from the teacher, $$N = 20$$, $$\mu = 0.95$$, 6000 steps;
- **CT**: random initialization, no teacher, $$N$$ doubles from 10 every 5000 steps up to 80, $$\mu = 0.95$$, 20000 steps;
- **Baselines**: the teacher itself with 1, 2 and 4 Euler steps; and the 2-Rectified Flow (2-RF) obtained with Reflow in the flow matching post, also with 1, 2 and 4 Euler steps.

For multistep consistency sampling ([Eq. (3)](#eq-3)), the re-noising times are $$\tau = 0.5$$ for 2 steps and $$\tau = 0.75, 0.5, 0.25$$ for 4 steps. Each method generates 20000 points, and we measure two metrics:

- **Near-mode fraction**: the fraction of samples within 0.5 of the nearest Gaussian center. The teacher with 100 Euler steps gets 97%;
- **Modes covered**: the number of Gaussians that receive at least 2% of the samples, out of 8.

All training takes about 6 minutes on a CPU.

![2-D: teacher Euler, Reflow, consistency distillation and consistency training](/deep-learning/assets/consistency-models/toy_grid.png)

| Method | 1 step | 2 steps | 4 steps |
|---|---|---|---|
| Teacher Euler | 0%, 0/8 | 17%, 7/8 | 78%, 8/8 |
| Reflow (2-RF) Euler | 78%, 8/8 | 80%, 8/8 | 84%, 8/8 |
| Consistency distillation CD (N = 20) | 90%, 8/8 | 94%, 8/8 | 99%, 8/8 |
| Consistency training CT | 53%, 8/8 | 80%, 8/8 | 93%, 8/8 |

1. **One teacher step collapses to the center.** This matches the 1-D Gaussian worked example in [Section 3.2](#32-parameterization-making-the-boundary-condition-hold-automatically) exactly: one Euler step lands on $$\mathbb{E}[x_0 \mid x_1]$$, which for this symmetric data is the origin. With 2 steps the samples fill the whole disk, and only with 4 steps do they roughly land on the ring.
2. **One-step consistency distillation is close to the teacher with 100 steps.** One-step CD has a near-mode fraction of 90%, a level the teacher itself reaches only with 4 or more steps. The average distance from its one-step output to the endpoint of the teacher's 100-step ODE (from the same starting noise) is 0.089, compared with 2.97 for one teacher Euler step and 0.22 for 4 Euler steps. The student really has learned the endpoint map of the teacher's ODE, not just "some good-looking distribution".
3. **Reflow can also do one step, but is worse than CD.** The one-step result of 2-RF (78%) is much better than one teacher step, but the samples are stretched into thin lines along the ring, and some fall between two Gaussians. Reflow only straightens the trajectories and does not make them fully straight, whereas a consistency model does not require straight trajectories.
4. **CT needs no teacher, but one-step quality is clearly worse.** One-step CT reaches only 53%, with samples scattered over the whole disk, and it improves quickly with multistep sampling (93% at 4 steps). This agrees with the gap in the original paper on CIFAR-10 between one-step CT (FID 8.70) and one-step CD (3.55).
5. **Multistep sampling concentrates the samples.** The near-mode fraction of 4-step CD (99%) is even higher than that of the teacher with 100 steps. Each re-noise-and-jump pulls the samples toward high-density regions once more, so each Gaussian ends up tighter than in the data itself. So multistep consistency sampling is also biased, and more steps do not always get closer to the teacher.

**The role of the number of intervals N and the target network.** Changing one thing at a time while keeping everything else fixed:

| Setting | 1-step near-mode | 1-step coverage | 1-step distance to the teacher's ODE endpoint |
|---|---|---|---|
| CD, N = 4 | 80% | 8/8 | 0.211 |
| CD, N = 20 | 90% | 8/8 | 0.089 |
| CD, N = 80 | 88% | 8/8 | 0.116 |
| CT, N from 10 to 80, μ = 0.95 | 53% | 8/8 | 0.397 |
| CT, fixed N = 20, μ = 0.95 | 31% | 8/8 | 0.652 |
| CT, N from 10 to 80, μ = 0 | 12% | 3/8 | 0.970 |

- **N in CD**: with $$N = 4$$, one teacher step spans too much, and the learned endpoint map deviates from the ODE. With $$N = 80$$, each segment's constraint is too weak, and the signal cannot reach $$t = 1$$ within 6000 steps. The middle value $$N = 20$$ is best, in line with the analysis in [Section 4.3](#43-the-trade-off-in-the-number-of-intervals-n).
- **The N curriculum in CT**: fixed $$N = 20$$ is much worse than "from 10 to 80". Early on the intervals are long and the signal is strong, and later they are short and the bias is small.
- **CT without EMA ($$\mu = 0$$)**: in this small experiment training collapses, and one step covers only 3 Gaussians. When iCT [[2]](#ref-2) removes the EMA, it also uses the pseudo-Huber distance, log-normal time sampling and far more training steps than here, so removing the EMA alone does not reproduce its effect.

### 9.2 FashionMNIST: distilling from a flow matching teacher

**Setup.** The teacher is the class-conditional Tiny U-Net from the [flow matching](/deep-learning/en/flow-matching/) post (0.46M parameters, trained further to 7500 steps in [the DiT post, Section 8.1](/deep-learning/en/dit/#81-dit-vs-u-net)); [the score SDE post, Section 9.4](/deep-learning/en/score-sde/#94-fashionmnist-one-network-sampled-with-an-ode-and-with-an-sde) also uses it. The student and the target network are copied from the teacher, with $$N = 20$$, $$\mu = 0.95$$, L2 distance, Adam with learning rate $$10^{-4}$$, batch size 128, and 1500 training steps (about 17 minutes on a CPU). No CFG is used ($$w = 1$$). The evaluation is the same as in [the score SDE post, Section 9.4](/deep-learning/en/score-sde/#94-fashionmnist-one-network-sampled-with-an-ode-and-with-an-sde): 100 images per class, 1000 in total, and a small classifier computes the class accuracy and the feature FD (lower is better).

![FashionMNIST: teacher Euler and the consistency model](/deep-learning/assets/consistency-models/fmnist_samples.png)

| Method | Network calls | Feature FD | Class accuracy |
|---|---|---|---|
| Teacher Euler | 1 | 360.6 | 52.9% |
| Teacher Euler | 2 | 179.5 | 79.8% |
| Teacher Euler | 4 | 81.3 | 85.1% |
| Teacher Euler | 8 | 45.1 | 82.0% |
| Teacher Euler | 50 | 26.1 | 78.4% |
| Consistency model | 1 | 79.4 | 65.8% |
| Consistency model | 2 | 58.5 | 71.0% |
| Consistency model | 4 | 45.8 | 72.2% |

1. **One teacher step gives a "class-average image".** The 4 images in each column are almost identical, a blurry average of that class, with an FD of 360.6. This is again $$\mathbb{E}[x_0 \mid x_1]$$: one Euler step does not know which garment to pick, so it outputs the average of all garments.
2. **One consistency-model step already gives diverse, sharp samples.** One-step FD drops from the teacher's 360.6 to 79.4, comparable to the teacher with 4 steps (81.3). The 4-step FD of 45.8 is comparable to the teacher with 8 steps (45.1). From the same starting noise, the average L2 distance from the student's one-step output to the endpoint of the teacher's 50-step ODE is 5.4, compared with 11.5 for one teacher Euler step.
3. **There is still a gap to the teacher's 50 steps.** The teacher's 50-step FD is 26.1 and the student's 4-step FD is 45.8. The student's class accuracy (65.8%–72.2%) is also lower than the teacher's multistep sampling (about 78–85%), and some samples lack clear class features. There are three reasons: the student was trained for only 1500 steps (the original paper trains for 800k steps on CIFAR-10), it uses the L2 distance rather than LPIPS, and the network is tiny. What this experiment shows is that "consistency distillation is clearly better than the teacher at the same number of network calls". It does not show that it can reach the quality of the teacher's multistep sampling.
4. **Training is cheap.** Distillation used only about one fifth of the teacher's training budget (7500 steps), and each step costs just one extra teacher forward pass.

The training loss itself is very small (on the order of $$10^{-4}$$) and barely decreases over the whole run: each step only asks the outputs at two neighboring points to agree, and the target network keeps changing, so the size of the loss does not directly reflect sample quality. In practice, watch the sampling metrics rather than the loss.

## 10. Summary

Consistency models share the goal of other few-step methods: get the endpoint of the probability flow ODE with very few network calls. They differ in what they learn and what it costs:

| Method | What it learns | Needs a teacher | Typical steps | Behavior in this post's experiments |
|---|---|---|---|---|
| Teacher ODE solver | Instantaneous velocity, integrated step by step | It is the teacher | 20–50 | One step gives only the average answer (0% in 2-D; feature FD 360.6 on FashionMNIST) |
| Reflow | The velocity after straightening trajectories | Yes, to generate pairs | 1–4 | 78% at 1 step in 2-D; samples stretched into thin lines along the ring |
| Consistency distillation (CD) | The map from any point to the trajectory endpoint | Yes, one small step each time | 1–4 | 90% at 1 step in 2-D; FD 79.4 at 1 step on FashionMNIST, equal to the teacher with 4 steps |
| Consistency training (CT) | Same, with the conditional path in place of the teacher | No | 1–4 | 53% at 1 step in 2-D; improves quickly with more steps |
| LCM / LCM-LoRA | The endpoint map of the CFG-augmented ODE | Yes (the SD base model) | 2–4 | No experiment here; the original paper reports 2–4 steps for 768×768 text-to-image |

Several main threads:

1. **Learn a global map from local constraints only.** The boundary condition is guaranteed by the parameterization $$f_\theta = x - tF_\theta$$, and self-consistency constrains only neighboring points. The stop-gradient target network lets information propagate segment by segment from $$t = 0$$ to $$t = 1$$, and what is learned is the endpoint map of the teacher's $$N$$-step solver.
2. **The number of intervals $$N$$ trades off bias against signal strength.** CD works best with a middle value. CT needs $$N$$ to grow during training, and iCT additionally uses the pseudo-Huber distance, log-normal time sampling and more to surpass CD.
3. **One-step quality still has a gap.** Consistency models are far better than the teacher at the same number of calls, but still fall short of the teacher's multistep sampling. Multistep consistency sampling is also biased, making samples more concentrated than the data. Real systems often add a distribution matching or adversarial loss to recover detail.

## 11. Self-check

1. What is the definition of the consistency function? What two properties does it satisfy?
2. Why does one Euler step send all samples to the "average answer", while the consistency function does not?
3. How does the parameterization in [Eq. (2)](#eq-2) guarantee the boundary condition? What does $$F_\theta$$ mean?
4. What is the difference between multistep consistency sampling and taking several steps along the ODE?
5. How is one training example for consistency distillation built? Which term in the loss uses the target network, and why?
6. What happens if you remove the stop-gradient and use $$\theta$$ on both sides?
7. Why is the error of the learned endpoint map of the same order as the global error of the teacher's $$N$$-step solver?
8. What goes wrong if the number of intervals $$N$$ is too large or too small?
9. How does consistency training get rid of the teacher? Why is it harder than distillation?
10. What improvements does iCT make?
11. How does LCM remove the second network call of CFG? Why does it skip steps?
12. Why can LCM-LoRA be used on other fine-tuned models of the same base model?

<details markdown="1">
<summary>Answers</summary>

1. $$f(x_t, t)$$ is the position at $$t = 0$$ of the probability flow ODE trajectory through $$(x_t, t)$$. Properties: the boundary condition $$f(x, 0) = x$$; and self-consistency: any two points on the same trajectory have the same value.
2. One Euler step uses the instantaneous velocity at that point, which is the average direction over all possible $$x_0$$, so it lands on $$\mathbb{E}[x_0 \mid x_t]$$. The consistency function follows the curved trajectory all the way to its end, which corresponds to one specific data point.
3. $$f_\theta = x - tF_\theta$$, and at $$t = 0$$ the second term is zero. $$F_\theta = (x_t - f_\theta)/t$$ is the average velocity from $$x_t$$ to the endpoint.
4. Multistep consistency sampling jumps straight to the endpoint each time and then re-noises with fresh noise. An ODE solver moves only a small distance per step and adds no new noise.
5. Add noise to $$t_{n+1}$$, take one teacher step to $$t_n$$, and require the student to output the same value at both points. The term at the earlier time uses the target network: it is closer to the boundary condition and more accurate, so it serves as the target. The stop-gradient lets information propagate only from $$t_0$$ outward.
6. There is a trivial solution: $$f_\theta$$ outputs the same value for all inputs (or collapses to a handful of values), self-consistency is satisfied perfectly, and training collapses.
7. The error is zero at the boundary, and each segment adds one local solver error $$O((\Delta t)^{p+1})$$. Summing $$1/\Delta t$$ segments gives $$O((\Delta t)^p)$$, the same as the global error of an $$N$$-step solver.
8. Too small: the teacher's one-step error is large, and the learned endpoint map deviates from the true ODE. Too large: each segment's constraint is weak, the signal must pass through more segments, and training is slow and unstable.
9. Noise the same pair $$(x_0, \epsilon)$$ to two times, using the conditional velocity in place of the teacher's marginal velocity. The conditional velocity has high variance and the two points are not on the same ODE trajectory, so the bias is negligible only when $$\Delta t$$ is very small, and a small $$\Delta t$$ weakens the signal.
10. Removing the EMA of the target network; the pseudo-Huber distance; a curriculum that doubles $$N$$; log-normal time sampling; the $$1/\Delta t$$ weight.
11. Let the teacher follow the CFG-augmented ODE, have the student learn its endpoint map, and feed $$w$$ in as an input; at sampling time one call is enough. Neighboring SD timesteps are too close, so the consistency constraint gives too weak a signal, and skipping $$k$$ steps is equivalent to reducing $$N$$.
12. All the changes learned by distillation live in the low-rank increment of the LoRA, which is like an "acceleration direction" in the parameter space of the base model. Other fine-tuned versions of the same base model differ little from it, so adding this direction still works (this is an empirical observation, not a strict guarantee).

</details>

## 12. Key takeaways

- The probability flow ODE defines a deterministic "noise → data" map. The **consistency function** $$f(x_t, t)$$ maps any point on a trajectory to its endpoint and satisfies the **boundary condition** and **self-consistency**.
- The parameterization $$f_\theta = x - tF_\theta$$ makes the boundary condition hold automatically. $$F_\theta$$ is the average velocity to the endpoint, and when initialized from the teacher the student equals "one Euler step of the teacher".
- **Consistency distillation**: noise to $$t_{n+1}$$, take one teacher step to $$t_n$$, and ask the student to give the same endpoint at both points. The earlier term uses a stop-gradient EMA target network. What is learned is the endpoint map of the teacher's $$N$$-step solver.
- **Consistency training**: noise the same pair $$(x_0, \epsilon)$$ to two times in place of the teacher. The variance is high and the bias vanishes only as $$\Delta t \to 0$$, so it needs the series of tricks in iCT.
- **Sampling**: one step is $$f_\theta(\epsilon, 1)$$. For multiple steps, re-noise and jump again.
- **LCM**: latent space + distilling CFG into the augmented ODE ($$w$$ as an input) + skipping steps. **LCM-LoRA** turns the acceleration into a portable LoRA.
- Later work such as **sCM** (continuous time), CTM and MeanFlow keeps pushing the idea of "learning the overall effect of a segment of the ODE", while methods such as DMD instead match distributions.
- **Pitfalls**: $$t$$ multiplies the network output, not the input; the two times in CT must use the same $$\epsilon$$; the target side needs a stop-gradient; the training loss is tiny and barely decreases, so watch the sampling metrics; converting the LCM paper's $$\omega$$ to this post's $$w$$ requires adding 1.
