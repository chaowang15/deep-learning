---
date: 2026-12-01 16:31:00 -0800
tags: [Diffusion, 3D Generation, 3D]
keywords: >-
  3D generation, text-to-3D, image-to-3D, 3D asset generation, textured mesh, score distillation sampling, SDS, DreamFusion, probability density distillation, U-Net Jacobian, classifier-free guidance, mode seeking, over-saturation, Janus problem, view-dependent prompt, Magic3D, coarse-to-fine, DMTet, variational score distillation, VSD, ProlificDreamer, particle-based variational inference, Wasserstein gradient flow, LoRA, Score Jacobian Chaining, DMD, Zero-1-to-3, Zero123, Zero123++, MVDream, SyncDreamer, Wonder3D, multi-view diffusion, cross-view attention, Plücker ray, feed-forward reconstruction, LRM, Instant3D, InstantMesh, FlexiCubes, LGM, CRM, canonical coordinate map, native 3D latent, vecset, 3DShape2VecSet, CLAY, Hunyuan3D, TripoSG, sparse voxel, TRELLIS, TRELLIS.2, autoregressive mesh, MeshGPT, PBR texture, Objaverse, Objaverse-XL, Chamfer distance, F-score, ULIP, Uni3D.
summary: >-
  Part 1 of the 3D generation series: what it takes to generate a textured 3D asset, why it is harder than images, and the five lines of work. A full derivation of SDS as a reverse-KL gradient, why it needs huge CFG and grows Janus faces, VSD with SDS as its single-point case, multi-view diffusion, feed-forward reconstruction and where it fails, plus a 2D SDS/VSD toy.
layout: note
lang: en
title: "3D generation: from SDS to multi-view reconstruction"
description: "An overview of 3D asset generation, the first post of a series: why text/image-to-3D is harder than images, a taxonomy of five lines of work, a full derivation of score distillation sampling (SDS) as a reverse-KL gradient, CFG, mode seeking, over-saturation and the Janus problem, Magic3D, variational score distillation (VSD) with SDS as its Dirac special case, multi-view diffusion (Zero123, Zero123++, MVDream, SyncDreamer, Wonder3D), feed-forward reconstruction (LRM, InstantMesh, LGM, CRM) and where two-stage pipelines fail, why the field moved to native 3D latents (vecset, sparse voxels), data and metrics, a 2D toy SDS/VSD experiment and a GPU experiment design."
---

<style>
.g3-fig{margin:1.4em 0}
.g3-fig svg{width:100%;height:auto;display:block;max-width:820px;margin:0 auto}
.g3-fig svg text{font-family:-apple-system,"PingFang SC","Helvetica Neue",sans-serif;font-size:12.5px;fill:#202124}
.g3-fig svg .sm{font-size:11px;fill:#667085}
.g3-fig svg .lab{font-size:12.5px;font-weight:600}
.g3-fig svg .acc{font-size:11px;fill:#2f5d8a;font-weight:600}
.g3-fig svg .red{font-size:11px;fill:#b42318}
.g3-fig svg .mono{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:11.5px;fill:#344054}
.g3-fig figcaption{text-align:center;color:#667085;font-size:.9em;margin-top:.4em}
.g3-fig img{max-width:100%;display:block;margin:0 auto}
</style>

# 3D generation: from SDS to multi-view reconstruction

Image generation can now turn a sentence into a convincing picture in a few seconds. 3D generation wants the same thing, except that the output is a **3D asset**: a textured mesh you can drop into a game engine, an AR app or an animation pipeline, that looks right from every angle, can be relit, and ideally can be rigged and animated. This is much harder, and over the past four years the mainstream approach has changed several times. First came methods that use no 3D data at all and "distill" each object out of a 2D diffusion model one at a time (2022–2023). Then came two-stage pipelines that first generate multi-view images and then reconstruct them into 3D (2023–2024). By 2024–2026 the mainstream had become "native 3D latent" generative models trained directly on large 3D datasets.

This is the first post of the 3D generation series. It first draws a map of the whole field, then covers the first two generations of methods in detail: **score distillation sampling** (SDS: use an off-the-shelf text-to-image diffusion model as a "judge" that critiques renders of a 3D object from random viewpoints, and pass the critique back to the object) and its improvement VSD, **multi-view diffusion**, and **feed-forward reconstruction**. None of them is the latest approach any more, but almost everything that came after is an answer to the problems they exposed: why distilled objects have over-saturated colors and grow a second face, and why the geometry of two-stage pipelines is always slightly off. The last part briefly explains why the field moved to native 3D latents and what the rest of the series covers.

## References

This post mainly follows DreamFusion [[1]](#ref-1), ProlificDreamer [[3]](#ref-3), Zero-1-to-3 [[5]](#ref-5) and InstantMesh [[12]](#ref-12). The overview of the other lines of work is based on the survey notes for this series, and every number was checked against the paper or the official repository. Specific sources are cited in the text as [n]; papers mentioned only once are linked directly in the text.

- <a id="ref-1"></a>**[1] Main paper (SDS)**: Ben Poole, Ajay Jain, Jonathan T. Barron, Ben Mildenhall. *DreamFusion: Text-to-3D using 2D Diffusion*. ICLR 2023. [arXiv:2209.14988](https://arxiv.org/abs/2209.14988). Section 3 (the derivation of SDS and its relation to probability density distillation), Section 4 (NeRF, shading, view-dependent prompts) and the CFG ablation in the appendix.
- <a id="ref-2"></a>**[2] Magic3D**: Chen-Hsuan Lin, Jun Gao, Luming Tang et al. *Magic3D: High-Resolution Text-to-3D Content Creation*. CVPR 2023. [arXiv:2211.10440](https://arxiv.org/abs/2211.10440). Two-stage, coarse-to-fine optimization.
- <a id="ref-3"></a>**[3] Main paper (VSD)**: Zhengyi Wang, Cheng Lu, Yikai Wang, Fan Bao, Chongxuan Li, Hang Su, Jun Zhu. *ProlificDreamer: High-Fidelity and Diverse Text-to-3D Generation with Variational Score Distillation*. NeurIPS 2023. [arXiv:2305.16213](https://arxiv.org/abs/2305.16213). Section 3 (treating the 3D parameters as a distribution, the Wasserstein gradient flow, SDS as the single-point case) and the 2D experiment.
- <a id="ref-4"></a>**[4] SJC**: Haochen Wang, Xiaodan Du, Jiahao Li, Raymond A. Yeh, Greg Shakhnarovich. *Score Jacobian Chaining: Lifting Pretrained 2D Diffusion Models for 3D Generation*. CVPR 2023. [arXiv:2212.00774](https://arxiv.org/abs/2212.00774). Concurrent with SDS; it arrives at almost the same update from the chain rule on the score.
- <a id="ref-5"></a>**[5] Zero-1-to-3**: Ruoshi Liu, Rundi Wu, Basile Van Hoorick, Pavel Tokmakov, Sergey Zakharov, Carl Vondrick. *Zero-1-to-3: Zero-shot One Image to 3D Object*. ICCV 2023. [arXiv:2303.11328](https://arxiv.org/abs/2303.11328). A novel-view diffusion model conditioned on the relative camera pose.
- <a id="ref-6"></a>**[6] Zero123++**: Ruoxi Shi et al. *Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model*. 2023. [arXiv:2310.15110](https://arxiv.org/abs/2310.15110), [code](https://github.com/SUDO-AI-3D/zero123plus). Six views tiled into one image and generated together.
- <a id="ref-7"></a>**[7] MVDream**: Yichun Shi, Peng Wang, Jianglong Ye, Mai Long, Kejie Li, Xiao Yang. *MVDream: Multi-view Diffusion for 3D Generation*. ICLR 2024. [arXiv:2308.16512](https://arxiv.org/abs/2308.16512). Cross-view 3D self-attention and multi-view SDS.
- <a id="ref-8"></a>**[8] SyncDreamer**: Yuan Liu, Cheng Lin, Zijiao Zeng et al. *SyncDreamer: Generating Multiview-consistent Images from a Single-view Image*. ICLR 2024. [arXiv:2309.03453](https://arxiv.org/abs/2309.03453).
- <a id="ref-9"></a>**[9] Wonder3D**: Xiaoxiao Long, Yuan-Chen Guo, Cheng Lin et al. *Wonder3D: Single Image to 3D using Cross-Domain Diffusion*. CVPR 2024. [arXiv:2310.15008](https://arxiv.org/abs/2310.15008).
- <a id="ref-10"></a>**[10] LRM**: Yicong Hong, Kai Zhang, Jiuxiang Gu et al. *LRM: Large Reconstruction Model for Single Image to 3D*. ICLR 2024. [arXiv:2311.04400](https://arxiv.org/abs/2311.04400).
- <a id="ref-11"></a>**[11] Instant3D**: Jiahao Li, Hao Tan, Kai Zhang et al. *Instant3D: Fast Text-to-3D with Sparse-View Generation and Large Reconstruction Model*. ICLR 2024. [arXiv:2311.06214](https://arxiv.org/abs/2311.06214).
- <a id="ref-12"></a>**[12] Main paper (two-stage pipeline)**: Jiale Xu, Weihao Cheng, Yiming Gao, Xintao Wang, Shenghua Gao, Ying Shan. *InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models*. 2024. [arXiv:2404.07191](https://arxiv.org/abs/2404.07191), [code](https://github.com/TencentARC/InstantMesh). The GPU experiment in Section 9 uses its open-source implementation.
- <a id="ref-13"></a>**[13] LGM**: Jiaxiang Tang, Zhaoxi Chen, Xiaokang Chen, Tengfei Wang, Gang Zeng, Ziwei Liu. *LGM: Large Multi-View Gaussian Model for High-Resolution 3D Content Creation*. ECCV 2024. [arXiv:2402.05054](https://arxiv.org/abs/2402.05054).
- <a id="ref-14"></a>**[14] CRM**: Zhengyi Wang, Yikai Wang, Yifei Chen et al. *CRM: Single Image to 3D Textured Mesh with Convolutional Reconstruction Model*. ECCV 2024. [arXiv:2403.05034](https://arxiv.org/abs/2403.05034).
- <a id="ref-15"></a>**[15] FlexiCubes**: Tianchang Shen, Jacob Munkberg, Jon Hasselgren et al. *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2308.05371](https://arxiv.org/abs/2308.05371).
- <a id="ref-16"></a>**[16] Objaverse**: Matt Deitke et al. *Objaverse: A Universe of Annotated 3D Objects*. CVPR 2023. [arXiv:2212.08051](https://arxiv.org/abs/2212.08051).
- <a id="ref-17"></a>**[17] Objaverse-XL**: Matt Deitke et al. *Objaverse-XL: A Universe of 10M+ 3D Objects*. NeurIPS 2023 Datasets and Benchmarks. [arXiv:2307.05663](https://arxiv.org/abs/2307.05663).
- <a id="ref-18"></a>**[18] 3DShape2VecSet**: Biao Zhang, Jiapeng Tang, Matthias Nießner, Peter Wonka. *3DShape2VecSet: A 3D Shape Representation for Neural Fields and Generative Diffusion Models*. ACM Transactions on Graphics (SIGGRAPH) 2023. [arXiv:2301.11445](https://arxiv.org/abs/2301.11445).
- <a id="ref-19"></a>**[19] TRELLIS**: Jianfeng Xiang et al. *Structured 3D Latents for Scalable and Versatile 3D Generation*. CVPR 2025. [arXiv:2412.01506](https://arxiv.org/abs/2412.01506).
- <a id="ref-20"></a>**[20] TRELLIS.2**: Jianfeng Xiang et al. *Native and Compact Structured Latents for 3D Generation*. CVPR 2026. [arXiv:2512.14692](https://arxiv.org/abs/2512.14692).
- <a id="ref-21"></a>**[21] threestudio**: Yuan-Chen Guo et al. *threestudio: A unified framework for 3D content generation*. 2023. [github.com/threestudio-project/threestudio](https://github.com/threestudio-project/threestudio). Open-source reimplementations of DreamFusion, Magic3D, ProlificDreamer and other optimization methods.

## 0. Roadmap

| Section | Content | Key points |
|---|---|---|
| [1](#1-background) | Background | What a 3D asset has to satisfy and why it is harder than images; why the naive approaches fail; a 2D model as the judge (the intuition behind SDS); how its problems led to the later lines; a map of the field and the plan of the series |
| [2](#2-notation) | Notation | The renderer $$g(\theta, c)$$, diffusion notation, the two ways of writing CFG |
| [3](#3-line-1-distilling-3d-out-of-a-2d-diffusion-model) | Line 1: distillation by optimization | Deriving SDS; it is the gradient of a reverse KL; a worked example in 1D; large CFG, mode seeking, over-saturation; the Janus problem; Magic3D; how VSD relates to SDS |
| [4](#4-line-2-multi-view-diffusion) | Line 2: multi-view diffusion | Zero123's camera conditioning; tiling and cross-view attention; SyncDreamer's 3D feature volume; Wonder3D's normals; where consistency comes from |
| [5](#5-line-3-feed-forward-reconstruction) | Line 3: feed-forward reconstruction | LRM recap; InstantMesh, LGM, CRM; where the errors of two-stage pipelines come from |
| [6](#6-why-the-field-moved-to-native-3d-latents) | Why the field moved to native 3D latents | The ceiling of two-stage pipelines; vecset and sparse voxels; textures, autoregressive meshes; a comparison of the five lines |
| [7](#7-data-and-evaluation) | Data and evaluation | Objaverse and cleaning; common metrics and their limits |
| [8](#8-implementation-sds-and-vsd-on-a-2d-toy) | Implementation | A minimal 1D version; an analytic diffusion prior, SDS, particle VSD, code checks |
| [9](#9-experiments) | Experiments | CFG and diversity on a 2D toy; design of a GPU image-to-3D experiment (results pending) |
| [10–12](#10-summary) | Summary, self-check, key takeaways | |

### Prerequisites

- **Diffusion models and noise prediction**: forward noising $$x_t = \alpha_t x_0 + \sigma_t\epsilon$$ and training a network to predict the noise $$\hat\epsilon$$, see [the DDPM post, Section 6](/deep-learning/en/ddpm-from-scratch/#6-training). This post uses the continuous-time notation ([the score SDE post, Section 4](/deep-learning/en/score-sde/#4-continuous-time-sdes)).
- **Score and Tweedie's formula**: predicting the noise is equivalent to estimating the score, $$\hat\epsilon = -\sigma_t\nabla_{x_t}\log p_t(x_t)$$, see [the math foundations post, Section 9.4](/deep-learning/en/math-foundation/#94-tweedies-formula-predicting-the-noise-is-equivalent-to-estimating-the-score) and [the score SDE post's "What is the score"](/deep-learning/en/score-sde/). The whole derivation of SDS rests on this relation.
- **CFG**: $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$, where $$w = 1$$ is plain conditional generation, see [the DDPM post, Section 9.2](/deep-learning/en/ddpm-from-scratch/#92-classifier-free-guidance-cfg). When a paper writes $$(1+\omega)\hat\epsilon_c - \omega\hat\epsilon_u$$, convert with $$w = 1 + \omega$$.
- **Forward and reverse KL**: the reverse KL locks onto one mode (mode seeking), see [the math foundations post, Section 6.3](/deep-learning/en/math-foundation/#63-forward-kl-versus-reverse-kl).
- **3D representations and differentiable rendering**: NeRF and volume rendering ([the NeRF post](/deep-learning/nerf/)), 3D Gaussian Splatting ([the 3DGS post](/deep-learning/3dgs/)), triplanes and LRM ([the triplane post, Section 5.6](/deep-learning/triplane/#56-前馈重建和生成里的-triplane)). This post treats all of them as "a differentiable renderer $$g(\theta, c)$$" and does not explain them again.
- **Cameras**: intrinsics, extrinsics and camera poses on a sphere, see [the 3D basics post, Section 5](/deep-learning/3d-basics/#5-相机模型).
- **LoRA**: VSD fits the rendering distribution of the current 3D objects with a LoRA, see [the LoRA post](/deep-learning/lora/).

## 1. Background

This chapter starts from what we want: what a 3D asset has to satisfy, why we cannot simply copy image generation, and where the two most obvious approaches get stuck. It then explains DreamFusion's key idea, the SDS in the title: instead of asking a 2D model to draw the 3D object, use it as a judge. Finally it follows how the problems of that idea led, one after another, to the later lines of work, and puts them together on one map. There are no derivations in this chapter; the formulas come in Section 3.

### 1.1 What kind of 3D asset we want

The input is a text prompt (text-to-3D) or a photo of an object (image-to-3D). The output is a **3D asset that can be used as is**. In game, film and avatar pipelines, "usable" usually means:

- **Geometry**: a closed triangle mesh without floating fragments or self-intersections, which also makes sense from the back and from below;
- **Appearance**: a UV layout and textures, ideally PBR materials (base color, metallic, roughness), with no lighting baked into the textures, so that the asset still looks right under a different environment light;
- **Topology**: a moderate face count and clean edge flow, so that it can be edited, decimated and rigged (see [the 3D animation post](/deep-learning/3d-animation/)).

A NeRF or a cloud of 3D Gaussians that renders well from some angles is still far from this. Its geometry is implicit or a set of discrete points, turning it into a mesh takes an extra step (the topic of post 2 in this series), its appearance has lighting mixed in, and it has no UVs. Part of the work in 3D generation is about "does it look right", and part is about closing the gap between "looks right" and "usable".

### 1.2 Why it is harder than image generation

**Little data, and messy data.** LAION-5B, used to train Stable Diffusion (see [the Stable Diffusion post](/deep-learning/en/stable-diffusion/)), has about 5.85 billion image-text pairs. The largest public 3D dataset, Objaverse, has about 818K objects [[16]](#ref-16), and its extension Objaverse-XL about 10.2 million [[17]](#ref-17): two to three orders of magnitude less. The quality of 3D data is also very uneven: lots of scans, whole scenes, untextured gray models, low-poly toys and duplicates. After cleaning, typically only a few hundred thousand to two million objects are good enough to train a generative model (Section 7.1).

**No single representation.** An image is a pixel grid, but 3D has many representations: meshes (with a variable number of vertices and faces, i.e. an irregular graph), point clouds, voxels, SDFs, NeRFs, 3D Gaussians, triplanes... None of them is regular, compact and directly usable all at once. Neural networks are good at regular tensors, and a mesh is the least regular of all. So every line of work first has to decide which representation to generate in.

**The output has to be usable, so the bar is higher.** An image only needs to look right from one viewpoint. A 3D object has to look right from every viewpoint, its back and interior must not break, and it has to meet the engineering requirements of the previous subsection. Image generation has widely accepted metrics such as FID (see [the evaluation metrics post](/deep-learning/en/metrics/)); 3D generation still does not (Section 7.2).

### 1.3 The naive ideas and why they fall short

With little 3D data and plenty of 2D images, two approaches come to mind first, and each gets stuck in its own place.

**Copy image generation: train a generative model directly on 3D data.** This is the most direct idea, and it is exactly what native 3D latents (Section 6) do after 2024. In 2022, though, it was stuck on the first two problems of the previous subsection. One was data: Objaverse was not released until December 2022 [[16]](#ref-16), and the commonly used ShapeNet had only about 51K objects, organized by category (Section 7.1). A model trained on such data can only generate the categories it has seen, such as chairs and cars, and cannot follow an arbitrary description like "a corgi wearing a top hat". The other was representation: no 3D representation is as regular as a pixel grid and as easy to hand to a network.

**Draw a few views with a text-to-image model, then reconstruct them into 3D.** A text-to-image model has seen billions of images and can draw almost anything, and reconstructing 3D from several photos is a mature technique (that is what NeRF does, see Prerequisites). Chain the two: ask the model for "a corgi, front view", "a corgi, side view" and "a corgi, back view", then hand the images to NeRF. The catch is that reconstruction requires the photos to show the **same** object: every point on the object must appear at consistent positions with consistent colors across photos. A text-to-image model generates each image independently. It does not know where the camera is and does not remember what it drew last time: the front view may show a tan-and-white corgi and the back view a different corgi with another coat and pose, or even another face, because most animal photos online are taken from the front and the model's notion of "back view" is weak to begin with. Feed NeRF a few contradictory photos and all you get is a blurry blob full of floating fragments.

The first approach lacks 3D data; the second lacks consistency between views. DreamFusion looked at the problem from another angle: do not ask the 2D model to "draw", ask it to "judge".

### 1.4 The key idea: a 2D model as the judge

**The criterion.** By 2022 there were text-to-image diffusion models trained on billions of images, but no text–3D data of comparable scale. DreamFusion [[1]](#ref-1) starts from a simple criterion: if a 3D object is "a corgi", then a photo of it from any angle should look like "a corgi" to a text-to-image model. Here consistency across views is guaranteed by the 3D object itself (all photos are of the same object), and the 2D model only has to judge whether each one looks right, which sidesteps the problem of the second approach in the previous subsection. The question becomes: can we use the text-to-image model as a **judge** that looks only at rendered 2D images and tells us how to change the 3D object?

**An analogy.** A sculptor has to model a clay figure from a one-sentence description. Next to them sits a judge who has seen countless photos but cannot see the figure itself, only photos the sculptor takes from random angles. For each photo, the judge circles spots on it: "this should look like that". The sculptor maps the marks on the photo back onto the clay, reshapes it a little, and takes the next photo from another angle. The judge never learns anything or changes their mind; after thousands of rounds, the figure satisfies the judge from every angle. In DreamFusion:

1. The clay is a 3D representation, for example a randomly initialized NeRF with parameters $$\theta$$;
2. Taking a photo is differentiable rendering: pick a random camera and render an image $$x$$;
3. The judge is a frozen text-to-image diffusion model, which gives a direction for "how this image should change to look more like the prompt";
4. Mapping the marks back onto the clay means backpropagating that direction through the differentiable renderer (see [the neural network basics post, Section 4](/deep-learning/en/nn-basics/#4-backpropagation-and-autograd)) into $$\theta$$ and updating the 3D object;
5. Switch to another camera and repeat for tens of thousands of steps.

This procedure is called **SDS**, short for **Score Distillation Sampling**, introduced by Google's DreamFusion in September 2022. It is not a model and not a 3D representation but **a loss (more precisely, a gradient)**: it lets a diffusion model that only generates 2D images provide a "which way to change" signal to any differentiable 3D representation. With it, DreamFusion did text-to-3D for the first time without any 3D training data.

**How the judge gives a direction.** A diffusion model does not output a score for "how much this looks like a corgi". It does exactly one thing: given a noisy image, predict the noise in it. SDS uses exactly that. Add a known noise $$\epsilon$$ to the render $$x$$ to get $$x_t = \alpha_t x + \sigma_t\epsilon$$, and give it to the frozen diffusion model, which predicts the noise $$\hat\epsilon$$. Here $$\alpha_t$$ and $$\sigma_t$$ are two coefficients set by the noise level $$t$$: the larger $$t$$, the larger $$\sigma_t$$ and the noisier the image (see Prerequisites). Predicting the noise is equivalent to guessing the clean image: subtract the predicted noise from $$x_t$$ and divide by $$\alpha_t$$, which gives $$\hat x_0 = (x_t - \sigma_t\hat\epsilon)/\alpha_t$$. Substituting the definition of $$x_t$$ gives

$$
\hat\epsilon - \epsilon = \frac{\alpha_t}{\sigma_t}\,\big(x - \hat x_0\big)
$$

In other words, $$\hat\epsilon - \epsilon$$ is proportional to the difference between "the current render" and "what the model thinks this image should look like". If the render already looks like a corgi, the model's guess is close to it and the difference is near 0; if not, the difference points at what needs to change. These are the judge's circles on the photo. SDS uses this difference as the direction in which the render should change and passes it only through the differentiable renderer back to the 3D parameters $$\theta$$; the diffusion model itself is neither differentiated nor updated. Each step uses a new camera, a new noise level and fresh noise; after tens of thousands of steps the 3D object "passes the judge" from every angle. Writing this as a gradient formula and explaining why the diffusion model need not be differentiated is the job of Sections 3.1–3.3 (the pipeline figure is in Section 3.1).

**The three words in the name.**

- **Score**: the score function (see [the math foundations post, Section 9.1](/deep-learning/en/math-foundation/#91-definition)) $$\nabla_x\log p(x)$$, the direction in which the image's probability density increases fastest. Predicted noise and score differ only by a factor ($$\hat\epsilon = -\sigma_t\nabla_{x_t}\log p_t$$, see Prerequisites), so the direction SDS uses is essentially the score given by the diffusion model.
- **Distillation**: transferring what one model has learned into something else. Usual knowledge distillation trains a small network to imitate a large one; in SDS the "student" is not a network but a 3D object (for example the weights of a NeRF): the 2D model's knowledge of "what a corgi looks like" is poured into the object step by step. DreamFusion calls this probability density distillation (Section 3.3).
- **Sampling**: DreamFusion hoped the optimized 3D object would be like a sample drawn from the diffusion model's distribution, only in 3D. The word is actually inaccurate: Sections 3.3–3.5 show that SDS seeks a mode of the distribution rather than truly sampling from it. That is the root of its over-saturated colors and poor diversity, and it is what VSD sets out to fix.

**How it differs from ordinary diffusion sampling.**

| | Ordinary diffusion sampling (DDPM, DDIM, ...) | SDS |
|---|---|---|
| What is updated | The image (or latent) itself | The 3D parameters $$\theta$$; the image is always their render |
| Each step | Denoise $$x_t$$ to a lower noise level, starting from pure noise and going through all levels | Draw a random noise level and fresh noise; there is no "start from pure noise" |
| Diffusion model | Frozen, forward pass only | Frozen, forward pass only, and no backpropagation through it |
| Result | One image | A 3D object whose renders look like the prompt from every angle |
| Time | Seconds to tens of seconds | Tens of minutes to hours per object |

**Why it is in the title.**

1. **It is where the field started.** It was the first demonstration that 2D image priors alone can generate 3D, and the later work in the distillation line (Magic3D, VSD and others, Section 3) all improves on it.
2. **It is a general tool.** Any differentiably renderable representation (NeRF, mesh, 3D Gaussians) and any 2D diffusion model can be plugged in. It was later used for 3D Gaussian generation, texture refinement and 3D editing, and the same idea was extended to distilling multi-step diffusion models into one-step generators (DMD, at the end of Section 3.8).
3. **The problems it exposed shaped the later lines.** Over-saturation, the multi-faced Janus problem and the long per-object optimization led to VSD, multi-view diffusion and feed-forward reconstruction respectively (Sections 3.5–3.9 and 4–5). Understanding why SDS falls short is what makes each later generation of methods make sense.

### 1.5 Where the idea ran into trouble, and the lines that followed

DreamFusion showed that "a 2D model as the judge" works, but the objects it produced were still far from usable assets. Its problems are best seen in the following order; each one gave rise to a new line of work (the dashed arrows in the map in the next subsection).

**The judge only pushes the object toward the "most typical" look.** The direction the judge gives points toward the image that "looks most like the prompt", not toward "any one of the many possible corgis". So SDS produces objects with overly vivid colors and overly smooth surfaces (over-saturation), and different random seeds give almost the same result. Sections 3.3–3.5 show that this is because SDS seeks a mode of the distribution instead of sampling from it; VSD (Section 3.8), in the same line of work, fixes it by treating the 3D object as a distribution.

**The judge does not know which angle a photo was taken from.** It scores each photo on its own and only asks "does this look like a corgi?". Front-facing photos dominate the training data, so every viewpoint is pushed toward a "front view" and the back grows a face too; this is the Janus problem (Section 3.6). The fix is a judge that understands cameras: fine-tune a 2D diffusion model on renders of 3D data so that it learns "given a camera pose, draw what you would see from there", then go further and draw several views of the same object at once and make them agree. This is **multi-view diffusion** (Section 4). With consistent multi-view images, the naive "draw a few views, then reconstruct" approach of Section 1.3 becomes workable again.

**Every object is optimized from scratch.** The judge gives only a small correction per step, and it takes tens of thousands of steps: DreamFusion needs about 1.5 hours per object [[1]](#ref-1), and the later improvements still take tens of minutes to hours. This led to **feed-forward reconstruction** (Section 5): train a large network that takes a few views and outputs 3D in a single forward pass, in a few seconds. Chaining multi-view diffusion and feed-forward reconstruction gives the two-stage pipeline that was the most popular approach of 2023–2024.

**A few 2D images are still not 3D.** The geometry of a two-stage pipeline is only as good as the consistency of the multi-view images in the middle, and that consistency is a "soft" constraint the 2D model learned from its training data; the back and the details are still guessed independently in each view (Section 5.5). Around 2024, 3D data could be cleaned down to a few hundred thousand to two million usable assets, and the field returned to the first naive approach of Section 1.3: train a generative model directly on 3D data. These are **native 3D latents** (Section 6).

### 1.6 The field at a glance

Grouping the 2022–2026 work by "how it uses priors and which representation it generates in" gives roughly five lines of work (figure below). The first three are covered in this post, the last two in later posts of this series.

<figure class="g3-fig">
<svg viewBox="0 0 820 500" role="img" aria-label="Five lines of work in 3D generation, how they evolved, and two ways of generating geometry and texture: separately or jointly">
  <defs><marker id="g3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <text x="165" y="22" class="sm">Roughly by time, left to right</text>
  <path d="M370 18 L640 18" stroke="#98a2b3" marker-end="url(#g3a)"/>
  <rect x="8" y="44" width="804" height="44" rx="6" fill="#fff4ed" stroke="#f9c9a8"/>
  <text x="18" y="63" class="lab">① Distillation</text><text x="18" y="79" class="sm">2022–2023</text>
  <rect x="165" y="52" width="138" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="234" y="70" text-anchor="middle">DreamFusion (SDS)</text>
  <rect x="323" y="52" width="80" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="363" y="70" text-anchor="middle">Magic3D</text>
  <rect x="423" y="52" width="170" height="28" rx="5" fill="#ffffff" stroke="#c2410c"/><text x="508" y="70" text-anchor="middle">ProlificDreamer (VSD)</text>
  <path d="M303 66 L321 66" stroke="#475467" marker-end="url(#g3a)"/><path d="M403 66 L421 66" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="63" class="sm">No 3D data; slow</text><text x="655" y="79" class="acc">Section 3</text>
  <rect x="8" y="110" width="804" height="44" rx="6" fill="#eef4ff" stroke="#b2ccff"/>
  <text x="18" y="129" class="lab">② Multi-view</text><text x="18" y="145" class="sm">diffusion · 2023–24</text>
  <rect x="165" y="118" width="80" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="205" y="136" text-anchor="middle">Zero123</text>
  <rect x="265" y="118" width="160" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="345" y="136" text-anchor="middle">Zero123++ · MVDream</text>
  <rect x="445" y="118" width="180" height="28" rx="5" fill="#ffffff" stroke="#2f5d8a"/><text x="535" y="136" text-anchor="middle">SyncDreamer · Wonder3D</text>
  <path d="M245 132 L263 132" stroke="#475467" marker-end="url(#g3a)"/><path d="M425 132 L443 132" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="129" class="sm">Fine-tuned 2D diffusion</text><text x="655" y="145" class="acc">Section 4</text>
  <rect x="8" y="176" width="804" height="44" rx="6" fill="#ecfdf3" stroke="#a6e9c5"/>
  <text x="18" y="195" class="lab">③ Feed-forward</text><text x="18" y="211" class="sm">recon. · 2023–24</text>
  <rect x="265" y="184" width="140" height="28" rx="5" fill="#ffffff" stroke="#15803d"/><text x="335" y="202" text-anchor="middle">LRM · Instant3D</text>
  <rect x="425" y="184" width="200" height="28" rx="5" fill="#ffffff" stroke="#15803d"/><text x="525" y="202" text-anchor="middle">InstantMesh · LGM · CRM</text>
  <path d="M405 198 L423 198" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="195" class="sm">Mesh / 3DGS in seconds</text><text x="655" y="211" class="acc">Section 5</text>
  <rect x="8" y="242" width="804" height="76" rx="6" fill="#f4f3ff" stroke="#d9d6fe"/>
  <text x="18" y="261" class="lab">④ Native 3D latents</text><text x="18" y="277" class="sm">2023–2026</text>
  <rect x="165" y="248" width="120" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="225" y="266" text-anchor="middle">3DShape2VecSet</text>
  <rect x="305" y="248" width="60" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="335" y="266" text-anchor="middle">CLAY</text>
  <rect x="385" y="248" width="175" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="472" y="266" text-anchor="middle">Hunyuan3D 2 · TripoSG</text>
  <path d="M285 262 L303 262" stroke="#475467" marker-end="url(#g3a)"/><path d="M365 262 L383 262" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="568" y="266" class="sm">vecset</text>
  <rect x="385" y="284" width="75" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="422" y="302" text-anchor="middle">TRELLIS</text>
  <rect x="480" y="284" width="85" height="28" rx="5" fill="#ffffff" stroke="#6941c6"/><text x="522" y="302" text-anchor="middle">TRELLIS.2</text>
  <path d="M460 298 L478 298" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="573" y="302" class="sm">sparse voxels</text>
  <text x="655" y="261" class="sm">VAE + DiT; mainstream</text><text x="655" y="277" class="acc">Posts 3 and 4</text>
  <rect x="8" y="340" width="804" height="44" rx="6" fill="#fdf2fa" stroke="#fcceee"/>
  <text x="18" y="359" class="lab">⑤ Autoregressive</text><text x="18" y="375" class="sm">mesh · 2020–25</text>
  <rect x="165" y="348" width="72" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="201" y="366" text-anchor="middle">PolyGen</text>
  <rect x="255" y="348" width="78" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="294" y="366" text-anchor="middle">MeshGPT</text>
  <rect x="351" y="348" width="108" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="405" y="366" text-anchor="middle">MeshAnything</text>
  <rect x="477" y="348" width="128" height="28" rx="5" fill="#ffffff" stroke="#c11574"/><text x="541" y="366" text-anchor="middle">BPT · DeepMesh</text>
  <path d="M237 362 L253 362" stroke="#475467" marker-end="url(#g3a)"/><path d="M333 362 L349 362" stroke="#475467" marker-end="url(#g3a)"/><path d="M459 362 L475 362" stroke="#475467" marker-end="url(#g3a)"/>
  <text x="655" y="359" class="sm">Artist-like topology</text><text x="655" y="375" class="acc">Post 6</text>
  <path d="M205 80 L205 116" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="212" y="102" class="sm">prior gets a camera condition</text>
  <path d="M345 146 L345 182" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="352" y="168" class="sm">generated views feed reconstruction</text>
  <path d="M525 212 L525 246" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="532" y="234" class="sm">consistency ceiling → learn 3D directly</text>
  <path d="M420 312 L420 346" stroke="#475467" stroke-dasharray="4 3" marker-end="url(#g3a)"/><text x="427" y="333" class="sm">retopology conditioned on dense-mesh points</text>
  <rect x="8" y="406" width="804" height="64" rx="6" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="18" y="425" class="lab">Texture / PBR</text><text x="18" y="441" class="sm">another dimension</text>
  <rect x="165" y="414" width="235" height="28" rx="5" fill="#ffffff" stroke="#667085"/><text x="282" y="432" text-anchor="middle">Separate: shape, then texture</text>
  <text x="170" y="460" class="sm">CLAY, Hunyuan3D 2.x, Step1X-3D</text>
  <rect x="420" y="414" width="235" height="28" rx="5" fill="#ffffff" stroke="#667085"/><text x="537" y="432" text-anchor="middle">Joint: one 3D space for both</text>
  <text x="425" y="460" class="sm">TRELLIS (one latent), TRELLIS.2 (staged)</text>
  <text x="725" y="432" class="acc">Post 5</text>
  <text x="165" y="492" class="sm">All lines end by extracting a mesh (SDF, Marching Cubes, FlexiCubes...): post 2 of this series.</text>
</svg>
<figcaption>Five lines of work in 3D generation. Lines 1–3 use only (or mainly) priors from 2D images; line 4 trains generative models directly on large 3D datasets and has been the mainstream since 2024; line 5 generates triangle faces token by token and is now mainly used to rebuild the topology of line 4's results. Dashed arrows show how the problems of one line led to the next. The bottom row is another dimension: generating geometry and texture separately, or jointly in one 3D representation.</figcaption>
</figure>

What each line of work does:

1. **Distillation by optimization** (Section 3): the "2D model as the judge" approach of Section 1.4. Randomly initialize a NeRF for one object, render it from a random viewpoint, let the diffusion model say "how this render should change to look more like what the prompt describes", and backpropagate that direction into the NeRF parameters. Representative work: SDS from DreamFusion [[1]](#ref-1), the coarse-to-fine Magic3D [[2]](#ref-2) and VSD, which treats the 3D parameters as a distribution [[3]](#ref-3). Each object is optimized from scratch for tens of minutes to hours.
2. **Multi-view diffusion** (Section 4): fine-tune a 2D diffusion model on Objaverse renders so it learns "given an image and a camera pose, draw what you would see from there" (Zero123 [[5]](#ref-5)), then go further and generate several views of the same object at once and make them agree (Zero123++, MVDream, SyncDreamer, Wonder3D).
3. **Feed-forward reconstruction** (Section 5): train a large network that takes one or a few images and outputs a 3D representation in a single forward pass (LRM [[10]](#ref-10)). Chained after line 2, this is the most popular pipeline of 2023–2024: first generate a few views with a multi-view diffusion model, then get a mesh or 3D Gaussians from a reconstruction network in a few seconds (Instant3D, InstantMesh, LGM, CRM).
4. **Native 3D latents** (introduced in Section 6, covered in detail in posts 3 and 4 of this series): once the data has been cleaned down to hundreds of thousands or millions of usable assets, train directly on 3D data. First compress shapes into a latent with a VAE (see [the VAE post, Section 4](/deep-learning/en/generative-models-1-vae/#4-the-vae-derivation)), then train a DiT on the latent (diffusion or flow matching, see [the DiT post, Section 2](/deep-learning/en/dit/#2-overall-structure-and-forward-pass)). Depending on the shape of the latent, it splits into vecset (a set of vectors without coordinates) and sparse voxels.
5. **Autoregressive meshes** (post 6 of this series): write the vertices and faces of a mesh as a token sequence and generate them one by one with a GPT-style model, which gives low face counts and clean, artist-like edge flow. Today it is mostly used as a "retopologizer" that rebuilds the topology of the dense meshes produced by line 4.

The relation between texture and geometry is another dimension: you can generate an untextured model first and texture it afterwards (texturing is itself a generation problem, usually solved with geometry-conditioned multi-view diffusion), or generate geometry and appearance together in one 3D representation.

### 1.7 How the series and this post are organized

| Post | Topic | Main content |
|---|---|---|
| Post 1 (this post) | Overview: from SDS to multi-view reconstruction | Taxonomy; SDS, VSD; multi-view diffusion; feed-forward reconstruction; data and evaluation |
| Post 2 | From fields to meshes | SDFs and watertight conversion; Marching Cubes, Dual Contouring, FlexiCubes; surface extraction on sparse voxels |
| Post 3 | The vecset line | 3DShape2VecSet, CLAY, Hunyuan3D, TripoSG and others |
| Post 4 | The sparse voxel line | TRELLIS, TRELLIS.2 and related work |
| Post 5 | Textures and PBR materials | Projection and inpainting, multi-view synchronization, UV-space generation, geometry-conditioned multi-view texturing, native 3D materials |
| Post 6 | Artist-style meshes and usable assets | Autoregressive meshes, parts, UVs, rigging |

The later posts are not written yet, so this post refers to them only as "post N of this series".

**After this chapter you should know:** what kind of asset 3D generation has to produce and why it is harder than image generation; that SDS uses a frozen 2D diffusion model as a judge for a 3D object, that the judge's correction is $$\hat\epsilon - \epsilon$$, and that it flows back to the 3D parameters only through the renderer; and that the three problems of SDS (over-saturation, Janus, slowness) led to VSD, multi-view diffusion and feed-forward reconstruction respectively, while the consistency ceiling of two-stage pipelines led to native 3D latents. The rest of the post follows this order: Section 2 fixes the notation; Section 3 derives SDS, works through it by hand in 1D, then covers its problems, Magic3D and VSD; Sections 4 and 5 cover multi-view diffusion, feed-forward reconstruction and the errors of two-stage pipelines; Section 6 explains why the field moved to native 3D latents; Section 7 covers data and evaluation; Sections 8 and 9 are the implementation and experiments on a 2D toy.

## 2. Notation

| Symbol | Meaning | Code variable | Shape |
|---|---|---|---|
| $$\theta$$ | Parameters of the 3D representation (NeRF weights, mesh vertices and textures, attributes of 3D Gaussians; in the 2D toy just a point) | `theta` | `(N, 2)` (toy) |
| $$c$$ | Camera pose (sampled at random when rendering) | — | |
| $$x = g(\theta, c)$$ | The image from the differentiable renderer | `theta` (in the toy $$g$$ is the identity) | `(N, 2)` |
| $$y$$ | Condition: a text prompt or an input image | — | |
| $$t \in [0, 1]$$; $$\alpha_t, \sigma_t$$ | Diffusion time ($$t = 0$$ is data); signal and noise coefficients, $$\alpha_t^2 + \sigma_t^2 = 1$$ | `t`; `a`, `s` | `(N,)` |
| $$x_t = \alpha_t x + \sigma_t\epsilon$$ | The noised render | `x_t` | `(N, 2)` |
| $$\hat\epsilon_\phi(x_t; y, t)$$ | Noise predicted by the frozen pretrained diffusion model (CFG included) | `eps_hat`, `e_pre` | `(N, 2)` |
| $$w$$ | CFG scale, site convention $$\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u)$$ | `w_cfg` | |
| $$\omega(t)$$ | Weight of each time step | — | |
| $$\mu(\theta \mid y)$$ | The distribution of 3D parameters in VSD, represented by $$n$$ particles $$\theta^{(i)}$$ | `theta` | `(n, 2)` |
| $$q_t(x_t \mid c, y)$$ | Distribution of noised renders when $$\theta \sim \mu$$ | — | |
| $$\hat\epsilon_\psi(x_t; y, t, c)$$ | Noise prediction fitted to $$q_t$$ (a LoRA in VSD; computed exactly from the particles in the toy) | `eps_particles`, `e_ref` | `(N, 2)` |

A few notes:

- **Mapping to the papers' notation.** DreamFusion writes the pretrained model as $$\hat\epsilon_\phi$$ and the time weight as $$w(t)$$; ProlificDreamer writes the pretrained model as $$\epsilon_{\text{pretrain}}$$ and the LoRA as $$\epsilon_\phi$$. This post always uses $$\hat\epsilon_\phi$$ for the pretrained model and $$\hat\epsilon_\psi$$ for the LoRA, writes the time weight as $$\omega(t)$$, and keeps $$w$$ for CFG.
- **Converting CFG.** DreamFusion writes $$(1+\omega)\hat\epsilon_c - \omega\hat\epsilon_u$$ with $$\omega = 100$$, which is $$w = 101$$ in the site convention; ProlificDreamer's 7.5 uses the Stable Diffusion convention, which is the site's $$w = 7.5$$. All specific values in this post are converted to the site convention; the off-by-one does not change any conclusion.
- **Time.** The papers use discrete time steps; this post follows the site's continuous convention $$t \in [0, 1]$$, and the toy experiment uses a cosine noise schedule (see [the DDPM-from-scratch post, Section 3](/deep-learning/en/ddpm-from-scratch/#3-noise-schedule)) $$\alpha_t = \cos(\pi t/2)$$, $$\sigma_t = \sin(\pi t/2)$$.

## 3. Line 1: distilling 3D out of a 2D diffusion model

### 3.1 The setup

DreamFusion [[1]](#ref-1) tackles text-to-3D with no 3D data at all; all it has is a text-to-image diffusion model trained on billions of images (the $$64 \times 64$$ base model of Imagen). Section 1.4 described the idea with the sculptor-and-judge analogy; here it becomes a concrete optimization problem:

- the 3D object is a NeRF with parameters $$\theta$$, together with a differentiable renderer $$x = g(\theta, c)$$ that renders an image from camera $$c$$;
- at each step, pick a random camera (on a sphere around the object), render an image, hand it to the **frozen** diffusion model to "judge", get a direction "this is how the image should change", and backpropagate it to $$\theta$$;
- repeat for tens of thousands of steps until renders from every angle satisfy the diffusion model.

The diffusion model never changes; only the 3D object does. This is completely different from training a generative model: **every object is optimized separately**. DreamFusion runs 15,000 steps on 4 TPUv4 chips, about 1.5 hours per object [[1]](#ref-1). The one open question is how to compute the "judgment".

<figure class="g3-fig">
<svg viewBox="0 0 820 230" role="img" aria-label="The SDS loop: render, add noise, the frozen diffusion model predicts the noise, and the gradient returns to the 3D parameters only through the renderer">
  <defs><marker id="g3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker>
  <marker id="g3r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b42318"/></marker></defs>
  <rect x="10" y="70" width="150" height="56" rx="6" fill="#f4f3ff" stroke="#6941c6"/>
  <text x="85" y="94" text-anchor="middle">3D parameters θ</text><text x="85" y="112" text-anchor="middle" class="sm">NeRF / mesh / Gaussians</text>
  <rect x="190" y="70" width="140" height="56" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="260" y="94" text-anchor="middle">Renderer</text><text x="260" y="112" text-anchor="middle" class="mono">x = g(θ, c)</text>
  <text x="260" y="30" text-anchor="middle" class="sm">random camera c</text><path d="M260 36 L260 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="360" y="70" width="150" height="56" rx="6" fill="#f2f4f7" stroke="#344054"/>
  <text x="435" y="94" text-anchor="middle">Add noise</text><text x="435" y="112" text-anchor="middle" class="mono">x_t = α_t x + σ_t ε</text>
  <text x="435" y="30" text-anchor="middle" class="sm">random t, ε</text><path d="M435 36 L435 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="540" y="70" width="170" height="56" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="625" y="94" text-anchor="middle">Frozen diffusion model</text><text x="625" y="112" text-anchor="middle" class="mono">ε̂_φ(x_t; y, t), with CFG</text>
  <text x="625" y="30" text-anchor="middle" class="sm">prompt y</text><path d="M625 36 L625 66" stroke="#475467" marker-end="url(#g3b)"/>
  <rect x="735" y="70" width="75" height="56" rx="6" fill="#fffbeb" stroke="#f79009"/>
  <text x="772" y="102" text-anchor="middle" class="mono">ε̂ − ε</text>
  <path d="M160 98 L186 98" stroke="#475467" marker-end="url(#g3b)"/><path d="M330 98 L356 98" stroke="#475467" marker-end="url(#g3b)"/>
  <path d="M510 98 L536 98" stroke="#475467" marker-end="url(#g3b)"/><path d="M710 98 L731 98" stroke="#475467" marker-end="url(#g3b)"/>
  <path d="M772 126 L772 180 L85 180 L85 130" stroke="#b42318" fill="none" stroke-dasharray="5 3" marker-end="url(#g3r)"/>
  <text x="430" y="198" text-anchor="middle" class="red">gradient ω(t)(ε̂ − ε) ∂x/∂θ: only through the renderer, never through the diffusion model</text>
  <text x="625" y="150" text-anchor="middle" class="sm">drop ∂ε̂/∂x_t (U-Net Jacobian)</text>
  <path d="M560 158 L690 142" stroke="#b42318"/>
</svg>
<figcaption>One SDS iteration. Render an image and add noise; the frozen diffusion model predicts the noise. The predicted noise minus the noise that was actually added is the direction in which the image should change (red dashed line). It flows back to the 3D parameters only through the renderer's Jacobian, with no backpropagation through the diffusion U-Net.</figcaption>
</figure>

### 3.2 Deriving SDS

The most direct idea: a diffusion model is trained to minimize "the error in predicting the noise", so treat the render as training data and minimize the same loss with respect to the 3D parameters:

<span id="eq-1"></span>

$$
\mathcal L_{\text{diff}}(\theta) = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big\Vert \hat\epsilon_\phi(\alpha_t\,g(\theta, c) + \sigma_t\epsilon;\ y, t) - \epsilon \big\Vert^2\Big]
\tag{1}
$$

Differentiate with respect to $$\theta$$ by the chain rule (the constant 2 goes into $$\omega(t)$$); the derivative of $$x_t$$ with respect to $$x$$ is $$\alpha_t$$:

<span id="eq-2"></span>

$$
\nabla_\theta\mathcal L_{\text{diff}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\underbrace{\big(\hat\epsilon_\phi(x_t; y, t) - \epsilon\big)}_{\text{noise residual}}\,\underbrace{\frac{\partial\hat\epsilon_\phi(x_t; y, t)}{\partial x_t}}_{\text{U-Net Jacobian}}\,\alpha_t\,\underbrace{\frac{\partial x}{\partial\theta}}_{\text{renderer Jacobian}}\Big]
\tag{2}
$$

The middle factor is the Jacobian (see [the math foundations post, Section 5](/deep-learning/en/math-foundation/#5-change-of-variables-and-the-jacobian)) of the diffusion model's output with respect to its input. DreamFusion found two problems with it [[1]](#ref-1): it requires backpropagating through the whole U-Net (see [the neural network basics post, Section 11.2](/deep-learning/en/nn-basics/#112-u-net)), which is expensive; and it is poorly conditioned at small noise levels (it approximates the scaled Hessian of the marginal density). Dropping it actually gives an effective gradient. Remove it, fold $$\alpha_t$$ into $$\omega(t)$$, and you get the gradient of **score distillation sampling** (SDS):

<span id="eq-3"></span>

$$
\nabla_\theta\mathcal L_{\text{SDS}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big(\hat\epsilon_\phi(x_t; y, t) - \epsilon\big)\,\frac{\partial x}{\partial\theta}\Big],\qquad x_t = \alpha_t\,g(\theta, c) + \sigma_t\epsilon
\tag{3}
$$

In code, $$\hat\epsilon_\phi - \epsilon$$ is computed under `no_grad`, treated as a constant "gradient in image space" and multiplied onto the render before backpropagation: `loss = (stopgrad(eps_hat - eps) * x).sum()`. The diffusion model only runs forward. It acts like a frozen critic that tells you directly how each pixel of the image should change. DreamFusion uses $$\omega(t) = \sigma_t^2$$ and found that uniform weighting works about as well; time is sampled from $$t \sim \mathcal U(0.02, 0.98)$$, avoiding the numerically unstable ends [[1]](#ref-1).

Why subtract $$\epsilon$$ from $$\hat\epsilon_\phi$$? $$\epsilon$$ does not depend on $$\theta$$ and has zero mean, so $$\mathbb E[\epsilon\,\partial x/\partial\theta] = 0$$ and subtracting it does not change the expected direction. But $$\hat\epsilon_\phi$$ is highly correlated with $$\epsilon$$ (the model is trying to predict it), so subtracting it cuts the variance a lot. DreamFusion explains it as a control variate [[1]](#ref-1): $$\hat\epsilon_\phi$$ alone is a signal that "contains structure but has very high variance"; after subtracting the injected noise, what is left is "the structure the model wants to add".

### 3.3 What SDS optimizes: a reverse KL

Dropping the U-Net Jacobian sounds like a crude approximation, but it is not: Eq. (3) is the **exact** gradient of a KL divergence (see [the math foundations post, Section 6.2](/deep-learning/en/math-foundation/#62-kl-divergence)). Let $$q(x_t \mid x) = \mathcal N(\alpha_t x, \sigma_t^2 I)$$ be the distribution of the noised render $$x$$, and let $$p_\phi(x_t; y, t)$$ be the distribution the diffusion model represents at time $$t$$. DreamFusion shows that [[1]](#ref-1)

<span id="eq-4"></span>

$$
\nabla_\theta\mathcal L_{\text{SDS}} = \nabla_\theta\,\mathbb E_{t, c}\Big[\omega(t)\,\frac{\sigma_t}{\alpha_t}\,\mathrm{KL}\big(q(x_t \mid x = g(\theta, c))\,\Vert\,p_\phi(x_t; y, t)\big)\Big]
\tag{4}
$$

The derivation takes three steps. Write the KL as $$\mathbb E_{x_t \sim q}[\log q(x_t \mid x) - \log p_\phi(x_t)]$$ and reparameterize $$x_t = \alpha_t x + \sigma_t\epsilon$$ (see [the math foundations post, Section 4.3](/deep-learning/en/math-foundation/#43-reparameterization)):

1. **The first term does not depend on $$\theta$$.** $$\log q(\alpha_t x + \sigma_t\epsilon \mid x) = -\Vert\epsilon\Vert^2/2 + \text{const}$$: shifting a Gaussian does not change its entropy, wherever $$x$$ is.
2. **The second term needs only the score itself.** $$\nabla_\theta[-\log p_\phi(x_t)] = -\nabla_{x_t}\log p_\phi(x_t)\cdot\alpha_t\,\partial x/\partial\theta$$. By Tweedie's formula $$\nabla_{x_t}\log p_\phi = -\hat\epsilon_\phi/\sigma_t$$, this equals $$(\alpha_t/\sigma_t)\,\hat\epsilon_\phi\,\partial x/\partial\theta$$. Only the first derivative of $$\log p$$ appears, which is the network output; **the derivative of the network output with respect to its input is never needed**.
3. **Subtracting $$\epsilon$$ does not change the expectation** (previous subsection); multiplying by $$\omega(t)\sigma_t/\alpha_t$$ gives Eq. (3).

So the real reason for dropping the U-Net Jacobian is that Eq. (1) was never what we wanted to optimize. It measures "how well the network predicts the noise on this image"; minimizing it over $$\theta$$ looks for images on which the network predicts well, not images with high probability. Eq. (4) is "make the render likely under the diffusion model". DreamFusion calls this **probability density distillation**: the density represented by the diffusion model is "distilled" into a parametric image generator $$g(\theta, \cdot)$$. The concurrent SJC [[4]](#ref-4) reached almost the same update from another direction: view the score as $$\nabla_x\log p$$ and multiply by the renderer's Jacobian via the chain rule to get the "score" of the 3D parameters (score Jacobian chaining).

Eq. (4) also explains how SDS behaves. The expectation of the KL is taken under $$q$$, so this is a **reverse KL** (see [the math foundations post, Section 6.3](/deep-learning/en/math-foundation/#63-forward-kl-versus-reverse-kl)). Moreover, $$q$$ is a Gaussian centered at $$\alpha_t x$$ with a **fixed** width $$\sigma_t$$; only its center can move. Minimizing the KL is the same as maximizing $$\mathbb E_{q}[\log p_\phi(x_t)]$$: it pushes the render to a local maximum of a "smoothed log density". Compare with [Langevin dynamics](/deep-learning/en/math-foundation/#92-langevin-sampling-sampling-with-only-the-score): each step also follows the score, but adds random noise, so it ends up with **samples**. SDS has no such term, so it ends up at **peaks**. The next subsection checks this by hand in 1D ($$\theta$$ always converges to 2); it is also the root of the problems that follow.

### 3.4 Worked example: one SDS step in 1D

Here is one update of Eq. (3), and its expectation, computed by hand in 1D. Let the "data distribution" be a Gaussian $$p_0 = \mathcal N(2, 0.5^2)$$ and assume the diffusion model is exact. The "3D parameter" to optimize is a single number $$\theta$$, and the "renderer" is the identity $$x = g(\theta) = \theta$$. Currently $$\theta = 0$$.

1. **Sample a time and noise**: take a $$t$$ with $$\alpha_t = 0.8,\ \sigma_t = 0.6$$ (so $$\alpha_t^2 + \sigma_t^2 = 1$$) and noise $$\epsilon = 0.5$$.
2. **Add noise**: $$x_t = \alpha_t\theta + \sigma_t\epsilon = 0 + 0.3 = 0.3$$.
3. **What the diffusion model predicts**: the noisy distribution is $$p_t = \mathcal N(\alpha_t \cdot 2,\ \alpha_t^2 \cdot 0.25 + \sigma_t^2) = \mathcal N(1.6, 0.52)$$, its score is $$-(0.3 - 1.6)/0.52 = 2.5$$, so the predicted noise is $$\hat\epsilon = -\sigma_t \times 2.5 = -1.5$$.
4. **SDS gradient**: $$\alpha_t(\hat\epsilon - \epsilon) = 0.8 \times (-1.5 - 0.5) = -1.6$$. Gradient descent increases $$\theta$$; with learning rate 0.1 one step takes it to $$0.16$$, toward the data mean 2.
5. **Expectation over the noise**: $$\hat\epsilon$$ is linear in $$x_t$$, so $$\mathbb E_\epsilon[\hat\epsilon] = \sigma_t\alpha_t(\theta - 2)/0.52 = -1.846$$, while $$\mathbb E[\epsilon] = 0$$. The expected gradient is $$0.8 \times (-1.846) = -1.477$$, proportional to $$\theta - 2$$. This holds for every $$t$$, so the fixed point of SDS is $$\theta = 2$$.

The last step is the key: **SDS pushes $$\theta$$ to the peak of the distribution instead of drawing a sample from it**. The data has a standard deviation of 0.5, but wherever you start and however long you run, SDS returns the same point, 2. With a multimodal distribution it lands on one of the modes; this is the mode seeking of Section 3.5.

### 3.5 Why it needs large CFG: mode seeking and over-saturation

DreamFusion uses CFG $$w = 101$$ (the paper's $$\omega = 100$$), an order of magnitude more than the 5–10 common in image sampling. Its appendix ablation shows that with small CFG the results are over-smoothed and blurry [[1]](#ref-1). Why?

**Small CFG: pulled toward the "average image".** The image distribution $$p(x \mid y)$$ for a prompt is extremely broad: "a dog" can be any breed, pose or background. At each time step $$t$$, SDS looks for the peak of a smoothed density, and the larger $$t$$, the stronger the smoothing: at high noise, $$p_t$$ has essentially one peak, located near the average of all images. Averaged over all $$t$$, the gradients from large $$t$$ keep pulling the render toward the "average image", which is blurry. A 3D object also has to satisfy all viewpoints at once, and different viewpoints and noise draws point toward different samples, so the average is even blurrier. In the minimal 1D example of Section 8.1, both points were pulled slightly toward the middle; this is that effect, and the 2D experiment in Section 9.2 quantifies it.

**Large CFG: pushed outside the data.** Split CFG apart ($$\hat\epsilon = -\sigma_t\nabla\log p_t$$, and by Bayes' rule $$\log p_t(x \mid y) - \log p_t(x) = \log p_t(y \mid x) + \text{const}$$):

<span id="eq-5"></span>

$$
\hat\epsilon_u + w(\hat\epsilon_c - \hat\epsilon_u) = -\sigma_t\Big[\nabla_{x_t}\log p_t(x_t \mid y) + (w - 1)\,\nabla_{x_t}\log p_t(y \mid x_t)\Big]
\tag{5}
$$

The second term is the gradient of an implicit classifier: "how to change this image so that it more certainly belongs to $$y$$". With large $$w$$ it dominates the update, which amounts to looking for the peak of a much sharper distribution $$p(x \mid y)\,p(y \mid x)^{w-1}$$. The upside is that this distribution has nearly a single peak, so the gradients from different viewpoints and noise draws finally agree and the object becomes sharp. The downside is that this peak usually lies outside the range of real images: the images the classifier is most sure about are the most saturated, highest-contrast, most "cartoonish" ones. That is why SDS results are generally **over-saturated** with overly smooth surfaces, and diversity is lost along the way (different random seeds give nearly the same object) [[1]](#ref-1)[[3]](#ref-3).

So SDS is bad at both ends: blurry with small CFG, over-saturated with large CFG [[3]](#ref-3). The root cause is that it looks for peaks instead of sampling. VSD in Section 3.8 starts exactly from here.

### 3.6 The Janus problem

Animals and characters generated by SDS often show a face from the back as well, sometimes three or four faces. This is the **Janus problem** (the multi-face problem), named after Janus, the Roman god with one face looking forward and one looking back. MVDream lists it, together with "content drift" (different viewpoints gradually turning into different things), as the two typical problems of using 2D priors for 3D [[7]](#ref-7).

<figure class="g3-fig">
<svg viewBox="0 0 780 230" role="img" aria-label="The Janus problem: a 2D prior scores each view separately, every view is pushed toward a frontal photo, and the back grows a face too">
  <circle cx="150" cy="118" r="46" fill="#fde7e7" stroke="#d1495b"/>
  <text x="150" y="122" text-anchor="middle" class="sm">top view</text>
  <g fill="#eef4ff" stroke="#2f5d8a">
    <path d="M150 20 L140 38 L160 38 Z"/><path d="M150 216 L140 198 L160 198 Z"/>
    <path d="M48 118 L66 108 L66 128 Z"/><path d="M252 118 L234 108 L234 128 Z"/>
  </g>
  <text x="150" y="14" text-anchor="middle" class="sm">front</text><text x="150" y="228" text-anchor="middle" class="sm">back</text>
  <text x="20" y="150" class="sm">side</text><text x="248" y="150" class="sm">side</text>
  <rect x="300" y="38" width="210" height="148" rx="8" fill="#f9fafb" stroke="#d0d5dd"/>
  <text x="405" y="64" text-anchor="middle">A 2D prior judges each view:</text>
  <text x="405" y="88" text-anchor="middle" class="mono">"Does this look like a dog?"</text>
  <text x="405" y="116" text-anchor="middle" class="sm">front views dominate the data,</text>
  <text x="405" y="134" text-anchor="middle" class="sm">so the likeliest view has a face;</text>
  <text x="405" y="152" text-anchor="middle" class="sm">views aren't tied to one object</text>
  <path d="M256 118 L296 118" stroke="#475467"/><path d="M510 118 L556 118" stroke="#475467"/>
  <ellipse cx="660" cy="118" rx="92" ry="52" fill="#fde7e7" stroke="#d1495b"/>
  <circle cx="586" cy="104" r="5" fill="#344054"/><circle cx="586" cy="132" r="5" fill="#344054"/><circle cx="572" cy="118" r="4" fill="#b42318"/>
  <circle cx="734" cy="104" r="5" fill="#344054"/><circle cx="734" cy="132" r="5" fill="#344054"/><circle cx="748" cy="118" r="4" fill="#b42318"/>
  <text x="660" y="122" text-anchor="middle" class="sm">top view: two faces</text>
  <text x="660" y="196" text-anchor="middle" class="red">every view is pushed toward a "front photo"</text>
</svg>
<figcaption>Why the Janus problem happens. Each SDS step renders only one view and hands it to a prior that has only ever seen 2D images. The prior has no idea what the "back" should look like, and front views dominate its training data, so the back is optimized into a face too.</figcaption>
</figure>

There are three layers of causes:

- **The prior is 2D and view-agnostic.** Each SDS step looks at one render and asks "does this look like $$y$$", not "does this look like the back of $$y$$".
- **The data is biased.** The vast majority of animal and character photos online show the front or the front three-quarter view, so "the image that looks most like a dog" is the one with a face. SDS is also mode seeking (Section 3.3), so every view is pushed toward this most typical mode.
- **The 3D representation can "cheat".** A NeRF is flexible enough to paint a face in every direction, unconstrained by 3D common sense such as "a head has one face".

DreamFusion mitigates it with **view-dependent prompts**: based on the elevation and azimuth of the random camera, it appends "overhead view" (elevation above 60°) or a weighted combination of "front view", "side view" and "back view" to the prompt. Its ablation shows that without this you get a dog with several faces and flat geometry [[1]](#ref-1). This only partly helps, because a 2D model's understanding of "back view" is weak to begin with. The real fix is a **3D-aware prior**: a diffusion model conditioned on camera poses and trained on multi-view data (Section 4). For example, MVDream runs SDS with its multi-view model and essentially eliminates the multi-face problem [[7]](#ref-7).

### 3.7 Magic3D: coarse to fine

DreamFusion's quality is limited in two ways: Imagen's base model is only $$64 \times 64$$, and NeRF volume rendering is expensive at high resolution (each pixel needs tens to hundreds of MLP queries along the ray, see [the NeRF post, Section 9.3](/deep-learning/nerf/#93-nerf-的弱点和-3d-gaussian-splatting)). Magic3D [[2]](#ref-2) splits the optimization into two stages:

1. **Coarse stage**: optimize a hash-grid neural field (see [the triplane post, Section 3](/deep-learning/triplane/#3-多分辨率哈希编码instant-ngp)) with a low-resolution diffusion prior (the $$64 \times 64$$ base model of eDiff-I), accelerated with a sparse occupancy structure, to get the rough shape and colors.
2. **Fine stage**: turn the coarse result into a textured mesh (using DMTet, a differentiable tetrahedral grid representation, initialized from the coarse density field) and switch to rasterization. Rasterization is much cheaper than volume rendering, so renders can go up to $$512 \times 512$$ and SDS can use a high-resolution latent diffusion model (Stable Diffusion).

Magic3D takes about 40 minutes per object, twice as fast as the 1.5 hours reported for DreamFusion; in a user study on the 397 prompts released by DreamFusion, 61.7% of raters preferred Magic3D [[2]](#ref-2). The recipe "get a rough shape with a field representation, then convert to a mesh and refine" was reused again and again. The field-to-mesh step (DMTet, FlexiCubes and so on) is the topic of post 2 of this series.

### 3.8 VSD: treating the 3D parameters as a distribution

ProlificDreamer [[3]](#ref-3) starts from "SDS looks for peaks instead of sampling" and asks a different question. Instead of the single best $$\theta$$, it looks for a **distribution** $$\mu(\theta \mid y)$$ such that drawing a 3D object from it, rendering from any camera and adding noise gives an image distribution $$q_t^\mu(x_t \mid c, y)$$ that matches the diffusion model's:

<span id="eq-6"></span>

$$
\min_\mu\ \mathbb E_{t, c}\Big[\omega(t)\,\frac{\sigma_t}{\alpha_t}\,\mathrm{KL}\big(q_t^\mu(x_t \mid c, y)\,\Vert\,p_t(x_t \mid y)\big)\Big]
\tag{6}
$$

This is **variational score distillation** (VSD). Compared with Eq. (4), the only difference is that the left side of the KL changes from "a Gaussian of fixed width" to "the distribution of renders of all possible objects".

**How to optimize a distribution.** Represent $$\mu$$ with $$n$$ particles $$\{\theta^{(i)}\}_{i=1}^n$$ (each particle is one 3D object) and update them along a Wasserstein gradient flow; at convergence the particles are samples of the target distribution [[3]](#ref-3). Each particle is updated with

<span id="eq-7"></span>

$$
\nabla_\theta\mathcal L_{\text{VSD}} = \mathbb E_{t, \epsilon, c}\Big[\omega(t)\,\big(\hat\epsilon_\phi(x_t; y, t) - \hat\epsilon_\psi(x_t; y, t, c)\big)\,\frac{\partial g(\theta, c)}{\partial\theta}\Big]
\tag{7}
$$

Compared with SDS in Eq. (3), the injected noise $$\epsilon$$ is replaced by $$\hat\epsilon_\psi$$: another noise predictor, which estimates the noise of the image distribution $$q_t$$ rendered from **the current particles** (that is, the score of $$q_t$$). No off-the-shelf model provides it. ProlificDreamer attaches a LoRA (see [the LoRA post](/deep-learning/lora/)) to the pretrained model, additionally conditions it on the camera $$c$$, trains it online on the particles' renders, and alternates its updates with the particles':

<span id="eq-8"></span>

$$
\min_\psi\ \sum_{i=1}^n \mathbb E_{t, \epsilon, c}\Big\Vert \hat\epsilon_\psi\big(\alpha_t\,g(\theta^{(i)}, c) + \sigma_t\epsilon;\ y, t, c\big) - \epsilon \Big\Vert^2
\tag{8}
$$

Intuitively, $$\hat\epsilon_\phi - \hat\epsilon_\psi$$ is the difference, at this point, between "the image distribution the diffusion model believes in" and "the image distribution we currently generate". The former pulls the render toward high-density regions of real images; the latter pushes it away from where the current particles cluster. The second term plays the role of the random noise in Langevin dynamics: it makes the particles spread out and cover the whole distribution instead of all piling onto the peak.

**SDS is the single-point case of VSD.** If $$\mu$$ is a Dirac distribution $$\delta(\theta - \theta^{(1)})$$ (a single particle), then $$q_t(x_t \mid c) = \mathcal N(\alpha_t\,g(\theta^{(1)}, c), \sigma_t^2 I)$$, whose noise prediction is exactly $$\hat\epsilon_\psi = (x_t - \alpha_t\,g(\theta^{(1)}, c))/\sigma_t = \epsilon$$, and Eq. (7) reduces to Eq. (3) [[3]](#ref-3). In other words, SDS replaces the score of the current distribution with the crudest possible estimate, the injected noise: it assumes the current distribution is a single point with no width, so nothing stops it from collapsing onto a peak. The code checks in Section 8.4 verify this to machine precision on the 2D toy.

**In practice.** Because VSD samples instead of seeking peaks, it works with normal CFG ($$w = 7.5$$) instead of values like 100, and both over-saturation and over-smoothing improve noticeably. Even with a single particle ($$n = 1$$), the LoRA's estimate of the score generalizes better than "the injected noise", and the results beat SDS [[3]](#ref-3). The appendix compares, on 100 prompts, the FID between renders and images sampled directly from the diffusion model: 118.92 for SDS (CFG 100) and 107.02 for VSD (one particle, CFG 7.5); in the user study, about 94% of comparisons preferred ProlificDreamer [[3]](#ref-3). ProlificDreamer also lays out a set of design choices: rendering resolution raised to 512, time sampled from $$\mathcal U(0.02, 0.98)$$ and annealed to $$\mathcal U(0.02, 0.5)$$ after 5000 steps, and three optimization stages (NeRF, geometry, texture). The price is speed: several hours per particle on a single A100 [[3]](#ref-3).

**Relation to DMD.** The structure "the score of the real distribution minus the score of the current distribution, used as the gradient of the samples" was later used to distill multi-step diffusion models into one-step generators. DMD trains a generator and replaces VSD's LoRA with an online-trained "fake score" network; the gradients have the same form (see [the real-time video diffusion post, Section 3.2](/deep-learning/fast-video-diffusion/#32-公式) and [Section 4.2](/deep-learning/fast-video-diffusion/#42-同一家族的方法)). VSD optimizes $$n$$ 3D objects; DMD optimizes the parameters of a generator.

### 3.9 The cost of optimization

Distillation by optimization proved that text-to-3D is possible without 3D data, but it has problems it cannot get around:

- **Slow**: every object is optimized from scratch for tens of minutes to hours, nothing like the seconds of image generation;
- **Poor geometry**: the prior only supervises 2D images, so geometry is a by-product of "make all renders look right"; surfaces are often noisy and bumpy, and Janus and content drift are hard to eliminate;
- **Unstable**: results are sensitive to the random seed, the prompt and the hyperparameters; running the same prompt several times can give very different quality.

It also left a lot behind. SDS, as a loss that "uses a 2D model to provide gradients for any differentiable representation", is used for 3D Gaussians (DreamGaussian, see [the 3DGS post, Section 8.6](/deep-learning/3dgs/#86-生成)), texture refinement and all kinds of editing; "coarse to fine" and "field to mesh" became standard recipes; and VSD's distribution matching lived on in DMD. And the need to fix the Janus problem led directly to the next line of work: teaching 2D diffusion models about cameras and multiple views.

## 4. Line 2: multi-view diffusion

The 2D prior of line 1 has no idea where the camera is. The idea of line 2 is straightforward: render lots of images of "the same object from different viewpoints" from 3D data and fine-tune a 2D diffusion model on them so that it learns how the views relate. The 3D data is used only to render training images; the model itself is still a 2D image diffusion model and keeps the appearance prior it learned from billions of images.

### 4.1 Zero123: novel views conditioned on the camera pose

Zero-1-to-3 (usually written Zero123) [[5]](#ref-5) solves novel view synthesis (see [the NeRF post](/deep-learning/nerf/)) from a single image: given an image $$x$$ of an object and a relative camera transform $$(R, T)$$, generate the image $$x_{R,T}$$ seen from the new position.

- **Data**: the 800K+ objects of Objaverse, each rendered from 12 random cameras pointing at the object center. During training, two renders of the same object form an (input image, target image, relative pose) triple [[5]](#ref-5).
- **How the camera goes in**: with the object center as the origin, a camera is described in spherical coordinates (polar angle, azimuth, radius). The relative pose becomes a 4D vector (polar difference, sine and cosine of the azimuth difference, radius difference), which is concatenated with the CLIP (see [the ViT and CLIP post, Section 3](/deep-learning/en/vit-clip/#3-clip)) image embedding of the input (768-dimensional), passed through a $$772 \to 768$$ linear layer, and used as the cross-attention condition [[5]](#ref-5).
- **How the input image goes in**: besides the semantics in the CLIP embedding, the latent of the input image is concatenated channel-wise with the latent being denoised, providing pixel-level detail (the same concatenation conditioning as in [the LDM post, Section 7.2](/deep-learning/en/latent-diffusion/#72-concatenation-spatially-aligned-conditions)).
- **Initialization**: fine-tuned from an image-conditioned Stable Diffusion (Image Variations), with the training resolution reduced to $$256 \times 256$$.

With it, single-image-to-3D can be done with SDS: replace the text-to-image model in DreamFusion with Zero123, and "does this render look like $$y$$" becomes "does this render look like the input object seen from this camera". The Zero123 paper does exactly this (on top of SJC [[4]](#ref-4)). Because the prior knows the camera, the Janus problem is greatly reduced.

But Zero123 generates **one** novel view at a time, and different views are sampled independently. Diffusion models are stochastic, so the invisible parts (such as the back) can be "guessed" differently each time, and several independently generated novel views do not agree with each other. Reconstructing 3D directly from them gives contradictions, which SDS can only "average out" slowly.

### 4.2 Generating several views at once: Zero123++ and MVDream

The most direct way to make several views agree is to **generate all of them at once** and let them see each other during denoising. The two representative works do this in two different ways.

**Zero123++: tile six views into one image** [[6]](#ref-6). Arrange six views around an object into a $$3 \times 2$$ grid and generate it as one large image. Within one image, the U-Net's self-attention (see [the Transformer post, Section 4.4](/deep-learning/en/transformer-study/#44-scaled-dot-product-attention-single-head)) naturally covers every position, so the six views can consult each other at every layer, and the model directly learns the **joint distribution** of the six images. Other key design choices:

- **Fixed cameras**: the six views use fixed absolute elevations and relative azimuths (in the paper, elevations alternate between 30° down and 20° up, with azimuths starting at 30° and increasing by 60°; v1.2, which InstantMesh uses, changed them to 20° and −10° [[12]](#ref-12)). This removes the need to know the elevation of the input image and avoids the "object orientation" ambiguity of absolute poses.
- **Noise schedule** (see [the DDPM post, Section 3](/deep-learning/en/ddpm-from-scratch/#3-noise-schedule)): the authors found that Stable Diffusion's default scaled-linear schedule spends too few steps at high noise, which is exactly where the global structure is decided. Switching to the linear schedule, with SD2's v-prediction (see [the DDPM post, Section 10.1](/deep-learning/en/ddpm-from-scratch/#101-three-prediction-targets)) model as the base, clearly improves global multi-view consistency [[6]](#ref-6).
- **Conditioning on the input image**: a scaled reference attention provides local detail (the input image is also run through the U-Net, and its self-attention K and V are concatenated into the self-attention of the image being generated), and the CLIP image embedding, multiplied by learnable weights, is added to the text tokens to provide global semantics.

**MVDream: "inflate" 2D self-attention into 3D** [[7]](#ref-7). MVDream does text-to-multi-view: it generates 4 views at the same elevation, 90° apart in azimuth (256 resolution, fine-tuned from Stable Diffusion 2.1).

- **Cross-view attention**: the U-Net's existing 2D self-attention is run over all tokens of all views together (the tokens of the $$V$$ views are concatenated into one sequence), reusing the weights of the original 2D layer. The authors compared this with the 1D temporal attention used in video models and with adding a new 3D attention layer; both were worse than simply "inflating" the existing layer.
- **Camera embedding**: each view's camera parameters go through a two-layer MLP and are added to the timestep embedding.
- **Joint training**: with probability 30%, cross-view attention and the camera embedding are switched off and the model is trained as an ordinary text-to-image model on a subset of LAION, to keep its generalization [[7]](#ref-7).

MVDream itself outputs only 4 images; its main use is as the prior for **multi-view SDS**: each step renders 4 views and judges them together, the prior sees how the four views relate, and the Janus problem essentially disappears [[7]](#ref-7).

Tiling and cross-view attention are essentially the same thing: they let tokens from different views meet in attention. The difference is that tiling also "draws" the relative position of each view into the image (which grid cell is which view is fixed), while cross-view attention needs an explicit camera embedding to tell the model which view each token belongs to.

### 4.3 SyncDreamer: synchronizing through a 3D feature volume

Attention only lets views "consult each other"; nothing forces them to agree geometrically. SyncDreamer [[8]](#ref-8) puts an explicit 3D structure into the denoising process:

- it generates 16 views at 30° elevation with evenly spaced azimuths, and the U-Net is initialized from Zero123;
- **at every denoising step**, all 16 noisy views are used to build a spatial feature volume (the features of each view are back-projected into a 3D grid);
- when generating one view, an aligned frustum feature volume is interpolated from this volume within the view's frustum, and the U-Net's intermediate feature maps read from it along the depth dimension through new **depth-wise attention** layers [[8]](#ref-8).

All views thus exchange information through the same 3D volume at every step; the authors call this "synchronized" multi-view diffusion. The 16 generated images are consistent enough to be reconstructed into a mesh with a plain NeRF or NeuS, without SDS [[8]](#ref-8). The cost is that the 3D feature volume has limited resolution and the computation is heavier.

### 4.4 Wonder3D: generating normals as well

Color images constrain geometry rather weakly: a flat region gives almost no information about which way it faces. Wonder3D [[9]](#ref-9) has the diffusion model generate both **color images and normal maps** for six views (front, back, left, right, front-right, front-left):

- **Domain switcher**: the same model generates either normal maps or color images, selected by a conditioning switch;
- **Cross-domain attention**: attention between the normal map and the color image of the same view keeps them aligned; multi-view attention runs across views;
- **Geometry-aware normal fusion**: the six generated normal maps (plus the color images and masks) are used to optimize an implicit surface, from which a mesh is extracted, with robust handling of inaccurate normals [[9]](#ref-9).

It trains at 256 resolution, for about 3 days on 8 A800 GPUs [[9]](#ref-9). Normal maps directly constrain surface orientation, so geometric detail is much better than with color images alone. The idea of "generating one more geometric signal" was later adopted widely (CRM generates coordinate maps, Section 5.4; texturing generates normals and PBR channels, post 5 of this series).

### 4.5 Where cross-view consistency comes from

| Method | Views | Cameras | Consistency mechanism | Output |
|---|---|---|---|---|
| Zero123 [[5]](#ref-5) | 1 at a time | Any relative pose, as a condition | None (views sampled independently) | Novel views; 3D via SDS |
| Zero123++ [[6]](#ref-6) | 6 | Fixed elevations and azimuths | Tiled into one image; self-attention spans all views | 6 images |
| MVDream [[7]](#ref-7) | 4 | Same elevation, orthogonal azimuths | Cross-view 3D self-attention, camera embedding | 4 images; multi-view SDS |
| SyncDreamer [[8]](#ref-8) | 16 | 30° elevation, even azimuths | A 3D feature volume at each step, depth-wise attention | 16 images; NeuS reconstruction |
| Wonder3D [[9]](#ref-9) | 6 | Fixed orthogonal views | Multi-view attention plus color/normal cross-domain attention | 6 color images and normal maps; normal fusion |

Whatever the mechanism, consistency is **learned and soft**: the network learns from training data that "different views of the same object roughly look like this", but no hard constraint guarantees that the generated images come from one 3D object. SyncDreamer's 3D feature volume comes closest to a hard constraint, but its resolution is low and it only feeds attention. In practice, three kinds of inconsistency are common:

- **Invisible parts are guessed separately**: the input image covers only one side of the object; the back and occluded parts are "imagined" by the model, and different views imagine different details;
- **Details do not line up**: small textures, text and thin structures are slightly off in position and shape between neighboring views;
- **The cameras are not quite right**: the model is asked to draw views at fixed poses, but the input image's own elevation and focal length differ from what training assumed, so the generated images deviate from their nominal cameras.

On top of that, these models typically run at only 256–320 resolution, which limits detail. All of these problems are passed unchanged to the reconstruction step (Section 5.5).

## 5. Line 3: feed-forward reconstruction

Multi-view diffusion gives a few reasonably consistent images, which still need to become 3D. One could optimize a NeRF / NeuS per object like SyncDreamer does, but that takes minutes to tens of minutes. Feed-forward reconstruction trains a large network that regresses a 3D representation directly from the images in **one forward pass**, in a few seconds.

### 5.1 LRM recap

LRM [[10]](#ref-10) was covered in detail in [the triplane post, Section 5.6](/deep-learning/triplane/#56-前馈重建和生成里的-triplane): a DINO ViT (see [the ViT and CLIP post, Section 2](/deep-learning/en/vit-clip/#2-vit)) encodes the input image into tokens, and a 16-layer Transformer (see [the Transformer post, Section 4.1](/deep-learning/en/transformer-study/#41-the-transformer-flow-chart)) uses learnable triplane tokens as queries, gathers information from the image tokens through cross-attention, and outputs a triplane NeRF. It is trained with MSE plus LPIPS between rendered and real images; it has about 500M parameters, is trained on about one million objects, and takes about 5 seconds per image. Two extra points matter for this post:

- **It is a regression model.** The back of an object seen in one image has many plausible possibilities, and a regression model learns their "average" (the optimum of MSE is the conditional expectation), so the backs that LRM reconstructs from a single image tend to be blurry. This is exactly what a generative (diffusion) model can fill in.
- **It is the second stage of a two-stage pipeline.** Instant3D [[11]](#ref-11) turned LRM into a sparse-view model: a fine-tuned text-to-image model first generates 4 views in a $$2 \times 2$$ grid, then a reconstruction network outputs a triplane from these 4 images, with camera information injected into the image encoder instead; the whole process takes about 20 seconds (see [the triplane post, Section 5.6](/deep-learning/triplane/#56-前馈重建和生成里的-triplane)). Going from single-image "regress everything" to multi-view "reconstruct what is visible" leaves the reconstruction network much less to guess.

The three works below all follow this "multi-view diffusion + feed-forward reconstruction" two-stage pipeline. They differ in the multi-view model, the network architecture and the 3D representation they output.

### 5.2 InstantMesh: Zero123++ plus FlexiCubes

InstantMesh [[12]](#ref-12) is one of the most widely used open-source implementations of this pipeline; the GPU experiment in Section 9 uses it.

- **Stage one**: Zero123++ generates six views. The authors fine-tuned it to generate **white backgrounds**: the gray background of the original model is inconsistent across views and turns into floaters in the reconstruction, and removing the background with a separate segmentation model does not guarantee consistency across views either [[12]](#ref-12). Each of the six images is $$320 \times 320$$.
- **Stage two**: a sparse-view reconstruction model based on LRM. AdaLN (see [the DiT post, Section 4.3](/deep-learning/en/dit/#43-adaln-letting-the-condition-control-each-layers-normalization)) camera modulation is added to the ViT image encoder so that each view's tokens know their pose (following Instant3D); the Transformer outputs a triplane.
- **A mesh instead of a NeRF**: an SDF is decoded from the triplane, and the mesh is extracted with **FlexiCubes** [[15]](#ref-15). FlexiCubes is a differentiable isosurface extraction method: the extracted mesh can be rasterized directly and its vertex positions receive gradients (details in post 2 of this series). Rasterization uses less memory than volume rendering, so training can use full-resolution images plus depth and normal supervision [[12]](#ref-12).
- **Two-stage training**: first train on the NeRF representation (initialized from the open-source OpenLRM), then switch to the mesh representation with geometric supervision. The training data is a filtered subset of Objaverse, with images, depths and normals rendered from 32 viewpoints per object [[12]](#ref-12).
- **Tolerating inconsistency**: since the images generated by Zero123++ may not match the preset cameras exactly, random noise is added to the camera parameters during training.

The whole image-to-3D process takes about 10 seconds [[12]](#ref-12). It also supports reconstructing from only 4 views, which in some cases reduces multi-view inconsistency (by dropping the one or two least consistent views).

### 5.3 LGM: multi-view to 3D Gaussians

LGM [[13]](#ref-13) switches the output to 3D Gaussians (see [the 3DGS post](/deep-learning/3dgs/)) and the network to a convolutional U-Net:

- **Input**: 4 orthogonal views, generated by MVDream for text input and by ImageDream for image input. Each pixel of each view carries, besides RGB, its Plücker ray coordinates (the ray direction $$d$$ and $$o \times d$$, 6 dimensions), forming a 9-channel input that densely encodes the camera at every pixel [[13]](#ref-13).
- **Network**: an asymmetric U-Net with attention exchanging information between views; each pixel of the output feature maps holds all the parameters of one 3D Gaussian (position, scale, rotation, opacity, color), and the Gaussians from the 4 views together form the whole object, up to 65,536 Gaussians.
- **Training**: render with the 3DGS differentiable rasterizer and compare with real images; training resolution 512, about 4 days on 32 A100 GPUs [[13]](#ref-13).

LGM explicitly designs two data augmentations for the gap between "inputs are true renders during training, but diffusion-generated images at inference": **grid distortion** (random grid warps applied to all input views except the first, to simulate multi-view inconsistency) and **camera jitter** (random rotations of the cameras around the object center, to simulate inaccurate poses) [[13]](#ref-13). This shows that the authors of two-stage pipelines knew very well that inconsistency is the main source of error; all they could do was teach the reconstruction network to "tolerate" it. The whole pipeline takes about 5 seconds with about 10 GB of GPU memory at inference; turning the Gaussians into a mesh is a separate post-processing algorithm.

### 5.4 CRM: orthographic views and a convolutional U-Net

CRM [[14]](#ref-14) starts from an observation: the three planes of a triplane are already spatially aligned with the orthographic views of the object (the XY plane corresponds to the front view, and so on). If so, there is no need for a Transformer to learn "how image tokens correspond to triplane tokens"; a convolutional network can do a pixel-to-pixel mapping:

- **Input**: color images of six orthographic views (front, back, left, right, top, bottom), plus the corresponding **CCMs** (canonical coordinate maps: each pixel stores its 3D coordinate in the object's frame). For a single input image, a multi-view diffusion model extended from ImageDream to 6 views first generates the six views, and another diffusion model conditioned on them generates the CCMs [[14]](#ref-14).
- **Network**: a convolutional U-Net maps these images to an "unrolled" triplane (the three planes laid side by side). Convolutions are efficient and high-capacity for pixel-aligned mappings; the reconstruction network has about 300M parameters.
- **Output**: like InstantMesh, FlexiCubes produces a textured mesh, trained end to end. The whole pipeline takes about 10 seconds [[14]](#ref-14).

CRM's CCMs and Wonder3D's normal maps are the same kind of idea: generate one more geometric signal in 2D so that the reconstruction network has more direct geometric evidence.

### 5.5 Where the errors of two-stage pipelines come from

<figure class="g3-fig">
<svg viewBox="0 0 820 270" role="img" aria-label="The two-stage pipeline: input image, multi-view diffusion, six views, feed-forward reconstruction, mesh, and the errors each step introduces">
  <defs><marker id="g3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475467"/></marker></defs>
  <rect x="10" y="50" width="90" height="70" rx="6" fill="#f2f4f7" stroke="#344054"/><text x="55" y="90" text-anchor="middle">Input image</text>
  <rect x="130" y="50" width="150" height="70" rx="6" fill="#eef4ff" stroke="#2f5d8a"/>
  <text x="205" y="80" text-anchor="middle">Multi-view diffusion</text><text x="205" y="98" text-anchor="middle" class="sm">Zero123++ etc.</text>
  <g stroke="#2f5d8a" fill="#ffffff">
    <rect x="310" y="44" width="36" height="36"/><rect x="350" y="44" width="36" height="36"/><rect x="390" y="44" width="36" height="36"/>
    <rect x="310" y="86" width="36" height="36"/><rect x="390" y="86" width="36" height="36"/>
  </g>
  <rect x="350" y="86" width="36" height="36" fill="#fde7e7" stroke="#b42318" stroke-width="2"/>
  <text x="368" y="140" text-anchor="middle" class="sm">6 views</text>
  <rect x="456" y="50" width="150" height="70" rx="6" fill="#ecfdf3" stroke="#15803d"/>
  <text x="531" y="80" text-anchor="middle">Feed-forward recon.</text><text x="531" y="98" text-anchor="middle" class="sm">LRM-style / U-Net</text>
  <rect x="636" y="50" width="170" height="70" rx="6" fill="#f4f3ff" stroke="#6941c6"/>
  <text x="721" y="80" text-anchor="middle">mesh / 3D Gaussians</text><text x="721" y="98" text-anchor="middle" class="sm">FlexiCubes / splatting</text>
  <path d="M100 85 L126 85" stroke="#475467" marker-end="url(#g3c)"/><path d="M280 85 L306 85" stroke="#475467" marker-end="url(#g3c)"/>
  <path d="M428 85 L452 85" stroke="#475467" marker-end="url(#g3c)"/><path d="M606 85 L632 85" stroke="#475467" marker-end="url(#g3c)"/>
  <text x="55" y="172" text-anchor="middle" class="red">① Camera</text>
  <text x="55" y="188" text-anchor="middle" class="sm">elevation, focal</text><text x="55" y="203" text-anchor="middle" class="sm">length assumed</text>
  <text x="205" y="172" text-anchor="middle" class="red">② Inconsistent views</text>
  <text x="205" y="188" text-anchor="middle" class="sm">backs, occlusions guessed</text><text x="205" y="203" text-anchor="middle" class="sm">details misaligned</text>
  <text x="368" y="172" text-anchor="middle" class="red">③ Resolution</text>
  <text x="368" y="188" text-anchor="middle" class="sm">256–320² per view</text><text x="368" y="203" text-anchor="middle" class="sm">thin parts lost</text>
  <text x="531" y="172" text-anchor="middle" class="red">④ Regression averages</text>
  <text x="531" y="188" text-anchor="middle" class="sm">blur, double surfaces, floaters</text><text x="531" y="203" text-anchor="middle" class="sm">triplane 64², grid 128³</text>
  <text x="721" y="172" text-anchor="middle" class="red">⑤ Baked-in lighting</text>
  <text x="721" y="188" text-anchor="middle" class="sm">shadows, highlights in texture</text><text x="721" y="203" text-anchor="middle" class="sm">cannot be relit</text>
  <text x="410" y="250" text-anchor="middle" class="sm">Red box: a view that contradicts the others (e.g. a differently guessed back); its evidence conflicts with the other views</text>
</svg>
<figcaption>Sources of error in the two-stage pipeline (multi-view diffusion + feed-forward reconstruction). 1–3 come from the first stage, 4 from the reconstruction network, and 5 is about appearance. The reconstruction network can only combine the information already in the multi-view images; it can at best "tolerate" the first stage's inconsistencies, never remove them.</figcaption>
</figure>

Putting the sections above together, the errors of a two-stage pipeline come from roughly five places:

1. **Camera assumptions**: the multi-view model assumes the input image comes from a certain elevation and field of view, and the reconstruction network assumes the generated views sit exactly at the preset cameras. Real photos often violate this, and the object ends up stretched or tilted.
2. **Inconsistency between views** (the biggest one): the three kinds of inconsistency of Section 4.5 look like contradictory evidence to the reconstruction network.
3. **Resolution**: each view has only 256–320 pixels, so thin structures (antennas, fingers, hair) and small textures are already lost at this step.
4. **Reconstruction is regression**: the reconstruction network is trained to "output the 3D that best explains all input views", so contradictory evidence gets averaged into blurry surfaces, double surfaces (two views each believing the surface is at a different depth) or floating fragments. InstantMesh's triplane is only $$64 \times 64$$ and its FlexiCubes grid $$128^3$$, which limits detail further [[12]](#ref-12). The data augmentations of LGM and InstantMesh make the network more robust to inconsistency, but they can only trade off between contradictory pieces of evidence; they cannot conjure up consistent geometry.
5. **Appearance**: the multi-view model generates lit color images, so shadows and highlights are baked straight into the texture and look wrong under a different environment light.

The most fundamental issue is the combination of items 2 and 4: **the ceiling on geometric quality is set by the consistency of the multi-view images**, and that consistency is only a soft constraint learned by a 2D model from training data. The GPU experiment in Section 9.4 is designed to quantify this: for one input image and different random seeds, how much the views differ and which views differ most; and when one view is replaced by the version from another seed, how much the reconstructed geometry changes.

## 6. Why the field moved to native 3D latents

### 6.1 The ceiling of two-stage pipelines

Lines 1 to 3 have one thing in common: the geometry is never supervised directly. Distillation by optimization only looks at renders, multi-view diffusion only generates images, and feed-forward reconstruction, although it renders its training images from 3D data, learns a mapping "from images to 3D", so the final geometry is limited by the few 2D images in the middle. Among the errors of Section 5.5, the biggest one, multi-view inconsistency, is inherent to this design: as long as the intermediate representation is a few separate 2D images, nothing guarantees they come from one 3D object.

Two things changed around 2024. One was data: Objaverse-XL has over ten million objects, and different teams cleaned out a few hundred thousand to two million usable assets, enough to train large models directly on 3D data. The other was methods: latent diffusion (see [the LDM post](/deep-learning/en/latent-diffusion/)), DiT (see [the DiT post](/deep-learning/en/dit/)) and flow matching (see [the flow matching post](/deep-learning/en/flow-matching/)) had already shown on images and video that "compress into a latent, then train a Transformer on the latent" scales with data and parameters. Moving that to 3D gives **native 3D latent generation**:

1. a 3D VAE compresses the shape (and appearance) into a latent, and its decoder recovers an SDF, occupancy or sparse voxels from the latent, from which a mesh is extracted;
2. a DiT conditioned on an image or text is trained on the latent, with a diffusion or rectified flow objective;
3. at inference, a latent is generated from noise and decoded into 3D, followed by texturing if needed.

Geometry is generated directly in 3D, and consistency is guaranteed by the representation itself instead of depending on whether a few 2D images agree. By 2025–2026, essentially all the main open-source and commercial models are of this kind.

### 6.2 Vecset and sparse voxels

Native 3D latents split into two branches by the shape of the latent; they are the topics of posts 3 and 4 of this series.

**Vecset: a set of vectors without coordinates.** 3DShape2VecSet [[18]](#ref-18) picks $$M$$ points from the input point cloud by farthest point sampling as queries and encodes the whole shape into $$M$$ latent vectors through cross-attention (the paper recommends $$M = 512$$ vectors of 32 dimensions). To decode, any point in space is used as a query that cross-attends to this set of latents and outputs the occupancy at that point; Marching Cubes then extracts the mesh. The latent is just a set and the vectors carry no spatial coordinates, so the representation is compact and simple, and the generative model is a Transformer without positional encoding (see [the Transformer post, Section 4.2.2](/deep-learning/en/transformer-study/#422-positional-encoding)). Later, [CLAY](https://arxiv.org/abs/2406.13897) scaled vecset plus DiT to 1.5B parameters trained on 527K objects, and open models such as [Hunyuan3D 2.0](https://arxiv.org/abs/2501.12202) and [TripoSG](https://arxiv.org/abs/2502.06608) followed this line with thousands of tokens. Its limits are that detail is bounded by the number of tokens, and that latents without positions are hard to edit locally.

**Sparse voxels: latents attached to the voxels the surface passes through.** TRELLIS [[19]](#ref-19) keeps only the voxels of a $$64^3$$ grid that the surface passes through (about 20K on average) and attaches an 8-dimensional local latent to each; the same latent can be decoded into 3D Gaussians, a radiance field (see [the NeRF post, Section 2.1](/deep-learning/nerf/#21-输入和输出)) or a mesh. Generation has two steps: a rectified flow model first generates "which voxels are active", then the latents on those voxels. TRELLIS.2 [[20]](#ref-20) switches to the O-Voxel representation, which does not rely on an isosurface field and can handle open surfaces and non-manifold structures; both geometry and PBR materials are generated on sparse voxels, a $$1024^3$$ asset is compressed into about 9,600 tokens, the three stages total about 4B parameters, and on an H100 it generates $$512^3$$, $$1024^3$$ and $$1536^3$$ assets in about 3, 17 and 60 seconds. It was accepted at CVPR 2026 and won the best student paper award. The latents carry spatial positions, so resolution is high and local editing is possible; the price is multi-stage generation.

### 6.3 Textures, autoregressive meshes and usable assets

Beyond geometry there are three more topics, covered by later posts of this series:

- **Textures and PBR** (post 5): one approach keeps them **separate**: generate an untextured model first, then use a geometry-conditioned multi-view diffusion model to generate textures for each view and bake them into UV space (CLAY, Hunyuan3D 2.x, Step1X-3D). It reuses 2D priors and can also texture existing meshes, but it has to deal with delighting, hole filling and seams; the multi-view inconsistency of Section 5.5 shows up here as seams and ghosting. The other approach is **joint**: TRELLIS's latent encodes both geometry and appearance; TRELLIS.2 generates the geometry latent and the material latent in separate stages, but both live in the same sparse voxel space and are aligned, giving PBR materials directly without any view-dependent post-processing.
- **Autoregressive meshes** (post 6): meshes from Marching Cubes often have hundreds of thousands of uniformly sized triangles, with edge flow unrelated to the object's structure, which makes UV unwrapping, rigging and editing awkward. [MeshGPT](https://arxiv.org/abs/2311.15475) and related work write the faces of a mesh as a token sequence and generate them one by one with a GPT-style model, giving meshes with few faces and clean edge flow; today they are mainly used as "retopologizers", conditioned on a point cloud sampled from a dense mesh.
- **Usable assets** (post 6): part decomposition, UV unwrapping, automatic rigging and skinning (see [the 3D animation post](/deep-learning/3d-animation/)). This is where a clear gap remains between "generated" and "ready to animate".

### 6.4 Comparing the five lines

| Line | Typical speed (per object) | Geometry quality | Texture | Needs 3D data? | Open-source examples |
|---|---|---|---|---|---|
| 1. Distillation by optimization | Tens of minutes to hours (DreamFusion about 1.5 hours, Magic3D about 40 minutes, ProlificDreamer several hours per particle) | Poor: noisy, Janus, content drift | From the 2D prior; over-saturated with SDS, better with VSD | No | threestudio [[21]](#ref-21) |
| 2. Multi-view diffusion (+ per-object reconstruction) | Seconds to tens of seconds to generate, plus minutes of reconstruction | Limited by multi-view consistency | Good, straight from the 2D prior | Yes (renders for fine-tuning) | Zero123++, MVDream, SyncDreamer, Wonder3D |
| 3. Feed-forward reconstruction (two-stage) | About 5–10 seconds (LGM about 5 s, InstantMesh and CRM about 10 s) | Medium: weak backs and details, sometimes double surfaces and floaters | Good, but with baked lighting | Yes | InstantMesh, LGM, CRM |
| 4. Native 3D latents | Seconds to a minute (TRELLIS.2 3–60 s on an H100) | Good: generated directly in 3D, resolution up to $$1024^3$$ and beyond | Separate (multi-view texturing) or native 3D PBR | Yes, a lot (hundreds of thousands to two million cleaned assets) | TRELLIS / TRELLIS.2, Hunyuan3D 2.1, TripoSG, Step1X-3D |
| 5. Autoregressive meshes | Grows with the face count, one token at a time | Clean edge flow, but the face count is limited by sequence length and generation occasionally fails outright | Usually not included | Yes (artist-made meshes) | MeshAnything / V2 |

The speeds in the table come from each paper or official description on different hardware, so only the order of magnitude is meaningful. "Geometry quality" is a qualitative summary; evaluation protocols differ widely between papers (Section 7.2).

## 7. Data and evaluation

### 7.1 Data: Objaverse and cleaning

| Dataset | Size | Notes |
|---|---|---|
| ShapeNet | About 51K | The early standard dataset, organized by category, with mediocre textures |
| Objaverse [[16]](#ref-16) | About 818K | User uploads from Sketchfab, CVPR 2023; the main training data of Zero123, LRM and InstantMesh |
| Objaverse-XL [[17]](#ref-17) | About 10.2M | Adds sources such as GitHub and Thingiverse, NeurIPS 2023 Datasets and Benchmarks track |
| ABO, 3D-FUTURE, HSSD and others | A few thousand to about twenty thousand each | Products, furniture and indoor scene assets; fewer but higher quality |

The Objaverse family is large but messy: many scans, whole scenes, point clouds, untextured models, extremely low-poly models and duplicates. So every large-model paper spends space on data cleaning. Common techniques:

- **Scoring renders**: aesthetic scores and VLM classification of renders, to remove scenes, fragments and low-quality assets;
- **Checking textures and geometry**: color histograms to find objects with missing or broken textures, and detection of single-layer faces and non-manifold structures;
- **Watertight conversion**: many methods need closed surfaces to define an SDF, so meshes are first converted to watertight ones (post 2 of this series).

After cleaning, sizes are typically a few hundred thousand to two million. Some teams released their cleaning results, for example TRELLIS's roughly 500K assets (TRELLIS-500K) and Step1X-3D's uid list of about 800K assets. Each object is rendered from many views for training: 12 per object for Zero123, 32 for InstantMesh, and 150 for TRELLIS's feature extraction. Evaluation commonly uses real scans that are not in the training sets, such as Google Scanned Objects (GSO, used by Wonder3D, SyncDreamer and others) and Toys4K (used by the TRELLIS family).

### 7.2 Metrics and their limits

**When a ground-truth 3D object exists** (reconstruction-style evaluation, for example single-image reconstruction on GSO):

- **Chamfer distance**: sample a set of points on the generated surface and on the true surface, take each point's nearest distance to the other set, and average. Lower is better.
- **F-score**: for a distance threshold, the harmonic mean of "how many generated points lie near the true surface" (precision) and "how many true points are covered" (recall). It is the same idea as precision and recall in [the evaluation metrics post, Section 6](/deep-learning/en/metrics/#6-precision-and-recall), applied to point sets.
- **Volume IoU**: intersection over union of the two volumes; requires closed shapes.
- **PSNR, SSIM, LPIPS on novel views**: render unseen viewpoints and compare with ground-truth renders.

**When there is no ground-truth 3D object** (text-to-3D, open-domain image-to-3D):

- **CLIP score**: CLIP similarity between renders and the prompt (or the input image) (see [the evaluation metrics post, Section 7](/deep-learning/en/metrics/#7-conditional-generation-clip-score));
- **FID / KID on renders**: for example, ProlificDreamer compares renders with images sampled directly from the diffusion model;
- **3D CLIP-style metrics**: ULIP-2 and Uni3D sample a 3D object into a colored point cloud and compute its similarity with text or images;
- **User studies**: dozens of people vote on pairwise comparisons, for example Magic3D's 61.7% against DreamFusion (Section 3.7).

The limits of these metrics are plain:

- **Reconstruction from a single image is inherently ambiguous.** The back has many plausible answers, and Chamfer distance accepts only the true one; generating a different but plausible back is penalized, and a blurry "average" back may even score better.
- **Render-based metrics cannot see what cannot be rendered**: interior structure, topology, whether the UVs are sensible, whether lighting is baked into the texture. None of the properties that decide whether an asset is usable appear in the metrics.
- **CLIP- and ULIP-style metrics are too coarse.** They measure "is this roughly the right thing" and are insensitive to geometric detail; several papers (for example the Hunyuan3D 2.5 report) admit that ULIP / Uni3D do not reflect the real gaps between models.
- **Few samples.** 3D evaluation sets usually have only tens to hundreds of objects, and FID is strongly biased at such sample sizes (see [the evaluation metrics post, Section 4.3](/deep-learning/en/metrics/#43-bias-from-the-sample-size)).

So the most reliable practice today is to look at reconstruction metrics, CLIP-style metrics and user studies together, and always to look at the actual renders.

## 8. Implementation: SDS and VSD on a 2D toy

Real SDS needs a text-to-image diffusion model and a NeRF, which this laptop cannot run. But every conclusion of Section 3 depends only on "the score the diffusion model provides" and "the update rule", not on the 3D representation. The ProlificDreamer paper itself has a 2D experiment that sets the renderer to the identity $$g(\theta) = \theta$$ to study the optimization algorithm in isolation [[3]](#ref-3). This post follows the same idea and also makes the diffusion model **exact**: the data is a 2D Gaussian mixture, every noisy $$p_t$$ is still a Gaussian mixture, and the score has a closed form. What remains in the experiment is only the behavior of SDS and VSD themselves. We start with a minimal 1D version in about twenty lines (Section 8.1), then give the full 2D implementation (Sections 8.2–8.4). The full code is in [`code/3dgen/toy2d.py`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/toy2d.py), NumPy only.

### 8.1 A minimal version: SDS in 1D

Here is the hand computation of Section 3.4 in NumPy, with a two-mode distribution $$p(x \mid y) = 0.7\,\mathcal N(-1, 0.3^2) + 0.3\,\mathcal N(2, 0.3^2)$$ and SDS run separately from 11 different starting values:

```python
import numpy as np

mu, pi, s = np.array([-1.0, 2.0]), np.array([0.7, 0.3]), 0.3   # p(x | y): two modes


def eps_hat(x, a, sig):
    # an exact "diffusion model": ε̂ = −σ ∇log p_t(x); each mode of p_t is N(a μ_k, a² s² + σ²)
    var = a[:, None] ** 2 * s ** 2 + sig[:, None] ** 2
    d = x[:, None] - a[:, None] * mu
    logc = np.log(pi) - d ** 2 / (2 * var) - 0.5 * np.log(var)
    r = np.exp(logc - logc.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)                             # posterior prob. of each mode
    return sig * (r * d / var).sum(1)


rng = np.random.default_rng(0)
theta = np.linspace(-2.0, 3.0, 11)          # 11 independent "3D objects", each running SDS
for k in range(3000):
    t = rng.uniform(0.02, 0.98, theta.shape)
    a, sig = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    eps = rng.standard_normal(theta.shape)
    x_t = a * theta + sig * eps                              # render and add noise
    grad = a * (eps_hat(x_t, a, sig) - eps)                  # SDS gradient
    theta -= 0.02 * (0.05 ** (k / 3000)) * grad
print(theta.round(2))
# [-0.89 -0.86 -0.91 -0.91 -0.92 -0.93  1.74  1.77  1.72  1.71  1.74]
```

All 11 starting values collapse onto two points: 6 on the left and 5 on the right, while the true weights are 0.7 and 0.3 and each mode has a width of 0.3. Which mode a run lands in depends only on which "basin" it starts in, not on the weights of the modes. Both points are also pulled slightly toward the middle ($$-0.9$$ instead of $$-1$$, $$1.74$$ instead of $$2$$); as Section 3.5 explained, this comes from the very noisy time steps smoothing the two modes together. The next three subsections extend this to 2D and add CFG and VSD; the experimental results are in [Section 9](#9-experiments), and the code is in [`code/3dgen/`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/).

### 8.2 An analytic diffusion prior

The conditional distribution $$p(x \mid y)$$ for "the prompt $$y$$" is three Gaussians on a ring of radius 1.6, at 90°, 210° and 330°, with weights 0.5, 0.3, 0.2 and standard deviation 0.3. "All other prompts" is one Gaussian with standard deviation 0.5 at the origin. The unconditional distribution is an equal mix of the two, which CFG needs. A component $$\mathcal N(m_k, s_k^2 I)$$ noised to time $$t$$ becomes $$\mathcal N(\alpha_t m_k, (\alpha_t^2 s_k^2 + \sigma_t^2) I)$$, and the score of the mixture is the components' scores weighted by their posterior probabilities:

```python
def log_prob_t(x, mix, a, s):
    """log p_t(x) and its gradient for a Gaussian-mixture data distribution; x: (N, 2),
    a, s: alpha_t, sigma_t. Each component becomes N(a m_k, (a² s_k² + s²) I)."""
    a = np.broadcast_to(np.asarray(a, float), (len(x),))[:, None]
    s = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    var = a ** 2 * mix["s"][None, :] ** 2 + s ** 2                        # (N, K)
    d = x[:, None, :] - a[:, :, None] * mix["mu"][None]                   # (N, K, 2)
    logc = np.log(mix["pi"])[None] - (d ** 2).sum(-1) / (2 * var) - np.log(2 * np.pi * var)
    m = logc.max(1, keepdims=True)
    w = np.exp(logc - m)
    lp = m[:, 0] + np.log(w.sum(1))
    r = w / w.sum(1, keepdims=True)                                       # posteriors
    grad = -(r[:, :, None] * d / var[:, :, None]).sum(1)
    return lp, grad


def eps_hat(x, a, s, w_cfg):
    """Noise prediction of the exact model, eps = -sigma * score,
    with CFG eps_u + w (eps_c - eps_u); w = 1 is plain conditional generation."""
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    _, gc = log_prob_t(x, PRIOR_C, a, s)
    _, gu = log_prob_t(x, PRIOR_U, a, s)
    eu, ec = -s_col * gu, -s_col * gc
    return eu + w_cfg * (ec - eu)
```

### 8.3 SDS and particle VSD

In the paper, VSD's $$\hat\epsilon_\psi$$ is an online-trained LoRA. In the toy we can compute its "ideal value" directly: represent the current particles' distribution with a Gaussian kernel of width $$h$$ centered on each particle; after noising it is still a Gaussian mixture, and its score comes from the same function as above. This amounts to a LoRA trained to perfection. With one particle and $$h = 0$$ it equals the injected noise $$\epsilon$$ exactly, i.e. SDS (Section 3.8):

```python
def eps_particles(x, theta, a, s, h):
    """Noise prediction of the particles' distribution q_t: Gaussian kernels of width h
    centered on the particles theta_j, noised to time t. A VSD LoRA trained to perfection;
    with one particle and h = 0 it is the injected noise (SDS)."""
    n = len(theta)
    mix = mixture(theta, np.full(n, 1.0 / n), np.full(n, h))
    s_col = np.broadcast_to(np.asarray(s, float), (len(x),))[:, None]
    return -s_col * log_prob_t(x, mix, a, s)[1]


def optimize(method, w_cfg, n=128, steps=1500, lr=(0.05, 0.002), h=0.1, n_eps=2,
             t_range=(0.02, 0.98), seed=0, init=None):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-2.5, 2.5, (n, 2)) if init is None else np.array(init, float)
    n = len(theta)
    for k in range(steps):
        eta = lr[0] * (lr[1] / lr[0]) ** (k / max(steps - 1, 1))   # geometric lr decay
        g = np.zeros_like(theta)
        frozen = theta.copy()                      # the particles eps_psi sees, no gradient
        for _ in range(n_eps):
            t = rng.uniform(*t_range, n)
            a, s = alpha_sigma(t)
            eps = rng.standard_normal((n, 2))
            x_t = a[:, None] * theta + s[:, None] * eps            # render (identity) + noise
            e_pre = eps_hat(x_t, a, s, w_cfg)                       # frozen "diffusion model"
            e_ref = eps if method == "sds" else eps_particles(x_t, frozen, a, s, h)
            g += a[:, None] * (e_pre - e_ref)                       # Eq. (3) / Eq. (7)
        theta = theta - eta * g / n_eps
    return theta
```

The two methods differ only in the `e_ref` line. The 128 SDS particles are independent of each other, like optimizing one object each with 128 random seeds; the 128 VSD particles interact through `eps_particles` and jointly represent one distribution.

### 8.4 Code checks

`python toy2d.py check` runs the checks below in under a second:

```text
# 1. analytic gradient of log_prob_t == finite differences (conditional and unconditional
#    priors, 5 values of t), error < 1e-6
# 2. with w = 1 eps_hat equals the conditional prediction; with w = 0 the unconditional one
# 3. Tweedie: for a single Gaussian, eps_hat(x_t) equals "the mean injected noise of samples
#    near x_t" (1 million samples)
# 4. one particle, h = 0: eps_particles is exactly the injected noise; VSD and SDS run
#    200 steps with the same seed and differ by < 1e-12
#    (Section 3.8, "SDS is the single-point case")
# 5. the peak of an isolated Gaussian is a fixed point of the expected SDS gradient
#    (0 at all 2001 values of t)
# 6. the worked example of Section 3.4: ε̂ = −1.5 at x_t = 0.3
all checks passed
```

## 9. Experiments

This section has two parts. The SDS / VSD experiments on the 2D toy were actually run on this laptop's CPU, and the numbers and figures below come from them. The image-to-3D experiment needs a GPU; its code is written and the results are pending.

### 9.1 2D toy: setup

| Item | Setting |
|---|---|
| Prior | The analytic Gaussian mixture of Section 8.2; cosine schedule; time $$t \sim \mathcal U(0.02, 0.98)$$ |
| Particles | 128, initialized as a small blob with standard deviation 0.05 around the origin (like a NeRF starting from a blob of density at the center); the same initial values for every setting |
| Optimization | 1500 steps, 2 noise draws averaged per step, learning rate decaying geometrically from 0.05 to 0.002 |
| VSD | Kernel width $$h = 0.1$$ |
| Metrics | Each particle is assigned to its nearest mode: the shares of the three modes (truth 0.5 / 0.3 / 0.2); within-mode standard deviation (truth 0.3); mean radial offset (distance to the origin minus 1.6; positive means pushed outside the ring); the fraction farther than $$3 \times 0.3$$ from every mode; energy distance to 2000 true samples |
| Time | About 0.24 s per SDS setting and 1.6 s per VSD setting; all 8 settings plus the CFG sweep take 10.5 s in total (2 CPU threads) |

To run: `python toy2d.py run` (writes `assets/3dgen-overview/toy2d.json`), then `python figs.py` for the figures.

### 9.2 SDS: CFG, mode seeking and over-saturation

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-overview/toy2d_particles-en.png" alt="Final particles of SDS and VSD under different CFG scales on the 2D toy">
<figcaption>Final positions of 128 particles on the 2D toy. Blue contours are the conditional distribution p(x | y) (three modes on a ring; the dotted circle has radius 1.6), and gray dashed lines are the distribution of "other prompts". Top left: 128 samples of the true distribution. Orange is SDS (each particle optimized independently), green is VSD (the particles jointly represent one distribution). The box in each panel gives the shares of the three modes, the within-mode standard deviation and the radial offset.</figcaption>
</figure>

| Setting | Shares of the three modes | Within-mode std | Mean radial offset | Fraction off the support | Energy distance |
|---|---|---|---|---|---|
| True samples (128) | 0.48 / 0.32 / 0.20 | 0.279 | −0.01 | 0.01 | 0.009 |
| SDS, $$w = 1$$ | 0.72 / 0.20 / 0.09 | 0.020 | −0.20 | 0 | 0.303 |
| SDS, $$w = 7.5$$ | 0.55 / 0.27 / 0.18 | 0.023 | +0.59 | 0 | 0.351 |
| SDS, $$w = 30$$ | 0.51 / 0.30 / 0.19 | 0.047 | +1.63 | 1.00 | 1.149 |
| SDS, $$w = 100$$ | 0.49 / 0.30 / 0.21 | 0.048 | +2.38 | 1.00 | 1.764 |
| SDS, $$w = 1$$, $$t \le 0.5$$ | 0.64 / 0.24 / 0.12 | 0.015 | −0.07 | 0 | 0.171 |
| VSD, $$w = 1$$ | 0.52 / 0.28 / 0.20 | 0.275 | +0.02 | 0 | 0.002 |
| VSD, $$w = 7.5$$ | 0.54 / 0.28 / 0.18 | 0.212 | +0.70 | 0.13 | 0.313 |
| VSD, $$w = 1$$, uniform init | 0.37 / 0.29 / 0.34 | 0.280 | +0.02 | 0 | 0.080 |

The energy distance of 0.009 in the true-samples row is the sampling error of "128 independent samples against 2000 independent samples" and serves as a baseline.

<figure class="g3-fig">
<img src="/deep-learning/assets/3dgen-overview/toy2d_cfg-en.png" alt="Radial offset and within-mode standard deviation of SDS and VSD as functions of the CFG scale">
<figcaption>Sweep over the CFG scale (log x axis, site convention). Left: mean radial offset; 0 means the particles sit on the ring on average, positive means they are pushed outside the data. Right: within-mode standard deviation; the dashed line is the true value 0.3. SDS was run at 8 scales, VSD at 4.</figcaption>
</figure>

**SDS collapses to points (mode seeking).** In every SDS setting the within-mode standard deviation is only 0.015–0.048, against a true value of 0.3: every particle converges to a point, and 128 "objects" give only three distinct results. This is the conclusion of the worked example in Section 3.4, now on a multimodal distribution. The mode shares are also wrong: with $$w = 1$$ they are 0.72 / 0.20 / 0.09, decided by which "basin" the random gradients pushed each particle into early on, unrelated to the true weights 0.5 / 0.3 / 0.2.

**Small CFG pulls inward, large CFG pushes out of range.** At $$w = 1$$ the mean radial offset is −0.20: particles land on the inner side of the modes, pulled toward the "average" of the three modes. This is the bias from large $$t$$ smoothing the distribution described in Section 3.5, the counterpart of blurry, over-smoothed images. Restricting time to $$t \le 0.5$$ (like ProlificDreamer's time annealing, Section 3.8) shrinks the offset to −0.07, which supports this explanation. As $$w$$ grows, the particles are pushed further and further outside the ring: +0.59 at $$w = 7.5$$, +1.63 at $$w = 30$$, +2.38 at $$w = 100$$, and from $$w = 15$$ on every particle has left the support of the data (in the top-right panel the particles sit at a radius of about 4). Here "other prompts" sit at the origin, and the implicit classifier term of CFG (Eq. (5)) pushes the particles away from it; in images, the counterpart is pushing colors and contrast to extremes, i.e. over-saturation. In this toy the two biases happen to cancel near $$w = 2$$ (radial offset +0.01), but the collapse to points has nothing to do with CFG and happens at every $$w$$.

Note that this toy does not reproduce the other half of the reason why 3D needs large CFG: the distribution of a real prompt is extremely broad and different viewpoints give conflicting gradients, so at small CFG the average direction blurs the whole object. The toy has only three modes and no viewpoints, so the cost of small CFG shows up only as the inward offset.

### 9.3 VSD: "repulsion" between particles brings diversity

**VSD recovers the distribution.** From the same initial blob, VSD at $$w = 1$$ has a within-mode standard deviation of 0.275 (truth 0.3; the kernel width $$h = 0.1$$ makes the particle distribution slightly narrower, with an expected value of about $$\sqrt{0.3^2 - 0.1^2} = 0.283$$), mode shares 0.52 / 0.28 / 0.20, a radial offset of +0.02, and an energy distance of 0.002, even lower than the 0.009 of 128 independent true samples (the particles are "optimized" samples, spread more evenly than independent draws). Starting near the origin, the particles are pushed apart by $$\hat\epsilon_\psi$$ and pulled toward the three modes by the prior, and end up filling each mode in the right proportion.

**CFG changes the target distribution itself.** VSD at $$w = 7.5$$ does not collapse either (within-mode std 0.212), but the whole distribution is pushed outside the ring by +0.70 and 13% of the particles leave the support: VSD faithfully samples the post-CFG distribution $$p(x \mid y)\,p(y \mid x)^{w-1}$$, which is by construction narrower than $$p(x \mid y)$$ and further from "other prompts". ProlificDreamer uses $$w = 7.5$$ and gets this kind of "guided" distribution too, just much milder than SDS at $$w = 100$$.

**VSD has its own limit: particles struggle to cross the low-density valleys between modes.** With uniform initialization on $$[-2.5, 2.5]^2$$, VSD still gets the within-mode standard deviation right (0.280), but the mode shares become 0.37 / 0.29 / 0.34: the number of particles in each mode is essentially set by the size of the basin it started in, and the mode with weight 0.2 gets 34% of the particles. The reason is that at each time step VSD still optimizes a reverse KL; between modes the density is very low and so are the gradients, so once the particles have been allocated they hardly migrate. In 3D this means VSD's diversity also depends on the initialization, and the number of particles is very small (usually 1–4 in the paper), so what it mainly improves is the quality of each object, not a guarantee of covering every mode.

### 9.4 GPU experiment: geometry defects from multi-view inconsistency

This experiment quantifies the conclusion of Section 5.5: in a two-stage pipeline, geometry quality is limited by the consistency of the multi-view images. It runs image-to-3D on a few input images with the open-source Zero123++ v1.2 (InstantMesh's fine-tuned white-background version) plus InstantMesh large [[12]](#ref-12). The code [`code/3dgen/mv_inconsistency.py`](https://github.com/chaowang15/deep-learning/blob/main/code/3dgen/mv_inconsistency.py) is complete but has never been run (no GPU on this laptop).

> **Results pending.** The commands below need to be run on a GPU machine (one GPU; 24 GB of memory should be enough; 8 input images with 4 seeds each take about 15–30 minutes; all estimates, not measured). The steps and what to update afterwards are in the "GPU experiments to run" section of `PLAN.md`. This section currently has only the experiment design and the expectations, without any result numbers.
>
> ```bash
> git clone https://github.com/TencentARC/InstantMesh && cd InstantMesh   # install deps per its README
> python <this repo>/code/3dgen/mv_inconsistency.py gen --inputs examples --seeds 0 1 2 3
> python <this repo>/code/3dgen/mv_inconsistency.py recon     # -> mv_exp/results.json
> python <this repo>/code/3dgen/mv_inconsistency.py summary   # -> assets/3dgen-overview/mv_*
> ```

**Design.** For each input image, generate a set of 6 views (azimuths 30°, 90°, …, 330°, elevations alternating 20° and −10°) with each of 4 random seeds, then:

| Measurement | How | Question it answers |
|---|---|---|
| Per-view uncertainty | Pixel standard deviation of the same view across the 4 seeds (foreground only) | In which views does the diffusion model "guess" the most |
| Reprojection error | Render the reconstructed mesh at the 6 input cameras and compare foreground PSNR and mask IoU with the generated views | How much the reconstruction network cannot explain all views at once |
| Swapping one view | Among seed 0's 6 views, replace view $$j$$ with seed 1's version, reconstruct, and compute the Chamfer distance to the seed-0 mesh | How much one inconsistent view changes the geometry, compared with the distance between two full reconstructions from different seeds |
| 4 views vs 6 views | InstantMesh's 4-view mode (views 0, 2, 4, 5) | Whether using one or two fewer views is actually more consistent |

**Expectations** (not results):

- The two views near the back (azimuths 150° and 210°) have the largest standard deviation across seeds, because the input image cannot see the back;
- the reprojection mask IoU is lowest in these two views, where the reconstructed silhouette does not match the generated one;
- swapping a back view changes the Chamfer distance clearly more than swapping a view near the front, possibly by a large fraction of the distance between two full reconstructions from different seeds: one image "drags" the geometry toward another answer, or creates double surfaces;
- the difference between 4 and 6 views depends on the object and may be larger for objects with complicated backs.

### 9.5 Limitations

- The 2D toy has no viewpoints, no renderer and no error from a neural network approximating the score, so it only tests the behavior of the optimization algorithm itself; "over-saturation" here is only an analogy (particles pushed away from the origin where "other prompts" live).
- VSD's $$\hat\epsilon_\psi$$ is computed exactly by kernel density, which amounts to a perfect LoRA; a real LoRA is trained online and lags behind, which is one reason VSD is slow and hard to tune.
- Each setting was run with a single random seed. Quantities such as mode shares depend heavily on the random gradients in the early phase; do not draw conclusions from differences within 0.05.
- The GPU experiment has no ground-truth 3D objects, so it can only measure "consistency" and "sensitivity to perturbation", not the error against the real object. Measuring the latter would require a dataset such as GSO, with true renders replacing the generated views as a control.

## 10. Summary

| Line / method | Prior | Core formula or mechanism | Main problem | How it was addressed later |
|---|---|---|---|---|
| SDS (DreamFusion) | A frozen text-to-image diffusion model | $$\omega(t)(\hat\epsilon_\phi - \epsilon)\,\partial x/\partial\theta$$, the gradient of a reverse KL | Seeks peaks instead of sampling: needs huge CFG, over-saturated, over-smoothed, low diversity; Janus; slow | VSD; multi-view priors; feed-forward and native 3D |
| Magic3D | A low-resolution and a high-resolution diffusion model | Hash-grid field first, then a mesh, rasterization and SDS at 512 resolution | Still per-object optimization | Feed-forward reconstruction |
| VSD (ProlificDreamer) | Pretrained model plus an online-trained LoRA | $$\hat\epsilon_\phi - \hat\epsilon_\psi$$, particles along a Wasserstein gradient flow; SDS is the single-point case | Even slower; particles struggle to cross modes | The same structure is used in DMD |
| Zero123 | A diffusion model fine-tuned on Objaverse renders | Relative camera pose as the condition | Views sampled independently, inconsistent | Generate several views at once |
| Zero123++ / MVDream / SyncDreamer / Wonder3D | Same as above | Tiling, cross-view attention, a 3D feature volume, normals | Consistency is a soft constraint; resolution 256–320 | Native 3D latents |
| LRM / InstantMesh / LGM / CRM | Reconstruction networks trained on 3D data | Image tokens → triplane / 3D Gaussians; meshes via FlexiCubes | Errors from multi-view inconsistency, backs and resolution; regression averages contradictions | Native 3D latents |
| Native 3D latents | VAE + DiT trained on 3D data | Latent diffusion / flow matching on vecsets or sparse voxels | Needs large amounts of cleaned 3D data | Posts 3 and 4 of this series |

In a few sentences: 2D diffusion models contain a great deal of knowledge about appearance, and the first two generations of 3D generation methods are all ways of "moving" that knowledge into 3D. SDS moves it through gradients, at the cost of finding peaks instead of sampling; multi-view diffusion plus feed-forward reconstruction moves it through images, at the cost of geometry being capped by the consistency of 2D images. Once 3D data reached a large enough scale, the field switched to generating directly in 3D, and 2D priors retreated mainly into condition encoding and texture generation.

## 11. Self-check

1. What does it mean for the output of 3D asset generation to be "usable"? Why is a NeRF that renders beautifully not enough?
2. In which ways is 3D generation harder than image generation?
3. Starting from the training loss of a diffusion model, derive the SDS gradient. Which term is dropped? What reasons does DreamFusion give?
4. Show that the SDS gradient equals the gradient of a KL divergence. Why does this derivation not need the U-Net's Jacobian? What does subtracting the injected noise $$\epsilon$$ do?
5. In the 1D example of Section 3.4, why must SDS converge to 2? How does it differ from Langevin dynamics?
6. Why does SDS need a very large CFG? What problems does large CFG cause? Explain with Eq. (5).
7. What is the Janus problem? What are its layers of causes? How do view-dependent prompts and multi-view priors each mitigate it?
8. What does VSD optimize? Write the particle update and explain what $$\hat\epsilon_\psi$$ is and how it is obtained. Why is SDS the single-point case of VSD?
9. How does Zero123 give the camera pose and the input image to the diffusion model? Why are the several views it generates inconsistent with each other?
10. What do Zero123++'s tiling and MVDream's cross-view attention have in common? How does SyncDreamer differ from them?
11. Where do the errors of a two-stage pipeline (multi-view diffusion + feed-forward reconstruction) come from? Why is the ceiling on geometric quality set by multi-view consistency?
12. In the 2D toy experiment, what are the main differences between the results of SDS and VSD? What limitation does VSD with uniform initialization reveal?

<details markdown="1">
<summary>Answers</summary>

1. A closed triangle mesh without floating fragments that makes sense from every angle, with UVs and textures without baked lighting (ideally PBR materials), and a face count and edge flow suitable for editing and rigging. A NeRF's geometry is implicit and needs a separate mesh extraction; its appearance has lighting mixed in and it has no UVs; looking good from the training views says nothing about the back, the interior or the topology.
2. The data is small and messy (Objaverse about 820K, XL about 10M, against billions of images; a few hundred thousand to two million after cleaning); there is no single representation, meshes are irregular, and no representation is regular, compact and directly usable at once; the output has to look right from every angle and meet engineering requirements, and there is no widely accepted evaluation metric.
3. Differentiating $$\mathbb E[\omega(t)\Vert\hat\epsilon_\phi(\alpha_t g(\theta) + \sigma_t\epsilon) - \epsilon\Vert^2]$$ gives noise residual × U-Net Jacobian × $$\alpha_t$$ × renderer Jacobian (Eq. (2)). Dropping the U-Net Jacobian gives SDS (Eq. (3)). Reasons: it requires backpropagating through the whole U-Net, which is expensive; it is poorly conditioned at small noise; and dropping it actually gives an effective gradient.
4. $$\mathrm{KL}(q(x_t \mid x)\Vert p_\phi) = \mathbb E[\log q - \log p_\phi]$$. After reparameterization, the first term is $$-\Vert\epsilon\Vert^2/2$$ plus a constant and does not depend on $$\theta$$; the gradient of the second term is $$-\nabla\log p_\phi \cdot \alpha_t\,\partial x/\partial\theta = (\alpha_t/\sigma_t)\hat\epsilon_\phi\,\partial x/\partial\theta$$, and multiplying by $$\omega(t)\sigma_t/\alpha_t$$ gives SDS. Only the first derivative of $$\log p$$ (the score, i.e. the network output) appears, never the derivative of the network output with respect to its input. $$\epsilon$$ does not depend on $$\theta$$ and has zero mean, so subtracting it does not change the expectation, but it is highly correlated with $$\hat\epsilon_\phi$$ and, as a control variate, greatly reduces the variance.
5. For a single Gaussian, $$\mathbb E_\epsilon[\hat\epsilon] = \sigma_t\alpha_t(\theta - 2)/(\alpha_t^2 s^2 + \sigma_t^2)$$, so the expected gradient is proportional to $$\theta - 2$$ and vanishes at $$\theta = 2$$ for every $$t$$. The fixed point of SDS is the peak, with no width at all. Langevin dynamics also follows the score at each step but adds random noise $$\sqrt{2\eta}\,z$$, so it produces samples; SDS has no such term (and no entropy of $$q$$ to optimize), so it produces peaks.
6. The image distribution for a prompt is very broad. At each $$t$$, SDS looks for the peak of a smoothed density; large $$t$$ smooths the modes together, and gradients from different viewpoints and noise draws conflict, so the average direction points to a blurry "average image". Eq. (5) writes CFG as the conditional score plus $$(w - 1)$$ times the gradient of an implicit classifier. With large $$w$$ the latter dominates, which amounts to seeking the peak of the much sharper $$p(x \mid y)p(y \mid x)^{w-1}$$. The directions now agree, but the peak lies outside the range of real images: over-saturated colors, overly smooth surfaces, and nearly identical results for different seeds.
7. The generated object shows a face from the back as well (multiple faces). Causes: the 2D prior judges each view separately and does not know how the views relate; front views dominate the data, and mode seeking pushes every view toward the most typical front; a NeRF is flexible enough to paint a face in every direction. View-dependent prompts append "front / side / back view" to the prompt based on the camera position, telling the prior which view this is, but a 2D model's understanding of backs is weak, so this only partly helps. Multi-view priors (MVDream's multi-view SDS, camera-conditioned Zero123) see how several views relate within one judgment and essentially eliminate the problem.
8. It optimizes a distribution of 3D parameters $$\mu(\theta \mid y)$$ so that the KL between the distribution of noised renders $$q_t^\mu$$ and the diffusion model's $$p_t$$ is minimized (Eq. (6)). The particle update is $$\omega(t)(\hat\epsilon_\phi - \hat\epsilon_\psi)\,\partial g/\partial\theta$$ (Eq. (7)); $$\hat\epsilon_\psi$$ is the noise prediction of the current particles' render distribution, a LoRA with the camera as an extra condition, trained online on the particles' renders (Eq. (8)). When $$\mu$$ is a single-point Dirac, $$q_t = \mathcal N(\alpha_t g(\theta), \sigma_t^2 I)$$, whose noise prediction is exactly the injected $$\epsilon$$, and Eq. (7) reduces to SDS.
9. The relative pose becomes a 4D vector (polar difference, sine and cosine of the azimuth difference, radius difference), concatenated with the input image's CLIP embedding, linearly projected, and used as the cross-attention condition; the latent of the input image is also concatenated channel-wise with the latent being denoised. It generates one view at a time, each sampled independently, so invisible parts can be guessed differently every time.
10. Both let tokens from different views meet in attention: when tiled into one image, the U-Net's self-attention naturally spans all views; MVDream explicitly extends 2D self-attention to the tokens of all views and uses camera embeddings to tell the views apart. SyncDreamer builds a 3D feature volume from all views at each denoising step, and each view reads from that same volume through depth-wise attention, a synchronization closer to a "3D constraint".
11. Camera assumptions that do not match the real input; inconsistency between views (backs and occluded regions guessed separately, details not lining up); low per-view resolution; reconstruction as regression, which averages contradictory evidence into blur, double surfaces or floaters, with the representation's own resolution also limited; lighting baked into the colors. The reconstruction network can only combine information already present in the multi-view images, so it can tolerate contradictions but not remove them, and consistency is only a soft constraint learned by a 2D model, so it sets the ceiling on geometric quality.
12. All SDS particles collapse to points (within-mode std 0.015–0.048 vs a true 0.3), and the mode shares are decided by basins; at $$w = 1$$ they are pulled inward (−0.20), and as $$w$$ grows they are pushed outside the ring (+2.38 at $$w = 100$$, all particles off the support for $$w \ge 15$$). VSD at $$w = 1$$ recovers the within-mode width (0.275), the right shares (0.52 / 0.28 / 0.20) and the right positions, with an energy distance of 0.002. With uniform initialization VSD still gets the within-mode width right, but the shares become 0.37 / 0.29 / 0.34: particles struggle to cross the valleys between modes, so mode weights depend on the initialization.

</details>

## 12. Key takeaways

- 3D generation has to output assets that can be used directly: closed meshes, textures without lighting, sensible topology. It is harder than image generation because data is small and messy, representations are not unified, and the result must look right from every angle.
- The field has roughly five lines of work: distillation by optimization, multi-view diffusion, feed-forward reconstruction, native 3D latents and autoregressive meshes. Geometry and texture can be generated separately or jointly in one 3D representation. Since 2024, native 3D latents have been the mainstream.
- SDS: render, add noise, predict the noise with a frozen diffusion model, and use $$\omega(t)(\hat\epsilon_\phi - \epsilon)$$ as the gradient of the render, backpropagated only through the renderer. It is the exact gradient of "the reverse KL between the noised render and the diffusion model's distribution"; dropping the U-Net Jacobian is not an approximation.
- SDS seeks peaks instead of sampling: with small CFG, smoothing at large $$t$$ pulls it toward a blurry average; with large CFG (DreamFusion uses $$w = 101$$) the directions agree, but results are over-saturated with low diversity. A 2D prior that knows nothing about viewpoints, plus data biased toward front views, causes the Janus problem.
- Magic3D first uses a field, then converts to a mesh and refines it with a high-resolution latent diffusion model. VSD treats the 3D parameters as a distribution and estimates the score of the current distribution with a LoRA; $$\hat\epsilon_\phi - \hat\epsilon_\psi$$ spreads the particles out, and normal CFG is enough. SDS is its single-point case, and DMD uses the same structure.
- Multi-view diffusion fine-tunes 2D models on renders of 3D data: Zero123 conditions on the camera; Zero123++ tiles views, MVDream uses cross-view attention, SyncDreamer a 3D feature volume, Wonder3D adds normals, so that several views are generated together. Consistency is a learned, soft constraint.
- Feed-forward reconstruction (LRM, InstantMesh, LGM, CRM) turns multi-view images into a mesh or 3D Gaussians in seconds, but the geometry is limited by multi-view consistency, guessed backs and resolution; data augmentation only teaches the network to tolerate inconsistency.
- Evaluation: with ground truth, use Chamfer, F-score and novel-view PSNR / LPIPS; without it, use CLIP-style metrics, FID on renders and user studies. Single-image reconstruction is ambiguous, render-based metrics cannot see topology or UVs, and CLIP / ULIP are too coarse.
- **Pitfalls**: the two ways of writing CFG differ by 1 (DreamFusion's $$\omega = 100$$ is the site's $$w = 101$$); in SDS, $$\hat\epsilon - \epsilon$$ must be computed under no_grad, without backpropagating through the diffusion model; the result of SDS is a peak, not a sample, so changing the random seed does not bring diversity; VSD's LoRA must be conditioned on the camera and trained alternately with the particles; in VSD, CFG changes the target distribution itself; multi-view models have a fixed camera layout (Zero123++ v1.1 and v1.2 use different elevations), and reconstruction must use the matching cameras; reconstruction metrics on single-image tasks penalize backs that are plausible but different.
