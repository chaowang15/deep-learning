"""Experiments for the LLaVA post (CPU, ~15 min in total).

  python exp.py clip      # stage 0a: tiny CLIP on (image, caption) pairs          -> /tmp/mllm/clip.pt
  python exp.py llm       # stage 0b: tiny Llama on TEXT scenes + questions         -> /tmp/mllm/llm.pt
  python exp.py runs      # LLaVA stage 1 + stage 2 for every configuration         -> assets/llava/results.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import shapes
from model import MLLM, PROJECTORS, make_clip, make_llm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vitclip"))
from clip import clip_loss  # noqa: E402

torch.set_num_threads(os.cpu_count())
RUNS = "/tmp/mllm"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/llava")
os.makedirs(RUNS, exist_ok=True); os.makedirs(OUT, exist_ok=True)
B = 64


def test_sets(n=100):
    return {t: shapes.make_dataset(n, 10_000 + i, [t]) for i, t in enumerate(shapes.QTYPES)}


# ------------------------------------------------------------------ stage 0a: CLIP
def train_clip(steps=1500, bs=128):
    torch.manual_seed(0)
    clip = make_clip()
    opt = torch.optim.AdamW(clip.parameters(), lr=1e-3, weight_decay=0.05)
    t0 = time.time()
    for step in range(steps):
        d = shapes.make_dataset(bs, step)
        ids = [shapes.encode(shapes.caption(s)) + [shapes.EOS] for s in d["scene"]]
        x = torch.zeros(bs, max(map(len, ids)), dtype=torch.long)
        for i, s in enumerate(ids):
            x[i, :len(s)] = torch.tensor(s)
        loss = clip_loss(clip(d["img"], x))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"clip step {step} loss {loss.item():.3f}  {time.time() - t0:.0f}s")
    # retrieval accuracy on 256 held-out pairs: pick the right caption among 256
    d = shapes.make_dataset(256, 99_999)
    ids = [shapes.encode(shapes.caption(s)) + [shapes.EOS] for s in d["scene"]]
    x = torch.zeros(256, max(map(len, ids)), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, :len(s)] = torch.tensor(s)
    with torch.no_grad():
        acc = (clip(d["img"], x).argmax(1) == torch.arange(256)).float().mean().item()
    print(f"image->caption retrieval among 256: {acc:.3f}")
    torch.save(clip.state_dict(), f"{RUNS}/clip.pt")
    json.dump({"retrieval@256": acc, "steps": steps, "time": time.time() - t0}, open(f"{OUT}/clip.json", "w"))


# ------------------------------------------------------------------ stage 0b: text-only LLM
def train_llm(steps=2500):
    torch.manual_seed(0)
    llm = make_llm()
    opt = llm.configure_optimizers(0.1, 1e-3)
    t0 = time.time()
    for step in range(steps):
        lr = 1e-3 * min(1, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        d = shapes.make_dataset(B, 500_000 + step)
        ex = [shapes.text_example(s, q, a) for s, q, a in zip(d["scene"], d["q"], d["a"])]
        x, y = shapes.pad_batch([p for p, _ in ex], [r for _, r in ex])
        _, loss = llm(x, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(llm.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"llm step {step} loss {loss.item():.3f}  {time.time() - t0:.0f}s")
    torch.save(llm.state_dict(), f"{RUNS}/llm.pt")
    # accuracy when the scene is given as TEXT (upper bound for what the LLM can do with perfect "vision")
    acc = {}
    for t, d in test_sets().items():
        ex = [shapes.text_example(s, q, a) for s, q, a in zip(d["scene"], d["q"], d["a"])]
        m = MLLM(None, llm, type("P", (), {"n_out": 0})())
        pred = m.answer(None, [p for p, _ in ex])
        acc[t] = float(np.mean([p == a for p, a in zip(pred, d["a"])]))
    print("text-scene accuracy", acc)
    json.dump({"text_acc": acc, "steps": steps, "time": time.time() - t0}, open(f"{OUT}/llm.json", "w"))


# ------------------------------------------------------------------ stage 1 + stage 2
def load_parts():
    clip = make_clip(); clip.load_state_dict(torch.load(f"{RUNS}/clip.pt"))
    llm = make_llm(); llm.load_state_dict(torch.load(f"{RUNS}/llm.pt"))
    vision = clip.image.eval()
    for p in vision.parameters():
        p.requires_grad_(False)
    return vision, llm


def batch(model, step, qtypes):
    d = shapes.make_dataset(B, 1_000_000 + step, qtypes)
    ex = [shapes.chat_ids(q, a) for q, a in zip(d["q"], d["a"])]
    x, y = shapes.pad_batch([p for p, _ in ex], [r for _, r in ex], model.n_img)
    return d["img"], x, y


def evaluate(model, tests):
    acc = {}
    for t, d in tests.items():
        prompts = [shapes.chat_ids(q, a)[0] for q, a in zip(d["q"], d["a"])]
        pred = model.answer(d["img"], prompts)
        acc[t] = float(np.mean([p == a for p, a in zip(pred, d["a"])]))
    acc["mean"] = float(np.mean([acc[t] for t in shapes.QTYPES]))
    return acc


def train(model, params, steps, lr, qtypes, tag, log, seed_offset=0):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    curve = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (step + 1) / 50)
        img, x, y = batch(model, seed_offset + step, qtypes)
        _, loss = model(img, x, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 25 == 0:
            curve.append((step, loss.item()))
        if step % 250 == 0 or step == steps - 1:
            print(f"  [{tag}] step {step} loss {loss.item():.3f}")
    log[tag + "_curve"] = curve


def run(name, proj="mlp", s1=600, s2=1000, stage2_llm=True, blind=False, **pk):
    torch.manual_seed(0)
    vision, llm = load_parts()
    projector = PROJECTORS[proj](**pk)
    model = MLLM(vision, llm, projector)
    model.blind = blind
    tests = test_sets()
    log = {"name": name, "proj": proj, "n_img": model.n_img, "s1": s1, "s2": s2, "stage2_llm": stage2_llm,
           "proj_params": sum(p.numel() for p in projector.parameters())}
    t0 = time.time()
    if s1:
        # stage 1, feature alignment: only the projector learns, on image -> caption
        for p in llm.parameters():
            p.requires_grad_(False)
        train(model, list(projector.parameters()), s1, 1e-3, ["describe"], "stage1", log)
        log["after_stage1"] = evaluate(model, tests)
        print("  after stage 1:", {k: round(v, 2) for k, v in log["after_stage1"].items()})
    if s2:
        # stage 2, visual instruction tuning: projector (+ LLM) on all question types
        for p in llm.parameters():
            p.requires_grad_(stage2_llm)
        params = list(projector.parameters()) + (list(llm.parameters()) if stage2_llm else [])
        train(model, params, s2, 3e-4, shapes.QTYPES, "stage2", log, seed_offset=100_000)
        log["after_stage2"] = evaluate(model, tests)
        print("  after stage 2:", {k: round(v, 2) for k, v in log["after_stage2"].items()})
    log["time"] = time.time() - t0
    # a few generated answers for the post
    d = tests["describe"]
    log["samples"] = list(zip(d["a"][:4], model.answer(d["img"][:4], [shapes.chat_ids(q, a)[0]
                                                                      for q, a in zip(d["q"][:4], d["a"][:4])])))
    print(f"{name}: {log['time']:.0f}s")
    return log


RUN_LIST = {
    "main":       dict(proj="mlp"),
    "linear":     dict(proj="linear"),
    "no_stage1":  dict(proj="mlp", s1=0),
    "frozen_llm": dict(proj="mlp", stage2_llm=False),
    "pool1":      dict(proj="pool"),
    "resampler4": dict(proj="resampler", k=4),
    "blind":      dict(proj="mlp", s1=0, blind=True),
}

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "clip":
        train_clip()
    elif what == "llm":
        train_llm()
    else:
        names = sys.argv[2:] or list(RUN_LIST)
        path = f"{OUT}/results.json"
        res = json.load(open(path)) if os.path.exists(path) else {}
        for n in names:
            print("==", n)
            res[n] = run(n, **RUN_LIST[n])
            json.dump(res, open(path, "w"), indent=1)
