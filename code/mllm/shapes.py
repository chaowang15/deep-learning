"""A tiny synthetic "image + text" world for the LLaVA post.

Images: 32x32 RGB, 1-3 objects, each in its own quadrant; every object has a
shape (square / circle / triangle / cross) and a color (red / green / blue /
yellow / white); the shapes in one image are all different, so "the circle"
is unambiguous.

Text: a word-level vocabulary. Each image has
  caption   : "a red circle at top left , a blue square at bottom right"
  questions : color / shape / count / exist / where / describe, with answers.
The same questions can be asked about a *text* scene ("scene : <caption> ;"),
which is how the language model is pretrained before it ever sees an image.
"""
import numpy as np
import torch

SHAPES = ["square", "circle", "triangle", "cross"]
COLORS = ["red", "green", "blue", "yellow", "white"]
POS = ["top left", "top right", "bottom left", "bottom right"]
RGB = {"red": (1.0, 0.15, 0.15), "green": (0.15, 0.9, 0.2), "blue": (0.2, 0.35, 1.0),
       "yellow": (1.0, 0.9, 0.1), "white": (0.95, 0.95, 0.95)}
NUM = ["zero", "one", "two", "three"]
QTYPES = ["color", "shape", "count", "exist", "where", "describe"]

WORDS = (["<pad>", "<img>"] + SHAPES + COLORS + ["top", "bottom", "left", "right"] + NUM[1:] +
         ["a", "at", ",", ";", "?", ".", ":", "scene", "user", "assistant", "what", "color", "is", "the",
          "shape", "how", "many", "shapes", "are", "there", "where", "describe", "image", "yes", "no",
          "<eos>"])                                     # <eos> last: the CLIP text tower reads the largest id
STOI = {w: i for i, w in enumerate(WORDS)}
VOCAB = len(WORDS)
PAD, IMG, EOS = STOI["<pad>"], STOI["<img>"], STOI["<eos>"]


def encode(text):
    return [STOI[w] for w in text.split()]


def decode(ids):
    return " ".join(WORDS[i] for i in ids)


# ------------------------------------------------------------------ scenes and images
def sample_scene(rng):
    n = rng.integers(1, 4)                              # 1-3 objects
    quads = sorted(rng.choice(4, n, replace=False))
    shapes = rng.choice(4, n, replace=False)
    return [(int(q), SHAPES[s], COLORS[rng.integers(5)]) for q, s in zip(quads, shapes)]


def render(scene, rng):
    img = np.zeros((32, 32, 3), np.float32)
    yy, xx = np.mgrid[0:32, 0:32]
    for q, shape, color in scene:
        size = rng.integers(8, 12)                      # 8-11 px
        y0 = (q // 2) * 16 + rng.integers(1, 17 - size)
        x0 = (q % 2) * 16 + rng.integers(1, 17 - size)
        cy, cx, r = y0 + (size - 1) / 2, x0 + (size - 1) / 2, size / 2
        inside = (yy >= y0) & (yy < y0 + size) & (xx >= x0) & (xx < x0 + size)
        if shape == "square":
            m = inside
        elif shape == "circle":
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        elif shape == "triangle":                       # apex at the top
            m = inside & (np.abs(xx - cx) <= (yy - y0 + 1) * r / size)
        else:                                           # cross: a plus sign
            w = max(1, size // 4)
            m = inside & ((np.abs(yy - cy) < w) | (np.abs(xx - cx) < w))
        img[m] = RGB[color]
    img += rng.normal(0, 0.05, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).transpose(2, 0, 1)        # (3, 32, 32)


def caption(scene):
    return " , ".join(f"a {c} {s} at {POS[q]}" for q, s, c in scene)


def question(scene, qtype, rng):
    """Returns (question, answer) for one question type."""
    q, s, c = scene[rng.integers(len(scene))]
    if qtype == "color":
        return f"what color is the {s} ?", c
    if qtype == "shape":
        return f"what shape is at the {POS[q]} ?", s
    if qtype == "count":
        return "how many shapes are there ?", NUM[len(scene)]
    if qtype == "exist":
        if rng.random() < 0.5:
            return f"is there a {c} {s} ?", "yes"
        while True:                                     # a (color, shape) pair that is not in the scene
            c2, s2 = COLORS[rng.integers(5)], SHAPES[rng.integers(4)]
            if (s2, c2) not in [(x[1], x[2]) for x in scene]:
                return f"is there a {c2} {s2} ?", "no"
    if qtype == "where":
        return f"where is the {s} ?", POS[q]
    return "describe the image .", caption(scene)


def make_dataset(n, seed, qtypes=QTYPES):
    """n images, one question each (type chosen uniformly from qtypes)."""
    rng = np.random.default_rng(seed)
    imgs, scenes, qs, ans, types = [], [], [], [], []
    for _ in range(n):
        sc = sample_scene(rng)
        t = qtypes[rng.integers(len(qtypes))]
        qq, aa = question(sc, t, rng)
        imgs.append(render(sc, rng)); scenes.append(sc); qs.append(qq); ans.append(aa); types.append(t)
    return dict(img=torch.tensor(np.stack(imgs)), scene=scenes, q=qs, a=ans, type=types)


# ------------------------------------------------------------------ token sequences
def chat_ids(q, a):
    """Prompt part and answer part of one turn. The loss is only on the answer part."""
    return encode(f"user : {q} assistant :"), encode(a) + [EOS]


def text_example(scene, q, a):
    """Text-only version used to pretrain the LLM: the scene is given as words."""
    p, r = chat_ids(q, a)
    return encode(f"scene : {caption(scene)} ;") + p, r


def pad_batch(prompts, answers, n_img=0):
    """Right-pad [n_img image slots] + prompt + answer. Targets are shifted by one;
    -100 (ignored by cross_entropy) everywhere except the answer tokens."""
    seqs = [[IMG] * n_img + p + r for p, r in zip(prompts, answers)]
    T = max(map(len, seqs))
    x = torch.full((len(seqs), T), PAD)
    y = torch.full((len(seqs), T), -100)
    for i, (s, p, r) in enumerate(zip(seqs, prompts, answers)):
        x[i, :len(s)] = torch.tensor(s)
        start = n_img + len(p)                          # first answer token
        y[i, start - 1:len(s) - 1] = torch.tensor(s[start:])   # predict answer tokens (and EOS) only
    return x, y
