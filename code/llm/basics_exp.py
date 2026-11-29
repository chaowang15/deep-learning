"""Experiments for the LLM-basics post (CPU, a few minutes).

E1  BPE on Tiny Shakespeare: tokens per character vs vocab size, first merges.
E2  n-gram language models (byte level and BPE-1024): train / val loss in
    bits per character for n = 1..6, with add-k smoothing.
E3  sampling from a 4-gram BPE model with different temperatures and top-p.
Results go to ../../assets/llm-basics/basics_results.json.
"""
import json, math, os, random, time
from collections import Counter, defaultdict

from bpe import BPE

DATA = os.environ.get("DATA", "/tmp/data/shakespeare.txt")   # Tiny Shakespeare (1.1 MB)
OUT = os.path.join(os.path.dirname(__file__), "../../assets/llm-basics")
os.makedirs(OUT, exist_ok=True)
text = open(DATA, encoding="utf-8").read()
split = int(0.9 * len(text))
train_txt, val_txt = text[:split], text[split:]
res = {}
t0 = time.time()

# ---------- E1: BPE ----------
tok = BPE().train(train_txt, 256 + 3840)          # 4096 tokens; smaller vocabs are prefixes of the merge list
res["first_merges"] = [tok.vocab[256 + i].decode("utf-8", "replace") for i in range(20)]
e1 = []
for V in [256, 512, 1024, 2048, 4096]:
    t = BPE(); t.merges = {p: i for p, i in tok.merges.items() if i < V}
    t.vocab = {i: b for i, b in tok.vocab.items() if i < V}
    n = len(t.encode(val_txt))
    e1.append({"vocab": V, "tokens": n, "tok_per_char": n / len(val_txt)})
    print("E1", V, n, round(n / len(val_txt), 3))
res["e1"] = e1
line = "ROMEO:\nBut, soft! what light through yonder window breaks?"
t1k = BPE(); t1k.merges = {p: i for p, i in tok.merges.items() if i < 1024}
t1k.vocab = {i: b for i, b in tok.vocab.items() if i < 1024}
res["example_tokens"] = [t1k.vocab[i].decode("utf-8", "replace") for i in t1k.encode(line)]
print("E1 example", res["example_tokens"])


# ---------- E2: n-gram LMs ----------
def ngram_bpc(train_ids, val_ids, n, V, k=0.01):
    """Add-k smoothed n-gram model; returns (train, val) loss in bits per character."""
    ctx_counts, counts = Counter(), Counter()
    for i in range(n - 1, len(train_ids)):
        ctx = tuple(train_ids[i - n + 1:i])
        ctx_counts[ctx] += 1
        counts[ctx + (train_ids[i],)] += 1

    def nll(ids):
        s = 0.0
        for i in range(n - 1, len(ids)):
            ctx = tuple(ids[i - n + 1:i])
            p = (counts[ctx + (ids[i],)] + k) / (ctx_counts[ctx] + k * V)
            s -= math.log2(p)
        return s

    return nll(train_ids), nll(val_ids)


e2 = []
for name, t, V in [("byte", None, 256), ("bpe1024", t1k, 1024)]:
    tr = list(train_txt.encode()) if t is None else t.encode(train_txt)
    va = list(val_txt.encode()) if t is None else t.encode(val_txt)
    for n in range(1, 7):
        a, b = ngram_bpc(tr, va, n, V)
        # normalize by characters so different tokenizers are comparable
        row = {"tok": name, "n": n, "train_bpc": a / len(train_txt), "val_bpc": b / len(val_txt)}
        e2.append(row); print("E2", row)
res["e2"] = e2


# ---------- E3: sampling ----------
def build(ids, n):
    table = defaultdict(Counter)
    for i in range(n - 1, len(ids)):
        table[tuple(ids[i - n + 1:i])][ids[i]] += 1
    return table


def sample(table, prompt_ids, n, steps, temp=1.0, top_p=1.0, rng=None, backoff=None):
    ids = list(prompt_ids)
    for _ in range(steps):
        c = table.get(tuple(ids[-(n - 1):]))
        if not c:                                    # unseen context: back off to a lower order
            c = backoff.get(tuple(ids[-1:])) or Counter({ids[-1]: 1})
        toks, cnt = zip(*c.items())
        logits = [math.log(x) / temp for x in cnt]   # temperature scales the log-probabilities
        m = max(logits); p = [math.exp(l - m) for l in logits]; z = sum(p); p = [x / z for x in p]
        order = sorted(range(len(p)), key=lambda i: -p[i])
        keep, acc = [], 0.0
        for i in order:                              # top-p: smallest set with mass >= top_p
            keep.append(i); acc += p[i]
            if acc >= top_p: break
        w = [p[i] for i in keep]
        ids.append(toks[rng.choices(keep, weights=w)[0]])
    return ids


tr_ids = t1k.encode(train_txt)
tab4, tab2 = build(tr_ids, 4), build(tr_ids, 2)
prompt = t1k.encode("ROMEO:\n")
e3 = []
for temp, top_p in [(0.3, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 0.8)]:
    rng = random.Random(0)
    out = sample(tab4, prompt, 4, 60, temp, top_p, rng, backoff=tab2)
    gen = t1k.decode(out)
    # how much of the continuation is copied verbatim from training text: longest 40-char window found
    cont = gen[len("ROMEO:\n"):]
    copied = sum(1 for i in range(0, max(1, len(cont) - 40), 5) if cont[i:i + 40] in train_txt)
    windows = max(1, len(range(0, max(1, len(cont) - 40), 5)))
    e3.append({"temp": temp, "top_p": top_p, "text": gen, "copied_frac": copied / windows})
    print("E3", temp, top_p, repr(gen[:200]), copied / windows)
res["e3"] = e3
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(os.path.join(OUT, "basics_results.json"), "w"), ensure_ascii=False, indent=1)
print("done", res["minutes"])
