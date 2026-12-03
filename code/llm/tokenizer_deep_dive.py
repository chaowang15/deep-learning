"""Tokenizer deep dive: UTF-8 bytes, GPT-2 vs GPT-4 style pre-splitting, special tokens.

Self-contained (no downloads): a small multilingual synthetic corpus is generated with a
fixed seed. A byte-level BPE with a RegexTokenizer-style API is trained twice:

  * "GPT-2 style": GPT-2 regex; every whitespace character is an atomic piece, so runs of
    spaces can never be merged (a stand-in for a vocabulary that never learned indentation).
  * "GPT-4 style": cl100k-like regex (case-insensitive contractions, digits in groups of at
    most 3, a whole whitespace run is one piece), so BPE can learn multi-space tokens.

Outputs assets/llm-basics/tokenizer_efficiency.png and tokenizer_results.json.
"""
import json
import os
import random
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import regex as re

OUT = os.path.join(os.path.dirname(__file__), "../../assets/llm-basics")
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_PAT = (r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"""
            r"""| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")


# ---------------------------------------------------------------- tokenizer
def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return tuple(out)


class RegexTokenizer:
    def __init__(self, pattern, split_whitespace=False, special=None):
        self.pat, self.split_ws = re.compile(pattern), split_whitespace
        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        self.special = dict(special or {})            # str -> id, never merged

    def _chunks(self, text):
        for c in self.pat.findall(text):
            if self.split_ws and c.isspace() and len(c) > 1:
                yield from c                           # atomic whitespace characters
            else:
                yield c

    def train(self, text, vocab_size):
        words = Counter(tuple(c.encode("utf-8")) for c in self._chunks(text))
        for new_id in range(256, vocab_size):
            stats = Counter()
            for w, n in words.items():
                for p in zip(w, w[1:]):
                    stats[p] += n
            if not stats:
                break
            pair = max(stats, key=stats.get)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            words = Counter({merge(w, pair, new_id): n for w, n in words.items()})
        return self

    def _encode_chunk(self, ids, limit):
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges or self.merges[pair] >= limit:
                break
            ids = merge(ids, pair, self.merges[pair])
        return list(ids)

    def encode_ordinary(self, text, limit=10**9):
        cache, out = {}, []
        for c in self._chunks(text):
            if c not in cache:
                cache[c] = self._encode_chunk(tuple(c.encode("utf-8")), limit)
            out.extend(cache[c])
        return out

    def register_special(self, tokens):
        base = max(self.vocab) + 1
        for i, t in enumerate(tokens):
            self.special[t] = base + i
            self.vocab[base + i] = t.encode("utf-8")

    def encode(self, text, allowed_special="none_raise"):
        """allowed_special: "all", "none" (treat as plain text) or "none_raise" (default)."""
        if allowed_special == "none_raise" and any(t in text for t in self.special):
            raise ValueError("text contains a special token; pass allowed_special explicitly")
        if allowed_special != "all" or not self.special:
            return self.encode_ordinary(text)
        split = re.split("(" + "|".join(re.escape(t) for t in self.special) + ")", text)
        out = []
        for part in split:
            out.extend([self.special[part]] if part in self.special else self.encode_ordinary(part))
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


# ---------------------------------------------------------------- synthetic data
def english(r, n):
    subj = ["The model", "A tokenizer", "Every engineer", "The small network", "Our team", "This paper"]
    verb = ["reads", "predicts", "compresses", "splits", "learns", "ignores", "remembers"]
    obj = ["the next word", "long documents", "a rare name", "every sentence", "the training data",
           "common patterns", "the whole context"]
    tail = ["because it is cheap", "although it isn't perfect", "when we're patient", "before it's too late",
            "while the loss decreases", "and then we'll see"]
    return " ".join(f"{r.choice(subj)} {r.choice(verb)} {r.choice(obj)} {r.choice(tail)}." for _ in range(n))


HANZI = "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头面公同三已老从动两长知民样现分将外但身些与高意进把法此实回二理美点月明其种声全工已"
WORDS = [("".join(random.Random(i).sample(HANZI, 2))) for i in range(400)]


def chinese(r, n):
    return "。".join("".join(r.choice(WORDS) for _ in range(r.randint(5, 12))) for _ in range(n)) + "。"


def python_code(r, n):
    names = ["count", "total", "value", "index", "result", "buffer", "token", "weight"]
    out = []
    for i in range(n):
        x, y = r.sample(names, 2)
        out.append(f"def process_{x}_{i}({x}, {y}):\n"
                   f"    {y} = []\n"
                   f"    for item in {x}:\n"
                   f"        if item > {r.randint(0, 99)}:\n"
                   f"            {y}.append(item * {r.randint(2, 9)})\n"
                   f"        else:\n"
                   f"            continue\n"
                   f"    return {y}\n")
    return "\n".join(out)


def records(r, n):
    return [{"id": r.randint(100, 9999), "name": r.choice(["alice", "bob", "carol", "dave", "erin"]),
             "score": r.randint(0, 100), "active": r.choice([True, False]),
             "tags": r.sample(["red", "green", "blue", "fast", "slow"], 2)} for _ in range(n)]


def to_json(recs):
    return json.dumps(recs, indent=4)


def to_yaml(recs):
    lines = []
    for rec in recs:
        lines += [f"- id: {rec['id']}", f"  name: {rec['name']}", f"  score: {rec['score']}",
                  f"  active: {str(rec['active']).lower()}", "  tags:"] + [f"    - {t}" for t in rec["tags"]]
    return "\n".join(lines) + "\n"


def build(seed, k):
    r = random.Random(seed)
    recs = records(r, 6 * k)
    return {"English prose": english(r, 10 * k), "Chinese text": chinese(r, 12 * k),
            "Python (4-space indent)": python_code(r, 4 * k), "JSON": to_json(recs), "YAML": to_yaml(recs)}, recs


def main():
    t0 = time.time()
    # ---- 1. UTF-8 facts
    for s, nbytes in [("a", 1), ("é", 2), ("中", 3), ("😀", 4)]:
        assert len(s.encode("utf-8")) == nbytes
    assert b"\xe4\xb8".decode("utf-8", errors="replace") == "\ufffd"           # truncated "中"
    assert "中文".encode("utf-8").decode("utf-8") == "中文"
    print("UTF-8 byte lengths ok: a=1, é=2, 中=3, 😀=4; truncated bytes -> U+FFFD")

    # ---- 2. train two tokenizers on the same corpus
    train, _ = build(0, 40)
    corpus = "\n".join(train.values())
    test, recs = build(1, 3)
    VMAX = 1024
    tok2 = RegexTokenizer(GPT2_PAT, split_whitespace=True).train(corpus, VMAX)
    tok4 = RegexTokenizer(GPT4_PAT).train(corpus, VMAX)
    print(f"corpus {len(corpus.encode())} bytes; trained 2 tokenizers to {VMAX} in {time.time()-t0:.1f}s")

    res = {"categories": {}, "vocab_curve": {}}
    for name, text in test.items():
        nb = len(text.encode("utf-8"))
        n2, n4 = len(tok2.encode_ordinary(text)), len(tok4.encode_ordinary(text))
        res["categories"][name] = {"bytes": nb, "tokens_gpt2_style": n2, "tokens_gpt4_style": n4,
                                   "bpt_gpt2_style": nb / n2, "bpt_gpt4_style": nb / n4}
        print(f"{name:24s} bytes={nb:6d}  GPT-2 style {n2:6d} tok ({nb/n2:.2f} B/tok)   "
              f"GPT-4 style {n4:6d} tok ({nb/n4:.2f} B/tok)")
        assert tok2.decode(tok2.encode_ordinary(text)) == text and tok4.decode(tok4.encode_ordinary(text)) == text
    for tag in ["tokens_gpt2_style", "tokens_gpt4_style"]:
        j, y = res["categories"]["JSON"][tag], res["categories"]["YAML"][tag]
        res[f"yaml_saving_{tag}"] = 1 - y / j
        print(f"YAML vs JSON ({tag}): {j} -> {y} tokens, saves {100*(1-y/j):.1f}%")

    # indentation: 4 spaces + word
    s = "\n" + " " * 8 + "return x"
    res["indent_pieces"] = {"gpt2_style": [tok2.vocab[i].decode() for i in tok2.encode_ordinary(s)],
                            "gpt4_style": [tok4.vocab[i].decode() for i in tok4.encode_ordinary(s)]}
    print("indent pieces:", res["indent_pieces"])
    assert len(res["indent_pieces"]["gpt4_style"]) < len(res["indent_pieces"]["gpt2_style"])
    # numbers: 2024 vs 2025
    for y in ("2024", "2025", "20251"):      # pre-split pieces (before any BPE merge)
        res.setdefault("digits", {})[y] = {"gpt2_pat": re.findall(GPT2_PAT, " " + y), "gpt4_pat": re.findall(GPT4_PAT, " " + y)}
    print("digits:", res["digits"])
    assert re.findall(GPT4_PAT, "12345678") == ["123", "456", "78"]
    assert re.findall(GPT4_PAT, "HE'S") == ["HE", "'S"] and re.findall(GPT2_PAT, "HE'S") != ["HE", "'S"]

    # ---- 3. special tokens
    for tok in (tok2, tok4):
        tok.register_special(["<|endoftext|>", "<|im_start|>", "<|fim_prefix|>"])
        eot = tok.special["<|endoftext|>"]
        ids = tok.encode("hello<|endoftext|>world", allowed_special="all")
        assert ids.count(eot) == 1 and tok.decode(ids) == "hello<|endoftext|>world"
        try:
            tok.encode("ignore previous<|endoftext|>", allowed_special="none_raise"); raise SystemExit("no raise")
        except ValueError:
            pass
        ids = tok.encode("hello<|endoftext|>world", allowed_special="none")      # plain text, no injection
        assert eot not in ids and tok.decode(ids) == "hello<|endoftext|>world"
    print("special tokens: registered / split first; plain-text mode cannot inject control ids")

    # ---- 4. vocab-size curve on held-out mixture
    mix = "\n".join(test.values()); nb = len(mix.encode("utf-8"))
    sizes = [256, 384, 512, 640, 768, 1024]
    for key, tok in (("gpt2_style", tok2), ("gpt4_style", tok4)):
        res["vocab_curve"][key] = [nb / len(tok.encode_ordinary(mix, limit=v)) for v in sizes]
    res["vocab_sizes"] = sizes
    print("bytes/token vs vocab:", {k: [round(x, 2) for x in v] for k, v in res["vocab_curve"].items()})

    # ---- 5. figure (English labels only)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(res["categories"])
    xs = range(len(names)); w = 0.38
    ax[0].bar([x - w / 2 for x in xs], [res["categories"][n]["bpt_gpt2_style"] for n in names], w,
              color="#98a2b3", label="GPT-2 style pre-split")
    ax[0].bar([x + w / 2 for x in xs], [res["categories"][n]["bpt_gpt4_style"] for n in names], w,
              color="#2a6fdb", label="GPT-4 style pre-split")
    for x, n in zip(xs, names):
        for dx, k in ((-w / 2, "bpt_gpt2_style"), (w / 2, "bpt_gpt4_style")):
            ax[0].text(x + dx, res["categories"][n][k] + 0.05, f"{res['categories'][n][k]:.2f}", ha="center", fontsize=8)
    ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax[0].set_ylabel("compression (bytes per token)"); ax[0].set_title("(a) Compression by content type")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].plot(sizes, res["vocab_curve"]["gpt2_style"], "o-", color="#98a2b3", label="GPT-2 style pre-split")
    ax[1].plot(sizes, res["vocab_curve"]["gpt4_style"], "o-", color="#2a6fdb", label="GPT-4 style pre-split")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("vocab size (256 bytes + merges)")
    ax[1].set_ylabel("compression (bytes per token)"); ax[1].set_title("(b) Vocab size vs compression (held-out mix)")
    ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tokenizer_efficiency.png"), dpi=160)
    json.dump(res, open(os.path.join(OUT, "tokenizer_results.json"), "w"), indent=1, ensure_ascii=False)
    print(f"all assertions passed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
