"""Turn raw text into token shards that train_gpt2.py can stream.

Every dataset ends up in the same on-disk format:
    <out>/meta.json             tokenizer name, vocab size, end-of-text id, tokens per shard
    <out>/val_000000.npy        1-D uint16 arrays of token ids (GPT-2's ids fit in 16 bits)
    <out>/train_000000.npy ...
Documents are concatenated into one long stream, each preceded by the <|endoftext|> token,
so the model sees document boundaries and never needs padding.

usage:
  python prepare_data.py shakespeare                      # Tiny Shakespeare, GPT-2 tokenizer (tiktoken)
  python prepare_data.py shakespeare --tokenizer bpe1024  # same text, the BPE-1024 from bpe.py (offline)
  python prepare_data.py fineweb                          # FineWeb-Edu sample-10BT, 100 shards x 100M tokens
  python prepare_data.py fineweb --max_tokens 20000000 --shard_size 10000000   # a small slice to try it out

Needs: numpy; tiktoken for --tokenizer gpt2; datasets for fineweb (pip install tiktoken datasets).
"""
import argparse, json, os, pickle, sys, urllib.request
from multiprocessing import Pool

import numpy as np

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- tokenizers
def gpt2_tokenizer():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")                  # 50257 tokens, the same byte-level BPE as GPT-2
    eot = enc._special_tokens["<|endoftext|>"]           # 50256
    return enc.encode_ordinary, eot, enc.n_vocab


def bpe1024_tokenizer(train_text, path):
    """Our own BPE from bpe.py, trained on the training text only (no special tokens)."""
    from bpe import BPE
    if os.path.exists(path):
        tok = pickle.load(open(path, "rb"))
    else:
        tok = BPE().train(train_text, 1024)
        pickle.dump(tok, open(path, "wb"))
    return tok.encode, None, 1024


def to_uint16(ids):
    a = np.asarray(ids, dtype=np.int64)
    assert (0 <= a).all() and (a < 2 ** 16).all(), "token ids must fit in uint16"
    return a.astype(np.uint16)


def write_meta(out, **kw):
    json.dump(kw, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(kw, indent=1))


# ---------------------------------------------------------------- Tiny Shakespeare
def prepare_shakespeare(args):
    path = os.environ.get("DATA", "/tmp/data/shakespeare.txt")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    text = open(path, encoding="utf-8").read()
    split = int(0.9 * len(text))                         # split by position: the last 10% is validation
    train_text, val_text = text[:split], text[split:]

    if args.tokenizer == "gpt2":
        encode, eot, vocab = gpt2_tokenizer()
        tok_file = None
    else:
        tok_file = os.path.join(args.out, "bpe1024.pkl")
        encode, eot, vocab = bpe1024_tokenizer(train_text, tok_file)

    n = {}
    for name, part in (("val", val_text), ("train", train_text)):
        ids = ([eot] if eot is not None else []) + encode(part)   # one document per split
        np.save(os.path.join(args.out, f"{name}_000000.npy"), to_uint16(ids))
        n[name] = len(ids)
    write_meta(args.out, dataset="shakespeare", tokenizer=args.tokenizer, tokenizer_file=tok_file and os.path.basename(tok_file),
               vocab_size=vocab, eot=eot, chars={"train": len(train_text), "val": len(val_text)},
               tokens=n)


# ---------------------------------------------------------------- FineWeb-Edu
_encode = _eot = None


def _init_worker():
    global _encode, _eot
    _encode, _eot, _ = gpt2_tokenizer()


def _tokenize_doc(doc):
    return to_uint16([_eot] + _encode(doc["text"]))      # <|endoftext|> marks the start of every document


def prepare_fineweb(args):
    """Stream FineWeb-Edu, tokenize in parallel, and cut the token stream into fixed-size shards.

    Shard 0 is the validation split; all later shards are training data (as in build-nanogpt).
    A document that crosses a shard boundary is split: its tail starts the next shard.
    """
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    S = args.shard_size
    buf = np.empty(S, dtype=np.uint16)
    fill, shard, total = 0, 0, 0
    with Pool(max(1, os.cpu_count() - 1), initializer=_init_worker) as pool:
        for toks in pool.imap(_tokenize_doc, ds, chunksize=16):
            while len(toks):
                k = min(S - fill, len(toks))
                buf[fill:fill + k] = toks[:k]
                fill, toks, total = fill + k, toks[k:], total + k
                if fill == S:
                    name = "val" if shard == 0 else "train"
                    np.save(os.path.join(args.out, f"{name}_{shard:06d}.npy"), buf)
                    print(f"wrote {name}_{shard:06d}.npy ({total:,} tokens so far)", flush=True)
                    shard, fill = shard + 1, 0
            if args.max_tokens and total >= args.max_tokens:   # checked per document, so it overshoots a little
                break
    if fill and shard > 0:                                # the leftover becomes a last, shorter shard
        np.save(os.path.join(args.out, f"train_{shard:06d}.npy"), buf[:fill])
        shard += 1
    _, eot, vocab = gpt2_tokenizer()
    write_meta(args.out, dataset="fineweb-edu/sample-10BT", tokenizer="gpt2", tokenizer_file=None,
               vocab_size=vocab, eot=eot, shard_size=S, shards=shard, tokens_total=total)
    # Leaving the streaming dataset mid-iteration can hang pyarrow's thread pool at interpreter exit.
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["shakespeare", "fineweb"])
    p.add_argument("--tokenizer", choices=["gpt2", "bpe1024"], default="gpt2")
    p.add_argument("--out", default=None, help="default: code/data/<dataset>_<tokenizer>")
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--max_tokens", type=int, default=0, help="stop early (fineweb only); 0 = everything")
    args = p.parse_args()
    args.out = args.out or os.path.join(HERE, "..", "data", f"{args.dataset}_{args.tokenizer}")
    os.makedirs(args.out, exist_ok=True)
    {"shakespeare": prepare_shakespeare, "fineweb": prepare_fineweb}[args.dataset](args)
