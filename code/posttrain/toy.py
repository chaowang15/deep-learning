"""A tiny, fully checkable world for post-training experiments.

Three skills, each with a checker:
  add      347+128=475
  reverse  reverse(abcd)=dcba
  sort     sort(dcab)=abcd
Pretraining text writes them mostly in a raw "fact" syntax, plus some plain "Q: ... A: ..." lines
(like questions and answers on web pages). Chat data (SFT, DPO) asks for the same skills inside a
chat template with special tokens, so the base model knows the skills but not the chat format. Character-level tokenizer plus three special tokens.
"""
import random
import string

SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>"]
CHARS = sorted(set(string.ascii_lowercase + string.ascii_uppercase + string.digits + " +=()?.,:'\n"))
ITOS = SPECIAL + CHARS
STOI = {s: i for i, s in enumerate(ITOS)}
USER, ASSISTANT, END = (STOI[s] for s in SPECIAL)
VOCAB = len(ITOS)


def encode(text):
    """Characters to ids; special tokens are matched first."""
    ids, i = [], 0
    while i < len(text):
        for s in SPECIAL:
            if text.startswith(s, i):
                ids.append(STOI[s])
                i += len(s)
                break
        else:
            ids.append(STOI[text[i]])
            i += 1
    return ids


def decode(ids):
    return "".join(ITOS[i] for i in ids)


# ---------- skills ----------
def sample_task(rng, kind=None):
    kind = kind or rng.choice(["add", "reverse", "sort"])
    if kind == "add":
        a, b = rng.randint(0, 999), rng.randint(0, 999)
        return kind, (a, b), str(a + b)
    w = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 8)))
    return kind, (w,), (w[::-1] if kind == "reverse" else "".join(sorted(w)))


def fact(kind, args, ans):
    if kind == "add":
        return f"{args[0]}+{args[1]}={ans}"
    return f"{kind}({args[0]})={ans}"


QUESTIONS = {
    "add": ["What is {0} plus {1}?", "Add {0} and {1}.", "Compute {0} + {1}.", "What's the sum of {0} and {1}?"],
    "reverse": ["Reverse the word {0}.", "What is {0} spelled backwards?", "Write {0} in reverse order."],
    "sort": ["Sort the letters of {0}.", "Put the letters of {0} in alphabetical order.", "Sort {0}."],
}
ANSWERS = {
    "add": "{0} + {1} = {ans}.",
    "reverse": "The reverse of {0} is {ans}.",
    "sort": "Sorted, {0} becomes {ans}.",
}


def question(rng, kind, args):
    return rng.choice(QUESTIONS[kind]).format(*args)


def answer(kind, args, ans):
    return ANSWERS[kind].format(*args, ans=ans)


def extract(kind, args, reply):
    """The model's final answer from a reply, or None if the reply does not have the expected shape."""
    head = ANSWERS[kind].format(*args, ans="\0").split("\0")[0]
    if not reply.startswith(head):
        return None
    rest = reply[len(head):]
    return rest[:-1] if rest.endswith(".") else None


def is_correct(kind, args, ans, reply):
    return extract(kind, args, reply) == ans


def pretrain_text(n_lines, seed, qa_frac=0.3, exclude=()):
    """Raw pretraining text. Most lines are bare facts; a fraction are plain Q/A text, the way web
    pages contain questions and answers. No chat template and no special tokens appear here."""
    rng = random.Random(seed)
    lines = []
    while len(lines) < n_lines:
        k, a, ans = sample_task(rng)
        if (k, a) in exclude:          # test tasks never appear in any training data
            continue
        if rng.random() < qa_frac:
            lines.append(f"Q: {question(rng, k, a)} A: {answer(k, a, ans)}")
        else:
            lines.append(fact(k, a, ans))
    return "\n".join(lines) + "\n"


def held_out(seed=123, n=300):
    """Test tasks; the same (kind, args) never appears in training data (checked by the callers)."""
    rng = random.Random(seed)
    return [sample_task(rng, k) for k in ["add", "reverse", "sort"] for _ in range(n // 3)]
