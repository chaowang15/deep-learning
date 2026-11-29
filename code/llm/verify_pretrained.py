"""Check gpt2.py against the official GPT-2 124M weights (needs network + `pip install transformers`).

1. load the weights into our GPT and into Hugging Face's GPT2LMHeadModel;
2. compare the logits on a prompt (should agree to ~1e-4);
3. sample a few continuations with our generate().
Prints a JSON summary; on a laptop CPU it takes about a minute.
"""
import json, sys, time

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from gpt2 import GPT, count_params

t0 = time.time()
torch.manual_seed(42)
ours = GPT.from_pretrained("gpt2").eval()
hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
tok = GPT2TokenizerFast.from_pretrained("gpt2")

prompt = "Hello, I'm a language model,"
ids = torch.tensor([tok.encode(prompt)])
with torch.no_grad():
    a, _ = ours(ids)
    b = hf(ids).logits
res = {
    "params": count_params(ours),
    "prompt_tokens": tok.convert_ids_to_tokens(ids[0]),
    "max_abs_logit_diff": (a - b).abs().max().item(),
    "same_argmax": bool((a.argmax(-1) == b.argmax(-1)).all()),
}
# loss of the model on a short well-known passage (sanity check: should be ~3-4 nats/token)
text = ("The quick brown fox jumps over the lazy dog. "
        "It was the best of times, it was the worst of times, it was the age of wisdom.")
x = torch.tensor([tok.encode(text)])
with torch.no_grad():
    _, loss = ours(x[:, :-1], x[:, 1:])
res["passage_loss"] = loss.item()

g = torch.Generator().manual_seed(42)
out = ours.generate(ids.repeat(4, 1), 30, temperature=1.0, top_k=50, generator=g)
res["samples"] = [tok.decode(o) for o in out]
res["seconds"] = time.time() - t0
print(json.dumps(res, ensure_ascii=False, indent=1))
