"""Does a model larger than the RAM work? Writes a made-up Llama-style model with 7B-sized layers to disk, runs the
statistics over a few texts, compresses one layer, and reports the most memory this program reserved. Deletes the model afterwards.

    python tests/big.py [layers] [folder]        48 layers = 17 GB
    TITHE_BIG=qwen7 python tests/big.py 8         Qwen2.5 7B layers instead (3584 x 18944, q/k/v with bias): 8 layers = 3.8 GB
"""
import ctypes
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import tany  # noqa: F401
import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from pipeline import tokenizer
from tany import card, steps

QWEN7 = os.environ.get("TITHE_BIG") == "qwen7"       # the widest layers this laptop is asked to compress (13 December)
D, FF, V = (3584, 18944, 1216) if QWEN7 else (4096, 11008, 1216)
HEADS, KV = (28, 4) if QWEN7 else (32, 8)


def build(d, n):
    cfg = AutoConfig.for_model("qwen2" if QWEN7 else "llama", vocab_size=V, hidden_size=D, intermediate_size=FF, num_hidden_layers=n, num_attention_heads=HEADS, num_key_value_heads=KV, max_position_embeddings=4096, tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg.architectures = ["Qwen2ForCausalLM" if QWEN7 else "LlamaForCausalLM"]
    cfg.save_pretrained(d)
    g = torch.Generator("cuda").manual_seed(0)
    r = lambda *s: (torch.randn(*s, device="cuda", generator=g) * .6 / D ** .5).to(torch.bfloat16).cpu()
    one = lambda: torch.ones(D, dtype=torch.bfloat16)
    for l in range(n):
        p = f"model.layers.{l}."
        kv = D // HEADS * KV
        bias = {p + f"self_attn.{k}_proj.bias": (torch.randn(o) * .02).to(torch.bfloat16) for k, o in (("q", D), ("k", kv), ("v", kv))} if QWEN7 else {}
        save_file({**bias, p + "self_attn.q_proj.weight": r(D, D), p + "self_attn.k_proj.weight": r(kv, D), p + "self_attn.v_proj.weight": r(kv, D), p + "self_attn.o_proj.weight": r(D, D), p + "mlp.gate_proj.weight": r(FF, D), p + "mlp.up_proj.weight": r(FF, D), p + "mlp.down_proj.weight": r(D, FF),
                   p + "input_layernorm.weight": one(), p + "post_attention_layernorm.weight": one()}, os.path.join(d, f"model-{l:03d}.safetensors"), metadata=dict(format="pt"))
    save_file({"model.embed_tokens.weight": r(V, D) * 60, "lm_head.weight": r(V, D) * 4, "model.norm.weight": one()}, os.path.join(d, "model-end.safetensors"), metadata=dict(format="pt"))


class Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in ("peakws", "ws", "a", "b", "c", "d", "commit", "peakcommit", "private")]


def most_memory():
    """Most memory this program had reserved, in GB. Windows counts graphics memory, too, but not file contents that it keeps as a cache."""
    c = Counters()
    c.cb = ctypes.sizeof(c)
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peakcommit / 1e9


if __name__ == "__main__":
    n, d = int(sys.argv[1]) if len(sys.argv) > 1 else 48, sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "work", "big-test-model")
    os.makedirs(d)
    j = None
    try:
        t = time.time()
        build(d, n)
        tokenizer(d)
        print(f"made-up model: {sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e9:.1f} GB on disk, {time.time() - t:.0f} s; before the test this program had reserved {most_memory():.1f} GB", flush=True)
        j = steps.Job(d)
        j.amount = .012
        S = j.measure()
        print(f"statistics done, most memory reserved: {most_memory():.1f} GB, {torch.cuda.max_memory_allocated() / 1e9:.2f} of it on the card", flush=True)
        torch.cuda.reset_peak_memory_stats()
        from tany.hf import Model
        M = Model(d)
        t = time.time()
        o = j.layer(M, S, n // 2, 1e-11)
        print(f"one layer compressed to {8 * sum(s['bytes'] for _, s in o) / sum(s['n'] for _, s in o):.2f} bits per weight in {time.time() - t:.0f} s; most memory reserved: {most_memory():.1f} GB, {torch.cuda.max_memory_allocated() / 1e9:.2f} of it on the card. Free RAM now {card.ram_free() / 1e9:.1f} GB")
    finally:
        if j:
            shutil.rmtree(j.dir, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)
        print("made-up model deleted:", not os.path.exists(d))
