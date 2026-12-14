"""Tiny made-up models of many families: reading one layer at a time must give the same answer as transformers itself."""
import os, sys, tempfile, shutil, traceback, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); warnings.filterwarnings("ignore")
import tany, torch
from transformers import AutoConfig, AutoModelForCausalLM
SMALL = dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
FAMILIES = {"llama": {}, "mistral": dict(sliding_window=16), "qwen2": {}, "qwen3": {}, "gemma": {}, "gemma2": dict(query_pre_attn_scalar=32, sliding_window=16), "gemma3_text": dict(query_pre_attn_scalar=32, sliding_window=16),
            "phi3": {}, "granite": {}, "olmo2": {}, "olmo3": {}, "smollm3": {}, "ministral3": {}, "lfm2": {}, "qwen3_5_text": {}, "qwen3_moe": dict(moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True), "olmoe": dict(intermediate_size=64, num_experts=8, num_experts_per_tok=2),"gpt_neox": {}, "gpt2": dict(n_embd=128, n_layer=4, n_head=4, n_positions=512)}


def make(kind, folder, **more):
    kw = {**SMALL, **FAMILIES[kind], **more}; cfg = AutoConfig.for_model(kind, **kw); torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in m.parameters(): p.add_(torch.randn_like(p.float()).to(p.dtype) * .05 * (p.ndim > 1))
    m.save_pretrained(folder); return m


if __name__ == "__main__":
    from tany import hf
    good = 0; which = sys.argv[1:] or list(FAMILIES)
    for kind in which:
        d = tempfile.mkdtemp()
        try:
            ref = make(kind, d).cuda(); ids = torch.randint(3, 512, (2, 48)); z0 = ref(ids.cuda(), use_cache=False).logits.float(); del ref
            M = hf.Model(d)
            with torch.no_grad():
                h, calls = M.start(ids); g = None
                for i in range(M.NL):
                    M.load(i)
                    if i == 0: g = M.groups(0, h, calls[0])
                    h = M.layer(i, h, calls[i]); M.drop(i)
                z = M.finish(h.reshape(-1, h.shape[-1])).view(z0.shape); e = (z - z0).abs().max().item()
            left = [n for n, p in M.real[0].named_parameters() if p.ndim > 1 and not any(n.startswith(x) for q in g for x in q)]
            good += e < 1e-3; print(f"{kind:14s} {'ok ' if e < 1e-3 else 'BAD'} largest difference {e:.1e}  tied {M.tied}  groups {g}" + (f"  NOT CODED {left}" if left else ""), flush=True)
        except Exception as x: print(f"{kind:14s} FAILED {type(x).__name__}: {str(x)[:300]}"); len(which) == 1 and traceback.print_exc()
        shutil.rmtree(d, ignore_errors=True)
    print(good, "of", len(which), "families read correctly")
