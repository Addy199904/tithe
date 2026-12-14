"""Mixture-of-experts models, tiny and made up: what the compressor learns about every expert.

The counts must add up to words x experts per word, and the REAP scores (router weight x size of the expert's output,
averaged over the words that reach it) must match a direct calculation with transformers' own fused experts.
"""
import os
import shutil
import sys
import tempfile
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
warnings.filterwarnings("ignore")
import tany  # noqa: F401, sets up the library path
import torch
from transformers import AutoModelForCausalLM

import families
from pipeline import tokenizer
from tany import steps

WIDER = dict(hidden_size=256, num_attention_heads=8, intermediate_size=256, moe_intermediate_size=256)      # for the size forecast: with 64-wide experts the fixed part of every packed matrix dominates


def direct(folder, ids, batch):
    """Count and REAP score of every expert, straight from transformers' model."""
    m = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, use_kernels=False).cuda().eval()
    c, k = m.config, m.config.num_experts_per_tok
    count = torch.zeros(c.num_hidden_layers, c.num_experts, device="cuda", dtype=torch.float64)
    reap = torch.zeros_like(count)

    def see(l):
        def hook(mod, a):
            h = a[0].reshape(-1, a[0].shape[-1])
            p = torch.softmax(torch.nn.functional.linear(h, mod.gate.weight), -1, dtype=torch.float)
            w, i = p.topk(k, -1)
            if c.norm_topk_prob:
                w = w / w.sum(-1, keepdim=True)
            w = w.to(h.dtype)
            E = mod.experts
            for e in range(c.num_experts):
                tok, pos = torch.where(i == e)
                g, u = torch.nn.functional.linear(h[tok], E.gate_up_proj[e]).chunk(2, -1)
                y = torch.nn.functional.linear(E.act_fn(g) * u, E.down_proj[e])
                count[l, e] += len(tok)
                reap[l, e] += (w[tok, pos].float() * y.float().norm(dim=-1)).sum()
        return hook
    hooks = [x.mlp.register_forward_pre_hook(see(l)) for l, x in enumerate(m.model.layers)]
    with torch.no_grad():
        for j in range(0, len(ids), batch):
            m(input_ids=ids[j:j + batch].cuda(), use_cache=False)
    for x in hooks:
        x.remove()
    return count.cpu(), (reap / count.clamp(min=1)).cpu()


def one(kind):
    d = tempfile.mkdtemp(prefix="tany-moe-")
    j = None
    try:
        families.make(kind, d, vocab_size=1216, max_position_embeddings=2048)
        tokenizer(d)
        j = steps.Job(d, say=lambda *a, **k: None)
        shutil.rmtree(j.dir)
        os.makedirs(j.dir)
        j.amount = .04
        S = j.measure()
        f = j.prepare()["fit"]
        ids = f["ids"][~f["held"]].long()
        k = families.FAMILIES[kind]["num_experts_per_tok"]
        count, reap = direct(d, ids, max(1, min(8, 32768 // 128)))
        got = torch.stack([x["count"] for x in S["moe"]]).double()
        score = torch.stack([x["reap"] for x in S["moe"]]).double()
        words = [x["words"] for x in S["moe"]]
        add_up = all(int(got[l].sum()) == words[l] * k for l in range(len(words))) and words[0] == ids.numel()
        moved = (got - count).abs().sum().item() / count.sum().item()        # 16-bit rounding can swap a near tie
        err = ((score - reap).abs() / reap.clamp(min=1e-9)).max().item()
        ok = add_up and moved < .002 and err < .02
        print(f"{kind:10s} {'ok ' if ok else 'BAD'} {words[0]} words x {k} = {int(got[0].sum())} choices per layer, "
              f"{100 * moved:.2f}% of choices differ from transformers, REAP scores within {100 * err:.2f}%; "
              f"layer 0 counts {got[0].int().tolist()}", flush=True)
        return ok & cutting(j, S, ids[:4], kind)
    except Exception as x:
        print(f"{kind:10s} FAILED {type(x).__name__}: {str(x)[:400]}", flush=True)
        traceback.print_exc()
        return False
    finally:
        if j:
            shutil.rmtree(j.dir, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)


def cutting(j, S, ids, kind):
    """0% removed changes nothing; with 50% removed the router never picks a removed expert."""
    from tany.hf import Model
    M = Model(j.model)
    m = M.whole()
    with torch.no_grad():
        z0 = m(input_ids=ids.cuda(), use_cache=False).logits.float()
        M.cut(j.kept(S, 0) or [list(range(len(x["reap"]))) for x in S["moe"]])
        z1 = m(input_ids=ids.cuda(), use_cache=False).logits.float()
        keep = j.kept(S, .5)
        M.cut(keep)
        boxes = [M.experts(u)[1] for u in range(M.NL)]
        for b in boxes:
            b.tally = {}
        z2 = m(input_ids=ids.cuda(), use_cache=False).logits.float()
        count = [b.tally["count"].cpu() for b in boxes]
        M.cut(None)
        z3 = m(input_ids=ids.cuda(), use_cache=False).logits.float()
    E = len(count[0])
    gone = sum(int(c[[e for e in range(E) if e not in k]].sum()) for c, k in zip(count, keep))
    best = all(set(k) == set(S["moe"][u]["reap"].argsort(descending=True)[:E // 2].tolist()) for u, k in enumerate(keep))
    same, back, changed = (z1 - z0).abs().max().item(), (z3 - z0).abs().max().item(), (z2 - z0).abs().max().item()
    ok = same == 0 and back == 0 and gone == 0 and best and changed > 0 and all(len(k) == E // 2 for k in keep)
    print(f"{'':10s} {'ok ' if ok else 'BAD'} cutting: 0% removed changes the scores by {same:.1e}, all experts again by {back:.1e}; "
          f"50% removed: {len(keep[0])} of {E} experts stay (the highest REAP scores: {best}), removed ones chosen {gone} times, "
          f"scores change by up to {changed:.2f}", flush=True)
    return ok


def writing(kind):
    """Compressed with 0% and 50% of the experts removed: the file must hold exactly the coded experts, renumbered, and the router rows
    of the kept ones."""
    import json
    import numpy as np
    from tany.codec import container, pack
    from tany.hf import Model
    d = tempfile.mkdtemp(prefix="tany-moe-")
    j = ok = None
    try:
        families.make(kind, d, vocab_size=1216, max_position_embeddings=2048, **WIDER)
        tokenizer(d)
        j = steps.Job(d, say=lambda *a, **k: None)
        shutil.rmtree(j.dir)
        os.makedirs(j.dir)
        j.amount, ok = .04, True
        for remove, times in ((0, 3.5), (.25, 3.5), (.5, 3.5)):          # removing experts: the same size has more bits for the rest
            j.remove = remove
            want = j.compress(times)["bytes"]
            out = os.path.join(d, f"x{remove}.tithe")
            size = j.write(out, tuned=False)
            r, M = container.Reader(out), Model(d)
            S = j.load("sensitivity.pt")
            keep = j.kept(S) or [list(range(M.moe["experts"]))] * M.NL
            moe, cfg = r.meta["moe"], json.loads(bytes(r["F/config.json"]).decode("utf-8"))
            exact, worst, groups, rows = True, 0.0, 0, True
            for l in range(M.NL):
                L, coded = M.load(l), j.load(f"core/{l}.pt")["out"]
                for k, ((p, s), g) in enumerate(zip(coded, r.meta["groups"][l])):
                    a = pack.Mat(pack.get(r, f"{l}.{k}")).dense16()
                    exact &= torch.equal(a, pack.Mat(p).dense16())
                    o = 0
                    for n, m, n2 in zip(s["names"], s["sizes"], g["names"]):          # original number in the model, new number in the file
                        e = steps.expert(n)
                        exact &= e is None or n2 == n.replace(f".experts.{e}.", f".experts.{keep[l].index(e)}.")
                        if e is not None:          # the decoded expert is its own original, not a neighbour: errors relative to each
                            other = keep[l][(keep[l].index(e) + 1) % len(keep[l])]
                            rel = lambda w: ((a[o:o + m].float() - w).pow(2).sum() / w.pow(2).sum()).item()
                            mine, theirs = rel(L.get_submodule(n).weight.float()), rel(L.get_submodule(n.replace(f".experts.{e}.", f".experts.{other}.")).weight.float())
                            worst = max(worst, mine / theirs)            # a wrong number gives about 1
                        o += m
                    groups += 1
                gate, _ = M.experts(l)
                name = next(f"{M.lname}.{l}.{n}.weight" for n, x in M.real[l].named_modules() if x is gate)
                stored = torch.from_numpy(np.array(r["R/" + name])).view(torch.bfloat16)
                rows &= torch.equal(stored.cuda(), gate.weight[torch.tensor(keep[l])])
                M.drop(l)
            n = len(keep[0])
            near = size / want - 1
            good = abs(near) < .05 and exact and rows and worst < .5 and moe["kept"] == keep and cfg.get("num_experts", cfg.get("num_local_experts")) == n and len(moe["count"][0]) == n
            print(f"{'':10s} {'ok ' if good else 'BAD'} file with {100 * remove:.0f}% removed, {times:g}x: {size / 1e3:.0f} kB, forecast {want / 1e3:.0f} kB ({100 * near:+.1f}%), {n} experts per layer, "
                  f"{groups} matrices read back exactly: {exact}, router rows of the kept experts: {rows}, "
                  f"each expert at least {1 / max(worst, 1e-9):.0f} times closer to its own original than to a neighbour", flush=True)
            r.mm.close()
            r.f.close()
            ok &= good
        return ok
    except Exception as x:
        print(f"{kind:10s} FAILED {type(x).__name__}: {str(x)[:400]}", flush=True)
        traceback.print_exc()
        return False
    finally:
        if j:
            shutil.rmtree(j.dir, ignore_errors=True)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["olmoe", "qwen3_moe"]
    r = [one(k) and writing(k) for k in which]
    print(sum(r), "of", len(r), "MoE models measured, cut and written correctly")
