"""Offline source experiments; execute from any directory, no pretrained weights needed."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_CACHE", str(HERE / "artifacts" / "datasets"))


def environment():
    versions = {}
    for name in ("torch", "transformers", "datasets", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return {"python": sys.version.split()[0], "executable": sys.executable, "packages": versions}


def tokenizer():
    return AutoTokenizer.from_pretrained(str(ROOT / "model"), local_files_only=True)


def make_model(moe=False):
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=2,
                          num_attention_heads=8, num_key_value_heads=4,
                          max_position_embeddings=256, flash_attn=False,
                          use_moe=moe, num_experts=4, num_experts_per_tok=1)
    return MiniMindForCausalLM(config).to(DEVICE)


def tokens():
    tok = tokenizer()
    text = "你好，MiniMind！"
    ids = tok.encode(text, add_special_tokens=False)
    assert tok.decode(ids) == text
    assert max(ids) < 6400
    messages = [{"role": "user", "content": "你好"}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, open_thinking=False)
    print("text:", text, "\nids:", ids, "\nchat prompt:\n", prompt)
    return {"vocab_size": len(tok), "ids": ids,
            "special_ids": {n: getattr(tok, n + "_token_id") for n in ("bos", "eos", "pad")}}


def data():
    tok = tokenizer()
    pre = PretrainDataset(str(HERE / "data/pretrain.jsonl"), tok, max_length=64)
    x, y = pre[0]
    assert torch.equal(y[x != tok.pad_token_id], x[x != tok.pad_token_id])
    assert (y[x == tok.pad_token_id] == -100).all()
    sft = SFTDataset(str(HERE / "data/sft.jsonl"), tok, max_length=128)
    sx, sy = sft[0]
    valid = sy != -100
    assert valid.any() and (~valid).any()
    supervised = tok.decode(sy[valid].tolist())
    assert "北京" in supervised and "中国的首都" not in supervised
    dpo_ds = DPODataset(str(HERE / "data/dpo.jsonl"), tok, max_length=128)
    pair = dpo_ds[0]
    assert torch.equal(pair["x_chosen"][1:], pair["y_chosen"][:-1])
    assert pair["mask_chosen"].any()
    print("Pretrain input:", x[:20].tolist(), "\nPretrain labels:", y[:20].tolist())
    print("SFT supervised text:", repr(supervised))
    print("位置 | 当前输入 ID | 下一位置目标 ID；-100 表示不计 loss")
    for i in range(min(36, sx.numel() - 1)):
        print(f"{i:3} | {sx[i].item():5} | {sy[i+1].item():5}")
    return {"pretrain_shape": list(x.shape), "sft_supervised_tokens": int(valid.sum()),
            "sft_supervised_text": supervised, "dpo_x_shape": list(pair["x_chosen"].shape)}


def forward():
    model = make_model().eval()
    x = torch.tensor([[1, 100, 200, 2, 0]], device=DEVICE)
    labels = x.clone()
    labels[x == 0] = -100
    with torch.no_grad():
        out = model(x, labels=labels)
        manual = F.cross_entropy(out.logits[:, :-1].reshape(-1, 6400), labels[:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(out.loss, manual)
    assert out.logits.shape == (1, 5, 6400)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    shapes = {"input": list(x.shape), "hidden": list(out.hidden_states.shape),
              "logits": list(out.logits.shape), "loss": out.loss.item()}
    print(shapes)
    return shapes


def causal():
    model = make_model().eval()
    a = torch.tensor([[1, 10, 20, 30, 40]], device=DEVICE)
    b = a.clone()
    b[:, 3:] = torch.tensor([300, 400], device=DEVICE)
    with torch.no_grad():
        left, right = model(a).logits, model(b).logits
    torch.testing.assert_close(left[:, :3], right[:, :3], atol=1e-6, rtol=1e-5)
    assert (left[:, 3:] - right[:, 3:]).abs().max() > 1e-5
    return {"prefix_max_error": (left[:, :3] - right[:, :3]).abs().max().item(),
            "suffix_changed": True}


def cache():
    model = make_model().eval()
    x = torch.tensor([[1, 10, 20, 30, 40]], device=DEVICE)
    with torch.no_grad():
        full = model(x).logits[:, -1]
        prefix = model(x[:, :-1], use_cache=True)
        step = model(x[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
    torch.testing.assert_close(full, step.logits[:, -1], atol=2e-5, rtol=2e-4)
    args = dict(max_new_tokens=6, do_sample=False, top_k=0, top_p=1.0, temperature=1.0, eos_token_id=None)
    with_cache = model.generate(x, use_cache=True, **args)
    no_cache = model.generate(x, use_cache=False, **args)
    assert torch.equal(with_cache, no_cache)
    return {"cache_shape_per_layer": list(step.past_key_values[0][0].shape),
            "logit_max_error": (full - step.logits[:, -1]).abs().max().item(),
            "greedy_sequences_equal": True}


def train():
    model = make_model()
    tok = tokenizer()
    ids = tok.encode("北京是中国的首都。", add_special_tokens=False)
    x = torch.tensor([[tok.bos_token_id] + ids + [tok.eos_token_id]], device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    before = model(x, labels=x).loss.item()
    weight_before = model.lm_head.weight.detach().clone()
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, labels=x).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = model(x, labels=x).loss.item()
        expected = model(x).logits
    assert after < before * 0.7, (before, after)
    assert not torch.equal(weight_before, model.lm_head.weight)
    with tempfile.TemporaryDirectory(prefix="minimind-lab-") as tmp:
        path = Path(tmp) / "checkpoint.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 30}, path)
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        restored = make_model().eval()
        restored.load_state_dict(saved["model"])
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.003)
        restored_optimizer.load_state_dict(saved["optimizer"])
        with torch.no_grad():
            torch.testing.assert_close(expected, restored(x).logits)
        restored_optimizer.zero_grad(set_to_none=True)
        resumed_loss = restored(x, labels=x).loss
        resumed_loss.backward()
        restored_optimizer.step()
        assert torch.isfinite(resumed_loss)
    result = {"steps": 30, "loss_before": before, "loss_after": after,
              "weights_changed": True, "reload_logits_equal": True, "resume_step_finite": True}
    print(result)
    return result


def lora():
    from model.model_lora import apply_lora
    model = make_model().eval()
    x = torch.tensor([[1, 10, 20, 2]], device=DEVICE)
    with torch.no_grad():
        before = model(x).logits.clone()
    apply_lora(model, rank=4)
    with torch.no_grad():
        torch.testing.assert_close(before, model(x).logits)
    for name, p in model.named_parameters():
        p.requires_grad_("lora" in name)
    targets = [name for name, module in model.named_modules() if hasattr(module, "lora")]
    assert len(targets) == 4
    base = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    adapters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(adapters, lr=0.01)
    model(x, labels=x).loss.backward()
    optimizer.step()
    for name, p in model.named_parameters():
        if name in base:
            assert torch.equal(p, base[name]), name
    assert any(module.B.weight.abs().sum() > 0 for name, module in model.named_modules() if name.endswith(".lora"))
    return {"targets": targets, "trainable_params": sum(p.numel() for p in adapters),
            "base_unchanged": True, "adapter_changed": True}


def moe():
    model = make_model(moe=True).train()
    x = torch.tensor([[1, 10, 20, 2]], device=DEVICE)
    out = model(x, labels=x)
    (out.loss + out.aux_loss).backward()
    gates = [layer.mlp.gate.weight.grad for layer in model.model.layers]
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in gates)
    return {"logits": list(out.logits.shape), "aux_loss": out.aux_loss.item(),
            "router_grad_norms": [g.norm().item() for g in gates]}


def dpo():
    from trainer.train_dpo import dpo_loss
    ref = torch.tensor([[-2.0, -3.0], [-2.0, -3.0]], device=DEVICE)
    policy = ref.clone().requires_grad_(True)
    mask = torch.ones_like(ref)
    initial = dpo_loss(ref, policy, mask, beta=0.15)
    initial.backward()
    assert (policy.grad[0] < 0).all() and (policy.grad[1] > 0).all()
    better = ref.clone()
    better[0] += 0.5
    improved = dpo_loss(ref, better, mask, beta=0.15)
    assert improved < initial
    rewards = torch.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]], device=DEVICE)
    advantages = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, unbiased=False, keepdim=True) + 1e-4)
    assert torch.equal(advantages[1], torch.zeros_like(advantages[1]))
    return {"dpo_initial": initial.item(), "dpo_improved": improved.item(),
            "policy_logprob_grad": policy.grad.tolist(), "group_advantages": advantages.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    labs = {f.__name__: f for f in (tokens, data, forward, causal, cache, train, lora, moe, dpo)}
    parser.add_argument("experiment", choices=["env", "all", *labs])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = {"environment": environment(), "device": args.device, "experiments": {}}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    report["source_commit"] = git.stdout.strip()
    if args.experiment != "env":
        # Keep the upstream Windows import order: pyarrow/datasets before torch.
        import datasets
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        from dataset.lm_dataset import PretrainDataset, SFTDataset, DPODataset
        DEVICE = args.device
        torch.set_num_threads(2)
        selected = labs if args.experiment == "all" else {args.experiment: labs[args.experiment]}
        for name, experiment in selected.items():
            random.seed(42)
            torch.manual_seed(42)
            print(f"\n=== {name} ===")
            report["experiments"][name] = experiment()
            print("PASS", name)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
