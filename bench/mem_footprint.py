#!/usr/bin/env python
"""Memory-footprint benchmark: one unified encoder vs. two parallel specialists.

Empirically checks the paper's memory-cost argument: covering the same guardrail
surface (safety + PII) with ONE unified model (GLiNER-Guard-Omni) versus TWO
independent specialist models costs less resident + peak memory, and the gap
widens with load (batch / context) — because two models need ~2x the weights
resident and, to stay parallel, their activations coexist.

Measured quantities (per model, at every (batch, seq) point):
  - weights   : resident memory the parameters occupy after `.to(device)`
  - activation: extra peak memory a forward pass adds on top of the weights

Then three serving scenarios are derived:
  - unified        : weights(omni)   + activation(omni)
  - two-serialized : weights(A)+weights(B) + max(act A, act B)   # 1 GPU, ~2x latency
  - two-parallel   : weights(A)+weights(B) + act A + act B        # keeps latency, pays memory

Measurement backend:
  - CUDA : torch.cuda allocator stats (reset_peak_memory_stats / max_memory_allocated
           and max_memory_reserved). This is the correct, clean VRAM measurement.
  - MPS / CPU : process-RSS high-water-mark via a sampler thread (unified memory).

Run:
    python bench/mem_footprint.py                       # full grid, auto device
    python bench/mem_footprint.py --batches 1 16 64 --seqs 128 512
    python bench/mem_footprint.py --dtype fp16 --device cuda
    python bench/mem_footprint.py --json out.json --csv out.csv
"""
from __future__ import annotations
import argparse, gc, json, os, sys, threading, time
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

# -------- default models: swap via CLI if the hub ids change ----------------
UNIFIED   = "hivetrace/gliner-guard-omni"                 # does safety + PII in one pass
SPEC_PII  = "fastino/gliner2-privacy-filter-PII-multi"    # PII specialist
SPEC_GUARD = "fastino/gliguard-LLMGuardrails-300M"        # safety/guardrails specialist


# --------------------------------------------------------------------------- #
#  Device / memory helpers                                                    #
# --------------------------------------------------------------------------- #
def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype_for(name: str, device: str):
    if name == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


class CudaMeter:
    """Clean allocator-level VRAM measurement on CUDA."""
    def __init__(self, device):
        self.device = device
    def allocated_gb(self):
        return torch.cuda.memory_allocated(self.device) / 1e9
    def sync(self):
        torch.cuda.synchronize(self.device)
    # context manager measuring PEAK extra allocation during the block
    def peak(self):
        return _CudaPeak(self.device)


class _CudaPeak:
    def __init__(self, device):
        self.device = device
    def __enter__(self):
        torch.cuda.synchronize(self.device)
        self.base_alloc = torch.cuda.memory_allocated(self.device)
        self.base_resv = torch.cuda.memory_reserved(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        return self
    def __exit__(self, *a):
        torch.cuda.synchronize(self.device)
        self.peak_alloc = torch.cuda.max_memory_allocated(self.device)
        self.peak_resv = torch.cuda.max_memory_reserved(self.device)
    # extra activation memory the forward added, in GB
    @property
    def activation_gb(self):
        return max(0.0, (self.peak_alloc - self.base_alloc) / 1e9)
    @property
    def activation_reserved_gb(self):
        return max(0.0, (self.peak_resv - self.base_resv) / 1e9)


class RssMeter:
    """Peak process-RSS high-water-mark (unified memory: CPU / Apple MPS)."""
    def __init__(self):
        import psutil
        self.proc = psutil.Process()
    def allocated_gb(self):
        return self.proc.memory_info().rss / 1e9
    def sync(self):
        pass
    def peak(self):
        return _RssPeak(self.proc)


class _RssPeak:
    def __init__(self, proc):
        self.proc = proc
    def __enter__(self):
        self.base = self.proc.memory_info().rss
        self._peak = self.base
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self
    def _run(self):
        while not self._stop:
            self._peak = max(self._peak, self.proc.memory_info().rss)
            time.sleep(0.002)
    def __exit__(self, *a):
        self._stop = True
        self._t.join()
        self._peak = max(self._peak, self.proc.memory_info().rss)
    @property
    def activation_gb(self):
        return max(0.0, (self._peak - self.base) / 1e9)
    @property
    def activation_reserved_gb(self):
        return self.activation_gb


# --------------------------------------------------------------------------- #
#  Model loading + forward                                                    #
# --------------------------------------------------------------------------- #
def load_model(hub_id, device, dtype):
    from gliner2 import GLiNER2
    m = GLiNER2.from_pretrained(hub_id)
    m = m.to(device=device, dtype=dtype).eval()
    return m


def encoder_of(model):
    """The transformer backbone whose forward dominates activation memory."""
    for attr in ("encoder", "get_encoder"):
        obj = getattr(model, attr, None)
        obj = obj() if callable(obj) and attr == "get_encoder" else obj
        if obj is not None and hasattr(obj, "forward"):
            return obj
    return model  # fall back to the whole module


def vocab_size(model):
    for src in (getattr(model, "config", None), getattr(encoder_of(model), "config", None)):
        v = getattr(src, "vocab_size", None)
        if v:
            return int(v)
    return int(model.processor.tokenizer.vocab_size)


@torch.no_grad()
def run_forward(model, enc, input_ids, attn):
    try:
        return enc(input_ids=input_ids, attention_mask=attn)
    except TypeError:
        return enc(input_ids, attn)


# --------------------------------------------------------------------------- #
#  Per-model measurement                                                       #
# --------------------------------------------------------------------------- #
def measure_model(hub_id, device, dtype, grid, meter):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    model = load_model(hub_id, device, dtype)
    meter.sync()
    # resident weight cost from actual tensor bytes — exact and device-independent
    # (on CUDA this equals the memory_allocated delta; robust on CPU/MPS too).
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) \
                    + sum(b.numel() * b.element_size() for b in model.buffers())
    weights_gb = weights_bytes / 1e9
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    enc = encoder_of(model)
    vocab = vocab_size(model)
    g = torch.Generator().manual_seed(0)

    points = {}
    for (batch, seq) in grid:
        input_ids = torch.randint(0, vocab, (batch, seq), generator=g).to(device)
        attn = torch.ones(batch, seq, dtype=torch.long, device=device)
        run_forward(model, enc, input_ids, attn)          # warmup (fills allocator cache)
        meter.sync()
        with meter.peak() as p:
            run_forward(model, enc, input_ids, attn)
        points[f"{batch}x{seq}"] = {
            "activation_gb": round(p.activation_gb, 4),
            "reserved_activation_gb": round(p.activation_reserved_gb, 4),
        }
        del input_ids, attn
        if device == "cuda":
            torch.cuda.empty_cache()

    del model, enc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"hub_id": hub_id, "params_M": round(params_m, 1),
            "weights_gb": round(weights_gb, 4), "points": points}


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--seqs", type=int, nargs="+", default=[512])
    ap.add_argument("--unified", default=UNIFIED)
    ap.add_argument("--spec-pii", default=SPEC_PII)
    ap.add_argument("--spec-guard", default=SPEC_GUARD)
    ap.add_argument("--json", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = dtype_for(args.dtype, device)
    meter = CudaMeter(device) if device == "cuda" else RssMeter()
    grid = [(b, s) for s in args.seqs for b in args.batches]

    print(f"# device={device}  dtype={str(dtype).replace('torch.','')}  "
          f"backend={'cuda-allocator' if device=='cuda' else 'process-rss'}")
    if device == "cuda":
        print(f"# gpu={torch.cuda.get_device_name(device)}  "
              f"total_vram={torch.cuda.get_device_properties(device).total_memory/1e9:.1f} GB")
    print(f"# grid: batches={args.batches} seqs={args.seqs}\n")

    results = {}
    for role, hub in [("unified", args.unified), ("pii", args.spec_pii), ("guard", args.spec_guard)]:
        print(f"measuring [{role}] {hub} ...", flush=True)
        results[role] = measure_model(hub, device, dtype, grid, meter)
        r = results[role]
        print(f"    params={r['params_M']}M  weights={r['weights_gb']:.3f} GB")

    # ---- derive serving scenarios ----
    rows = []
    for (b, s) in grid:
        key = f"{b}x{s}"
        w_uni = results["unified"]["weights_gb"]
        a_uni = results["unified"]["points"][key]["activation_gb"]
        w_two = results["pii"]["weights_gb"] + results["guard"]["weights_gb"]
        a_pii = results["pii"]["points"][key]["activation_gb"]
        a_gu  = results["guard"]["points"][key]["activation_gb"]
        unified_peak = w_uni + a_uni
        two_serial   = w_two + max(a_pii, a_gu)
        two_parallel = w_two + a_pii + a_gu
        rows.append({
            "batch": b, "seq": s,
            "unified_weights_gb": round(w_uni, 3),
            "unified_peak_gb": round(unified_peak, 3),
            "two_weights_gb": round(w_two, 3),
            "two_serialized_peak_gb": round(two_serial, 3),
            "two_parallel_peak_gb": round(two_parallel, 3),
            "parallel_overhead_x": round(two_parallel / unified_peak, 2),
            "weights_overhead_x": round(w_two / w_uni, 2),
        })

    # ---- print summary table ----
    hdr = ["batch", "seq", "unified_peak", "two_serial", "two_parallel", "par/uni x", "weights x"]
    print("\n=== peak memory by serving scenario (GB) ===")
    print("  ".join(f"{h:>12}" for h in hdr))
    for r in rows:
        print("  ".join(f"{v:>12}" for v in [
            r["batch"], r["seq"], r["unified_peak_gb"], r["two_serialized_peak_gb"],
            r["two_parallel_peak_gb"], r["parallel_overhead_x"], r["weights_overhead_x"]]))
    print("\nweights resident:  unified={:.3f} GB   two-specialist={:.3f} GB   ({:.2f}x)".format(
        results["unified"]["weights_gb"],
        results["pii"]["weights_gb"] + results["guard"]["weights_gb"],
        (results["pii"]["weights_gb"] + results["guard"]["weights_gb"]) / results["unified"]["weights_gb"]))

    payload = {"device": device, "dtype": str(dtype), "models": results, "scenarios": rows}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"\nwrote {args.json}")
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()