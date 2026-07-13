## Results — NVIDIA L40S (47.7 GB), fp16, seq=512

Clean `torch.cuda` allocator measurement. The two cases compared:

- **Case 1 — GLiNER-Guard (unified):** `hivetrace/gliner-guard-omni` (307M) alone,
  covering safety **and** PII in one model.
- **Case 2 — two specialists, both loaded at once:**
  `fastino/gliner2-privacy-filter-PII-multi` (307M, PII) **+**
  `fastino/gliguard-LLMGuardrails-300M` (208M, safety), resident together and
  running in parallel to cover the same surface.

Peak VRAM (GB):

| batch | Case 1: gliner-guard-omni | Case 2: PII + guardrails (both up) | Case 2 ÷ Case 1 |
|------:|--------------------------:|-----------------------------------:|----------------:|
| 1   | 0.668 | 1.140  | 1.71× |
| 8   | 0.997 | 1.796  | 1.80× |
| 16  | 1.372 | 2.547  | 1.86× |
| 32  | 2.123 | 4.049  | 1.91× |
| 64  | 3.625 | 7.052  | 1.95× |
| 128 | 6.628 | 13.059 | 1.97× |

```
weights resident (fp16):
  Case 1  gliner-guard-omni ............. 0.614 GB   (307M params)
  Case 2  PII (0.614) + guardrails (0.417) = 1.031 GB   (307M + 208M = 515M params)   → 1.68×
```

As load grows, Case 2 (both specialists up) converges toward **2× the memory of
Case 1** (1.71× at batch 1 → 1.97× at batch 128): at high batch the activation term
dominates and the two coexisting activation sets simply double it, on top of the
already-1.68× weights.
