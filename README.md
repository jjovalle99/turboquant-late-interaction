# TurboQuant x ColBERT: What Happens When You Quantize Late Interaction Indexes

Applying [TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al., ICLR 2026) to ColBERT token-level indexes across three BEIR datasets and two models.

TurboQuant is a data-oblivious vector quantizer. It requires no training data, no k-means, and no calibration. I use the [tonbistudio/turboquant-pytorch](https://github.com/tonbistudio/turboquant-pytorch) implementation, which I found to be the most complete at the time of writing.

## Results

### GTE-ModernColBERT-v1 (MSE + renorm, NDCG@10)

| Dataset | Baseline | 1-bit | 2-bit | 3-bit | 4-bit |
|---------|----------|-------|-------|-------|-------|
| SciFact (5K docs) | 0.7598 | 0.6813 (89.7%) | 0.7231 (95.2%) | 0.7583 (99.8%) | 0.7555 (99.4%) |
| NFCorpus (3.6K docs) | 0.3799 | 0.3066 (80.7%) | 0.3525 (92.8%) | 0.3726 (98.1%) | 0.3780 (99.5%) |
| ArguAna (8.7K docs) | 0.3568 | 0.2822 (79.1%) | 0.3191 (89.4%) | 0.3475 (97.4%) | 0.3537 (99.1%) |

### ColBERTv2 on SciFact (baseline 0.6917, NDCG@10)

| Scoring | 1-bit | 2-bit | 3-bit | 4-bit |
|---------|-------|-------|-------|-------|
| MSE raw | 0.6824 | 0.6836 | 0.6913 | 0.6920 |
| MSE + renorm | 0.6824 | 0.6929 | 0.6900 | 0.6935 |
| Prod/QJL | 0.6799 | 0.6799 | 0.6946 | 0.6902 |

ColBERTv2 retains 98%+ quality at every bit-width regardless of scoring strategy. GTE-ModernColBERT does not.

### vs PLAID

| | TurboQuant 2-bit | PLAID 2-bit |
|---|---|---|
| Storage per token | 32 bytes | 36 bytes |
| Storage reduction (from FP32) | ~16x | ~14x |
| Training required | None | k-means on corpus |
| Retrieval acceleration | No | Yes (centroid pruning) |
| Quality retention | 89-95% (GTE), ~99% (ColBERTv2) | ~100% (MS MARCO) |

![Storage vs Retrieval Quality](pareto_frontier.png)

## Key findings

**Renormalization after dequantization is critical for GTE-ModernColBERT.** Without it, 2-bit NDCG@10 drops to 0.02-0.20. L2-normalizing dequantized vectors back to unit length recovers the quality. At 3-bit with renormalization, all datasets retain 97-99% of baseline.

**This is model-dependent.** ColBERTv2 does not need renormalization. Even 1-bit raw retains 98.7%. I do not have a definitive explanation for why these two models respond so differently to quantization.

**The Prod/QJL variant (Algorithm 2) fails for GTE but works for ColBERTv2.** Prod adds a QJL correction for unbiased inner product estimates. For GTE, the added variance destroys MaxSim rankings (NDCG below 0.14 at 1-3 bits). For ColBERTv2, it works fine.

**3-bit MSE + renorm is the practical sweet spot for GTE.** About 10x storage reduction from FP32 with 97-99% quality retention and zero calibration cost.

## Where this leaves TurboQuant

Based on these results, PLAID remains the stronger option for stable, large-scale ColBERT deployments (better quality retention, retrieval acceleration, battle-tested).

TurboQuant's main differentiator in practice is that it requires no corpus-specific training. This did not matter in these experiments (offline, small datasets), but it could matter in scenarios I did not test: streaming indexing where documents arrive continuously, multi-tenant setups where corpora cannot be pooled, or new models where PLAID has not been configured yet. Whether TurboQuant actually holds up in those settings is an open question.

## Limitations

- Small datasets (3K-8K documents), brute-force MaxSim
- Single random seed, no confidence intervals
- Two models tested, no investigation into why they differ
- No query latency measurements

## Running the notebook

```bash
uv sync
```

Then open `colbert_turboquant.ipynb` in your preferred notebook environment (VS Code, JupyterLab, etc). First run encodes all documents with ColBERT and caches the embeddings. Re-runs skip encoding.

## References

- Zandieh et al., [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) (ICLR 2026)
- Khattab & Zaharia, [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832) (SIGIR 2020)
- Santhanam et al., [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488) (NAACL 2022)
- Santhanam et al., [PLAID: An Efficient Engine for Late Interaction Retrieval](https://arxiv.org/abs/2205.09707) (CIKM 2022)
- TurboQuant implementation: [tonbistudio/turboquant-pytorch](https://github.com/tonbistudio/turboquant-pytorch)
- ColBERT encoding and evaluation: [PyLate](https://github.com/lightonai/pylate)
