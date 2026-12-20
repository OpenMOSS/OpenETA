# Offline ETA0 demonstration retrieval

From the repository root, run these CPU-only commands with the normal project environment.

```sh
python -m scripts.benchmark_demo_retrieval --split dev
python -m scripts.benchmark_demo_retrieval --split test
```

Each split in [demo_queries.csv](../scripts/demo_queries.csv) has one hand-written Chinese
and one English paraphrase for each of the [40 LIBERO goals](../eta0_sim/libero_catalog.json).
The index contains one English goal per task. Only the matching suite and task ID is relevant.
Both splits use the same index. The test split holds out wording, not tasks or authors.
Use development queries for changes and keep test queries out of tuning.

Recall@K is the fraction of queries with the target in the first K results. MRR averages
the reciprocal of its one-based rank over all 40 goals. The benchmark continues ID tie
breaking and stratified fallback past rank eight for MRR only. Tests compare the first
eight IDs to the request harness. No episodes, simulator, network or model are needed.

| Method | Dev R@1 | Test R@1 | Test R@3 | Test R@8 | Test MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original substring Jaccard (0c85066) | .7750 | .6250 | .8500 | .9375 | .7407 |
| Longest match with original aliases | .7750 | .6250 | .8500 | .9375 | .7407 |
| Longest match with expanded aliases and phrase normalization | 1.0000 | .7250 | .8750 | .9625 | .8070 |
| Same terms with double weight for catalog entities | 1.0000 | .7000 | .8750 | .9625 | .7950 |
| Harness with normalized Jaccard and opposite-action check | 1.0000 | .7250 | .8750 | .9625 | .8070 |

Plain Jaccard tied entity weighting on development, so the harness keeps uniform weights.
Longest matching prevents spurious terms such as 炉 inside 微波炉 and 黄 inside 黄油.
Explicitly opposing open/close or on/off goals score zero. Focused tests cover these
cases because the catalog has few contrasting actions and aggregate scores can hide ties.

Held-out Recall@1 rose from 19/40 to 23/40 in Chinese and 31/40 to 35/40 in English.
English Recall@3 and Recall@8 both fell from 40/40 to 39/40. “Turn the burner on please”
splits the verb phrase and misses the shortlist. Aliases can also confuse similar sauces.
The sample is small and measures only text retrieval. It cannot establish rollout success.
