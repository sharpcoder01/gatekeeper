# Gatekeeper router comparison

Neither router exceeded 90% routing accuracy on the shared holdout of 124 human-judged Arena prompts. Routing accuracy measures whether the route matched the preference label. Quality retention counts every frontier route and every small-model win or tie as retained quality.

| Router and threshold policy | Threshold | Routing accuracy | Quality retention | 95% lower retention bound | Small routes |
|---|---:|---:|---:|---:|---:|
| Shipped Gatekeeper router | 0.45435 | 58.87% | 94.35% | 89.90% | 13/124 |
| Supplied router, threshold from its retention sweep | 0.46 | 61.29% | 92.74% | 87.93% | 20/124 |
| Supplied router, threshold chosen for validation accuracy | 0.57 | 60.48% | 98.39% | 95.24% | 5/124 |
| Always frontier | — | 59.68% | 100.00% | — | 0/124 |

Shipped Gatekeeper’s exact small-route rate was `13/124` (`0.10483870967741935`). Its estimated savings at the deployed threshold were `5.933445363825118%` of frontier-only cost, using the same 124 prompts and the cascade-aware Pareto replay without the serving deadline. [Historical Arena Pareto data](arena-pareto.json)

The comparison uses the shipped classifier’s exact split for `gpt-3.5-turbo-0613` versus `gpt-4-1106-preview`. The supplied model used 369 training prompts and 123 validation prompts. All 124 test prompts were disjoint from training and validation. The benchmark used the supplied structural features, LightGBM settings, five-fold isotonic calibration, and threshold sweep. It loaded the FastEmbed model from the local snapshot and limited LightGBM to two CPU threads. The classifier comparison excluded proxy deadlines, cache hits, and cascades. [Arena preference dataset](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k)

The supplied script scored **93.00% routing accuracy** and **95.17% quality retention** on its synthetic row split. Its generator produced 15 distinct prompts across 4,000 rows. All 600 synthetic test rows repeated prompts from training, so that result measures familiar templates.

The supplied script’s default source covers April–June 2023 and its frontier filter lists later models. Its loader falls back to synthetic data when it gets fewer than 200 matches or raises an error. The supplied classifier expects 393 features and the deployed router expects 391. The production artifact remains the shipped Gatekeeper model. [Default dataset card](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)
