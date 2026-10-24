# Temperature check: are logprobs reported before or after temperature?

Same calls at T=0.7 and T=1.0. If the ratio is about 1, the provider reports the model's raw distribution and margins do not depend on temperature. If it is about 0.7/1.0, temperature is applied first.

> 中文：比例接近 1 → 回傳的是原始機率，margin 跟 temperature 無關；接近 T_low/T_high → 先套用了 temperature。

| version | case | margin T=0.7 | margin T=1.0 | ratio | ratio if temperature applied |
|---|---|---|---|---|---|
| v1 | b01 | 24.687 | 24.812 | 1.005 | 0.700 |
| v1 | r05 | 17.404 | 17.811 | 1.023 | 0.700 |
| v2 | b01 | 23.719 | 23.906 | 1.008 | 0.700 |
| v2 | r05 | 21.969 | 21.969 | 1.000 | 0.700 |
