# Temperature check: are logprobs reported before or after temperature?

Same calls at T=0.7 and T=1.0. If the ratio is about 1, the provider reports the model's raw distribution and the scores do not depend on temperature. If it is about 0.7/1.0, temperature is applied first. A bounded margin (gold minus the 20th token) scales the same way, so it still answers this question.

> 中文：比例接近 1 → 回傳的是原始機率，分數跟 temperature 無關；接近 T_low/T_high → 先套用了 temperature。

| version | case | margin T=0.7 | margin T=1.0 | bounded | ratio | ratio if temperature applied |
|---|---|---|---|---|---|---|
| v1 | b01 | 24.937 | 24.625 | yes | 0.987 | 0.700 |
| v1 | r05 | 17.967 | 17.404 | no | 0.969 | 0.700 |
| v2 | b01 | 24.031 | 23.969 | yes | 0.997 | 0.700 |
| v2 | r05 | 21.813 | 21.719 | yes | 0.996 | 0.700 |
