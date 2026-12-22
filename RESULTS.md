# Results

## Ranked search runs

One epoch on 50,007 training sentences. Score 40,030 search sentences (1,097 marked). The reference is the full sentence-only encoder. Seconds cover training. Memory is peak PyTorch allocation on one T4. All rows use seed 42.

|Variant|AUC|Δ vs reference|AP|Recall|FPR|Seconds|MiB|Trainable|Skipped|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|context-solo|0.7774|+0.0000|0.1231|0.2707|0.0498|36.01|1152|22,565,761|0|
|losses-gentle|0.7761|-0.0013|0.1202|0.2707|0.0500|38.13|1152|22,565,761|0|
|losses-asymmetric|0.7728|-0.0047|0.1180|0.2753|0.0499|36.02|1152|22,565,761|0|
|losses-rank|0.7727|-0.0047|0.1158|0.2634|0.0494|35.98|1152|22,565,761|0|
|losses-smooth|0.7724|-0.0050|0.1229|0.2744|0.0491|36.07|1152|22,565,761|0|
|losses-weight4|0.7718|-0.0057|0.1150|0.2644|0.0500|36.73|1152|22,565,761|0|
|losses-focal|0.7703|-0.0072|0.1117|0.2625|0.0498|36.80|1152|22,565,761|0|
|losses-hard|0.7476|-0.0298|0.0958|0.2233|0.0477|37.98|1152|22,565,761|0|

## Confirmation on 50,005 sentences

The highest search AUC among the study variants determines the challenger. Only its seed-42 checkpoint and the shared reference proceed to test in this study.

|Variant|AUC 42|AUC 17|AUC 73|Mean|Sample SD|
|---|---:|---:|---:|---:|---:|
|context-solo|0.7546|0.7587|0.7566|0.7566|0.0021|
|losses-gentle|0.7529|0.7571|0.7542|0.7547|0.0022|

## Joint sealed test

80,028 sentences across 1,276 works, with 2,547 marked spoilers. Every cutoff was chosen on search. Paired percentile intervals use 1,000 bootstrap samples of works. Miss rate is the fraction of reviews with marked spoilers where at least one was missed.

|Variant|ROC-AUC|95% interval|AP|Cutoff|Recall|FPR|Review miss rate|
|---|---:|---:|---:|---:|---:|---:|---:|
|context-solo|0.7608|[0.7453, 0.7761]|0.1141|-1.659180|0.2367|0.0478|0.9032|
|losses-gentle|0.7592|[0.7432, 0.7747]|0.1121|-1.109375|0.2301|0.0483|0.9111|

Paired ROC-AUC difference -0.0016, 95% interval [-0.0027, -0.0006].

The studies share a reference and splits. They are correlated comparisons. The intervals describe sampling uncertainty over works for fixed checkpoints. They do not cover seed variation or multiple testing.
