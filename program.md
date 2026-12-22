# Research instructions

Compare binary cross-entropy with 4× positive weighting, focal loss with exponent 2 and focal modulation of negatives alone. Test whether suppressing easy negatives improves ranking and rare-class recall.

Follow the [fixed study protocol](https://github.com/archit15singh/goodreads-autoresearch/blob/451173e83748d85a72e9719c16152c9a69224682/cycle2/program.md). Start from the shared context-solo baseline. Edit only train.py for model changes. Each additional wave must address an observed failure or cost. Record the hypothesis before running. Keep the result ledger and document rejected changes. Preserve a single sealed evaluation across all three studies.

## Wave 2

Weighting positives and focal loss both reduced AUC from 0.77744 to roughly 0.77. Return to the unweighted parent and add a pairwise ranking term to align with ROC-AUC. Compare all within-batch positive-negative pairs with using just the four highest-scoring negatives per batch to concentrate on the operating region. Try mild label smoothing for ambiguous labels. Reduce the focal exponent to 0.5 in a separate trial to probe whether the initial suppression was too strong.

## Search closed

Hard-negative ranking lost 0.02980 AUC relative to ordinary binary cross-entropy. None of the four second-wave comparisons met the promotion rule. Freeze gentle as the highest-scoring alternate loss at 0.77612, below the 0.77744 baseline. This is an exploratory challenger. No further search.
