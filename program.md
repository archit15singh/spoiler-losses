# Research instructions

Compare binary cross-entropy with 4× positive weighting, focal loss with exponent 2 and focal modulation of negatives alone. Test whether suppressing easy negatives improves ranking and rare-class recall.

Follow the [fixed study protocol](https://github.com/archit15singh/goodreads-autoresearch/blob/451173e83748d85a72e9719c16152c9a69224682/cycle2/program.md). Start from the shared context-solo baseline. Edit only train.py for model changes. Each additional wave must address an observed failure or cost. Record the hypothesis before running. Keep the result ledger and document rejected changes. Preserve a single sealed evaluation across all three studies.
