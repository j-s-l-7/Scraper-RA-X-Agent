# Book experiment (written before the first run)

Question: which way of turning the stored scores into a book of shares does best after costs, and is any of it better than
owning the whole liquid pool in equal parts?

**Data.** Walk-forward scores already stored (made without seeing the months they score), month ends 2014-01 to 2025-05.
No path is read after 2025-06-30; the sealed period stays sealed. Tables that begin too late to be tested are left out:
analyst estimates (from Oct 2026), exchange announcements (from 2026), derivatives (from Jul 2024).

**Book.** Decide at a month-end close, trade at the next close. Costs: `config/costs.yaml` plus 0.12% slippage a side.

**Grid: 2,160 books.** Every combination is run and counted.

| Setting | Values |
|---|---|
| 3M score | shipped composite, rank average, ridge, random forest, boosted trees |
| Weight of the 1Y score (last June's) | 0, one half |
| Names | 15, 25, 40 |
| A held name leaves below this rank | 0.9, 0.7, 0.5 |
| Sizes | equal, inverse of volatility |
| Most in one industry group | no limit, 25%, 15% |
| Buy only above the 200-day average | no, yes |
| Stop | none, 10-20% under cost by volatility |

**Benchmark.** The 500 most traded names, equal parts, renewed monthly, no costs charged (which favours the benchmark).

**A book is adopted only if all hold:**
1. its excess return survives a bootstrap of the best of all 2,160 (blocks of 6 months, p < 0.05), and its p-value times
   the 117 earlier trials and exit rules is also under 0.05;
2. at least 3 points a year ahead of the benchmark after costs;
3. ahead in both halves of the period;
4. worst fall no more than 5 points deeper than the benchmark's.

**A single setting** is judged by its average effect over all other settings (paired by month, corrected for the number of
comparisons). If the effect is not significant the choice goes to less risk or less trading, and is recorded as a
judgement, not a finding.

The run ends when the grid is done. It is not extended until something wins. Re-ranking every day cannot be tested with
month-end scores: the forward track record has to judge that part.
