# Book experiment (written before the first run)

Question: which way of turning the stored scores into a book of shares does best after costs, and is any of it better than
owning the whole liquid pool in equal parts?

**Data.** Walk-forward scores already stored (made without seeing the months they score), month ends 2015-06 to 2025-05
(before mid-2015 the market values known on the day are missing for 19 names in 20, so size rules cannot be tested).
No path is read after 2025-06-30; the sealed period stays sealed. Tables that begin too late to be tested are left out:
analyst estimates (from Oct 2026), exchange announcements (from 2026), derivatives (from Jul 2024).

**Book.** Decide at a month-end close, trade at the next close. Costs: `config/costs.yaml` plus 0.12% slippage a side.

**Grid: 10,800 books.** Every combination is run and counted.

| Setting | Values |
|---|---|
| 3M score | shipped composite, rank average, ridge, random forest, boosted trees |
| Weight of the 1Y score (last June's) | 0, one half |
| Names | 15, 25, 40 |
| A held name leaves below this rank | 0.9, 0.7, 0.5 |
| Sizes | equal, inverse of volatility |
| Most in one industry group | no limit, 25%, 15% |
| Large / mid / small, share of names | no rule, 70/20/10, 50/30/20, 34/33/33, 20/30/50 |
| Buy only above the 200-day average | no, yes |
| Stop | none, 10-20% under cost by volatility |

**Size** follows the regulator's lists, by market value known on the day: large = the 100 largest companies, mid = 101 to
250, small = 251 to 500. Everything smaller is a micro cap and is left out of every book and of the benchmark. The industry
limit and the size mix were added to this plan before the first run.

**Benchmark.** The most traded 500 names less micro caps, equal parts, renewed monthly, no costs charged (which favours the benchmark).

**A book is adopted only if all hold:**
1. its excess return survives a bootstrap of the best of all 10,800 (blocks of 6 months, p < 0.05), and its p-value times
   the 117 earlier trials and exit rules is also under 0.05;
2. at least 3 points a year ahead of the benchmark after costs;
3. ahead in both halves of the period;
4. worst fall no more than 5 points deeper than the benchmark's.

**A single setting** is judged by its average effect over all other settings (paired by month, corrected for the number of
comparisons). If the effect is not significant the choice goes to less risk or less trading, and is recorded as a
judgement, not a finding.

The run ends when the grid is done. It is not extended until something wins. Re-ranking every day cannot be tested with
month-end scores: the forward track record has to judge that part.

---

# Result (30 Dec 2026, one run, 119 months)

**No book passes: 0 of 10,800.** The best was 15 points a year ahead of the benchmark, but the best of that many tries has a
4-9% chance of looking this good by luck, before the 117 earlier trials are counted.

What the run does show, books on the shipped 3M score only (2,160 books, benchmark 17.2% a year with a worst fall of 44%):

- Averaged over all its books: 4.2 points a year ahead after costs, 90% interval 0.6 to 7.9, p = 0.056. Ahead in 87% of the
  books. First half +7.3, second half +1.2, and -8.5 in the first four months of 2025: the lead has been shrinking.
- Boosted trees are worse than the shipped score (p = 0.003, the only comparison that survives correction for 17). No other
  learned model beats it either.

**Settings taken** (judgements by the rule above, not findings):

| Setting | Taken | Why |
|---|---|---|
| Score | shipped 3M | best of five |
| 1Y score | not used for the book | added nothing (-1.5 points, not significant) |
| Names | 25 | smaller falls than 15, little lost |
| Leaves below rank | 0.7 | +1.4 points against 0.9, less trading |
| Large / mid / small | 34/33/33 | +5.2 points, worst fall 28%. 20/30/50 earned more (+6.9) with a deeper fall (30%); 70/20/10 gave up nearly all of the lead (+0.8, fall 25%) |
| One industry group | at most 25% | costs 0.5 points against no limit; 15% costs 1.2 |
| Sizes | by volatility | costs about 1 point, smoother |
| 200-day filter | no | no effect |
| Stop | 10-20% under cost | costs about 0.6 points a year; kept as insurance at the owner's request |

Untested, and labelled so wherever they act: looking every day, the evidence checklist, headlines, adding and trimming.

---

# Second round (written before it was run)

The owner's rules since the first round: most of the book in large companies; small ones only outside cyclical industries;
nothing the agents warn against. Fund ownership by name is on file only from December 2023, too short to test.

**Fixed:** shipped score, 25 names, leaves below 0.70, enters above 0.75, sizes by volatility, one industry group at most 25%,
volatility stop, unfilled small and mid places go to large companies. Same months, costs, benchmark and block bootstrap.

**Grid: 54 books.** Mix 13/7/5, 9/8/8 or 18/4/3 places · cyclical small companies allowed or not · a purchase is refused when
fewer than 0 / 35 / 50% of the industry group's shares are above their 200-day average (the group warns) · or fewer than
0 / 30 / 40% of all shares are (the market warns).

**Judged on** the same four tests, counting all 10,971 books, trials and rules so far, plus the return in each third of the
period: a setting is called steady only if its sign against the alternative is the same in all three. A warning rule is kept
if it does not cost more than one point a year, because the owner asked for it; it is called an improvement only if it is
steady and significant. This is the last round on these months: more rounds on the same data would find luck.

Second round, result: no book passes. The owner's mix costs 1.5 points a year against 9/8/8 places (90% interval -0.2 to 3.1)
and 18/4/3 costs a further 2.8. Leaving out cyclical small companies costs 0.7 (not steady) with smaller falls. The group
warning at 35% costs 0.4 and is kept at the owner's request; at 50% it costs 1.2. The market warning costs 1.3 to 1.9 and is
not used. Every version lagged the benchmark in the last third (Jan 2022 to Apr 2025).

## How few names? (30 Dec 2026, at the owner's request; described, not selected on)

Large and mid companies only, equal parts, no more than 1 to 6 per industry group with the count:

| Names | Beat the typical share after a year | Lost money after a year | Return a year | Worst fall | Last third against the benchmark |
|---|---|---|---|---|---|
| 1 | 61% | 33% | 7.1% | -77% | -27 |
| 3 | 57% | 33% | 16.2% | -47% | -20 |
| 5 | 59% | 32% | 18.4% | -40% | -11 |
| 10 | 60% | 32% | 30.1% | -28% | +3 |
| 25 | 57% | 32% | 25.7% | -25% | +2 |

The first name is right no more often than the tenth; fewer names add risk, not accuracy. The book holds ten, and the five
strongest are marked when bought so that the forward record can compare them.

# Third round (written before it was run): do the foreign agents know anything?

For every month, the share of foreign companies in the same trade that are below both their 50-day and 200-day averages, from
their own price files up to the last completed session before the decision. **Fixed:** ten large and mid names (at most four
mid), equal parts, at most three per group, enters above 0.75, leaves below 0.70. **Eight books:** purchases refused when the
Indian group warns (under 35% above the 200-day average) yes/no · when the foreign trade warns (over 50% falling) yes/no ·
stop yes/no. The foreign veto is used if it does not cost more than one point a year; it is called an improvement only if
significant and of the same sign in all three thirds. The foreign companies are today's most traded ones, so failed companies
are missing from the past shares; that makes past warnings slightly too rare.

**Result.** The foreign veto costs 3.5 points a year (90% interval 1.0 to 6.1) and hurts in all three thirds (-1.7, -3.7,
-5.0): it is not used by itself. The Indian group's veto costs 1.1 (-0.4 to 2.7). The stop adds 1.6 here (-0.4 to +3.7), not
steady. Ten names without vetoes: 28.7% a year without the stop and 31.5% with it, against 17.2%, worst fall 29% and 26%.
These figures come from the same months the settings were chosen on, so the future should be expected to be worse.

**Consensus rule taken:** the company's own agent can stop a purchase alone; the Indian group and the foreign trade can when
both warn. One outside warning is printed next to the purchase.

**Added after reading the first full draft (30 Dec 2026), untested:** a purchase needs favourable evidence, not merely evidence
that is not cautious. The draft had bought a company with losses and dilution on its rank alone. A holding may stay when its
evidence turns mixed.

**Also added before the first recorded run, untested:** a purchase is refused when the company's own agent says avoid or wait
(near the bottom over one year, or a top rank without an uptrend). The agents already used this rule; the book had ignored it.
The purchase rules are frozen from here. A change needs a new round written down first, not a look at one evening's names.
