# Demo script: Cold-Start-Aware Electronics Recommender

Audience: project team and HOD. Length: about 8 minutes. All numbers below were produced by the commands in this script on **synthetic data, seed 42**. If you change the seed or code, re-run and update them.

## 0. Setup (before the audience arrives)

From the repository root, in Git Bash:

```bash
.venv/Scripts/python.exe scripts/generate_data.py --seed 42     # 120 products, 80 users, 1,200 interactions
.venv/Scripts/python.exe scripts/run_experiments.py --seed 42   # writes results/
.venv/Scripts/python.exe -m pytest -q                            # expect: 81 passed
.venv/Scripts/python.exe -m streamlit run app.py                 # opens http://localhost:8501
```

## 1. The problem (1 min)

- A history-based recommender ranks by what people already clicked, rated, and reviewed. A **brand-new product has no history**, so it can never rank, however good it is. A **new user** has no history either.
- This prototype compares that baseline with an explainable recommender that scores **product metadata + stated preferences + value/quality**, plus a small, bounded boost for suitable zero-history items.
- Point at the yellow banner: **everything is synthetic**. No Amazon data or algorithm is used.

## 2. New-user scenario: Television (3 min)

Sidebar: Scenario = *New user (preferences)*, Category = *Television*, leave the budget at the full range, no features selected.

What to show:

- **Baseline (left):** `HomeBright Television 016`, `BrightTech Phone 041`, `NovaCompute Laptop 063`, `NovaCell Phone 059`, `Northstar Laptop 039`. It ignores the user's category (Phones and Laptops appear) because it only knows catalog-wide popularity (e.g. "18 recorded interactions, 4.8 average rating, 3,898 reviews"). **No new item appears.**
- **Proposed (right):** `NovaLaunch10`, `NovaLaunch4`, `NovaLaunch7`, `NovaLaunch1` (all Televisions, tagged 🆕 "New item (no history)"), then `ClearPeak Television 073`. Read one reason aloud, e.g. NovaLaunch10: *"Television with 85% preference similarity, priced at 454.09, 2-year warranty, 25% discount, strong value score, new item with no assumed interaction history."*
- Note the banner under the tables: new zero-history items in the top 5: baseline 0, proposed 4.

Then add features *4K* and *HDR* and set the budget to 300–1000 to show the controls respond:
- Proposed top 5 shifts to all in-budget Televisions: `NovaLaunch10` (454.09, tagged new item), `NovaView Television 055` (519.57), `VisionArc Television 109` (648.57), `HomeBright Television 046` (913.67), and `ClearPeak Television 106` (357.46). Over-budget new items do not receive the exposure boost.

## 3. Existing synthetic user (1 min)

Scenario = *Existing synthetic user*, pick `u0002` (prefers Phone, budget 538–927, features Dual Camera|Fast Charge; marked as a new user in the data).

- Baseline is the same catalog-wide list as above.
- Proposed (at default exposure weight 0.10): `NovaLaunch8 Phone 008`, `NovaLaunch5 Phone 005` (both tagged new items), `VoltMobile Phone 047`, `VoltMobile Phone 065`, `PocketPro Phone 116`.
- Slide the exposure weight down to `0.00` to show it also controls the Existing User view: established phones (`VoltMobile Phone 047`, `VoltMobile Phone 065`, `PocketPro Phone 116`) take the top 3 spots and only `NovaLaunch8 Phone 008` remains at rank 4.

## 4. Baseline vs proposed numbers (2 min)

Scroll to **Saved experiment comparison** (from `results/recommender_comparison.csv`; leave-one-out, K=5, the same 80 users and training history for both methods):

| method | Precision@5 | Recall@5 | catalog coverage | new-item exposure | relevant new items surfaced | avg rating | avg value |
|---|---|---|---|---|---|---|---|
| baseline | 0.0125 | 0.0625 | 0.083 | 0.000 | 0.000 | 4.494 | 0.617 |
| proposed | 0.0050 | 0.0250 | 0.458 | 0.365 | 0.965 | 4.391 | 0.741 |

Talking points:

- The proposed method **wins on the cold-start goals**: coverage (0.46 vs 0.08), new-item exposure (0.37 vs 0), relevant new items surfaced (0.96 vs 0), with average rating nearly unchanged (4.39 vs 4.49) and a higher average value score (0.74 vs 0.62).
- It **loses on Precision@5 and Recall@5**. Do not hide this. The synthetic interactions are random over non-new products, so history carries no preference signal and popularity is the best guess for a random held-out item. New items can never be held-out positives because they have no interactions by design.
- Optional extras in `results/`: classifier comparison (accuracy 0.51–0.56, F1 0.23–0.40, Random Forest best F1 0.404; proxy engagement label, near chance because labels are random relative to features) and K-Means user clusters (k=3, silhouette 0.304; clusters split by category/budget).

## 5. Limitations to state (1 min)

1. Data is synthetic; results show the mechanism, not commercial performance.
2. Proposed loses on Precision/Recall for the reason above; offline top-K metrics do not predict real satisfaction.
3. New-item exposure (0.365) is still sizeable because synthetic new items are generated with attractive discount/rating/warranty profiles in addition to the bounded exposure boost (default 0.10, max 0.25).
4. Price fit is a soft penalty rather than a hard filter, so an exceptionally strong out-of-budget item could still appear (though the exposure boost itself is gated on both category and budget match).
5. Classification labels are proxy engagement, not purchase intent. No deep learning was added (optional, deferred).
6. Only one held-out item per user, so precision/recall are coarse.

## Likely questions

- *"Why not use real data?"* No dataset was supplied, and the cold-start cases must be controlled and reproducible. Synthetic data is labelled as such everywhere.
- *"Is the boost unfair?"* It applies only to suitable zero-history new items (matching category and budget), is capped at 0.25, and the sidebar exposure slider shows its effect: at weight 0 (Television, 300–1000, 4K/HDR) `NovaLaunch10` drops from rank 1 to rank 3 behind established TVs (`NovaView Television 055`, `VisionArc Television 109`).
- *"How is a recommendation explained?"* Reasons are built from the product's actual metadata and score components; new-item text says no history is assumed.

## Reset between runs

Stop Streamlit with Ctrl+C. Data and results regenerate deterministically from the seed (steps 0), so no manual cleanup is needed.
