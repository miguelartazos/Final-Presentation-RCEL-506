# Business Empire · Simulating a 93-card strategy game

**Miguel Artazos** · Rice University · RCEL 506 — Data Science · Spring 2026 · Final submission

[Analysis notebook](notebooks/final_pipeline.ipynb) · [Results](reports/balance_summary.md) · [Bot benchmark](bot-ml/reports/bot-ml-summary.md) · [Slide deck](slides/Business_Empire_Final_v3.pptx) · [OWLET report](reports/owlet/owlet_performance_evaluation.pdf)

When the same player keeps winning, is it their strategy, the cards they drew or where they started on the board? I simulated games of Business Empire to decide which cards and starting positions deserved a closer look at the next playtest.

I originally tested each bot from a fixed seat. That made it hard to tell whether a bot was good or just getting a good starting position. I [changed the benchmark](bot-ml/reports/benchmark-audit.md) so each of five policies played 400 games against three Medium bots, rotating through all four seats on the same seeds.

**Hard** won 61.3% of its games and **Expert** won 39.8%. Hard uses rules with adjustable weights. Expert scores legal moves with a linear model. The [optimizer](bot-ml/source-snapshot/be-bot-optimize.ts) uses random search to tune both.

## Try a small tournament

From the repository root on macOS or Linux, create a Python environment and run the [command-line demo](src/live_smoke_demo.py).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/live_smoke_demo.py --strategy-count 4 --n-simulations 1 --base-seed 20260401
```

The JSON output includes the strategies, seed, runtime, balance score and largest deviation. Increase `--n-simulations` to 10 while holding the seed and strategies fixed. How much do the results move? This small run checks the Python simulator. The 400-game bot comparison comes from a separate [TypeScript benchmark](bot-ml/source-snapshot/be-bot-selfplay.ts).

For a visual walkthrough, launch the [Streamlit app](app/streamlit_demo.py).

```bash
.venv/bin/python -m streamlit run app/streamlit_demo.py
```

**Balance demo** runs a seeded simulation. **Card gallery** pairs 61 [card thumbnails](app/streamlit_assets/cards/) with metadata from the [93-card dataset](data/cards_dataset.csv).

## What changed when I tested the design

| Question | Baseline | Result | Evidence |
|---|---:|---:|---|
| How far apart were the strongest and weakest starting zones? | 30.67 percentage points | 14.84 points | [Board report](reports/board_balance_report.json) |
| How often did the weakest starting zone win? | 33.33% | 45.16% | [Balance summary](reports/balance_summary.md) |
| How accurately could a model estimate card `win_bias`? Lower mean absolute error is better. | 0.0180 | 0.0163 | [Model report](reports/card_strength_model_report.json) |

**Board design.** The candidate board reduced the simulated starting-zone gap by about 52%. The weakest zone also changed from Barrio Comercial to Plaza Central. I’d test both zones with human players before settling on the layout.

**Card strength.** The data includes 56 businesses across seven industries. A ridge regression cut mean absolute error by about 9.4% compared with predicting the mean. Its out-of-fold R² was only 0.0905. With 56 examples and noisy simulation outcomes, I’d use the model to flag unusual cards for review and check those cards in playtests.

**Opponent difficulty.** Comparing each bot against Medium in the same seat shows how much its decisions changed the score. I kept unrestricted random play as a diagnostic check. If random moves consistently beat Medium, I’d investigate the game rules and the benchmark before trusting the rankings.

| Bot policy | Win rate | Average score | Score gain over Medium in the same seat |
|---|---:|---:|---:|
| Medium · baseline | 25.0% | 27.15 | — |
| Hard · tuned rules | 61.3% | 35.66 | +8.51 |
| Expert · linear scoring model | 39.8% | 29.52 | +2.37 |

For this version of the game, I’d choose Hard as the strongest opponent. The [benchmark report](bot-ml/reports/bot-ml-summary.md) also includes average rank, invalid actions and game length.

## How the analysis works

1. The [card parser](src/card_parser.py) turns card definitions into a table with features such as return on investment, payback and complexity. The repository includes a [CSV snapshot](data/cards_dataset.csv) so the simulator can run without the original card markdown files.
2. The [Python engine](src/game_engine_v3.py) runs seeded Monte Carlo tournaments. The [balance pipeline](src/run_balance_pipeline.py) tracks starting-zone win rates and estimates how much each card is associated with winning.
3. The [analysis notebook](notebooks/final_pipeline.ipynb) loads the saved results, then repeats the ridge calculation on a smaller run. It standardizes the features, solves the regularized least-squares equations, evaluates predictions across five held-out folds and compares different values of the regularization parameter α.
4. The playable app uses a separate [10-feature linear model](bot-ml/artifacts/optimized-expert-model.json). The engine lists legal moves and the model ranks them. A coefficient such as `actionIncome = +0.88` is a weight on a standardized feature, so its value describes how income affects the score for a move.

<details>
<summary>Run the notebook, tests and course deliverables</summary>

Use the environment from the quick start.

```bash
.venv/bin/jupyter lab notebooks/final_pipeline.ipynb

# Focused checks
.venv/bin/python -m unittest discover -s src/tests -t src -p test_ml_balance_model.py -v
.venv/bin/python -m unittest discover -s src/tests -t src -p test_game_engine_v3.py -v
.venv/bin/python -m unittest discover -s src/tests -t src -p test_board_evaluator.py -v

# Full Python suite
.venv/bin/python -m unittest discover -s src/tests -t src

# Regenerate the OWLET report under src/outputs/owlet-audit/
.venv/bin/python src/build_owlet_audit.py

# Open the 12-slide deck on macOS
open slides/Business_Empire_Final_v3.pptx
```

The [OWLET PDF](reports/owlet/owlet_performance_evaluation.pdf) and [ternary chart](reports/owlet/owlet_managerial_balance_ternary.png) are checked in. The [bot directory](bot-ml/) contains the reports, optimized policies and a TypeScript source snapshot from the Expo app. Reproducing that benchmark end to end requires the full app.

**Streamlit Cloud.** The course deployment is private. It uses this repository’s `main` branch, [app/streamlit_demo.py](app/streamlit_demo.py) as the entry point and [app/requirements.txt](app/requirements.txt) for dependencies.

</details>

<details>
<summary>Slide-by-slide evidence and a note on the card search</summary>

| Slide | Claim | Source |
|---|---|---|
| 5 | 93 cards, 56 businesses, seven industries | [Card data](data/cards_dataset.csv) |
| 7 | Seeded strategy matchups | [Tournament matrix](slides/slide7_seeded_tournament_matrix.png) |
| 8 | Mean baseline MAE 0.0180, ridge out-of-fold MAE 0.0163 and R² 0.0905 | [Summary](reports/balance_summary.md) |
| 9 | Zone gap 0.3067 → 0.1484 and weakest-zone win rate 0.3333 → 0.4516 | [Board report](reports/board_balance_report.json) |
| 9 | Final summary records zero recommended card edits | [Summary JSON](reports/balance_summary.json) and [search trace](reports/search_trace.csv) |
| 10 | Standardized action weights for income (+0.88), victory points (+0.83) and cost (−0.63) | [Expert scorer](bot-ml/artifacts/optimized-expert-model.json) |
| 11 | Hard 61.3%, Expert 39.8%, Medium 25.0% | [Bot results](bot-ml/reports/bot-ml-summary.md) |

**Data note.** The original submission referred to 145 candidate edits. The checked-in trace contains 144 data rows plus a header. Those rows cover 104 estimates and 40 confirmation checks, with one confirmation marked `accepted=True`. The final summary lists no accepted card changes and an unchanged balance score of 0.1726. The two files disagree on acceptance, so the number of distinct edits that passed needs verification against a single run.

</details>

<details>
<summary>Repository guide</summary>

| Path | Contents |
|---|---|
| [src/](src/) | Card parsing, game engine, board evaluation, optimization, regression and the [test suite](src/tests/) |
| [notebooks/](notebooks/) | Main analysis, coefficient interpretation and regularization sensitivity |
| [data/](data/) and [app/](app/) | Parsed cards, artwork and Streamlit demo |
| [bot-ml/](bot-ml/) | [Decision rules](bot-ml/reports/bot-decision-basis.md), [source snapshot](bot-ml/source-snapshot/) and [trained weights](bot-ml/artifacts/) |
| [reports/](reports/) and [slides/](slides/) | Saved results, OWLET deliverable, presentation and [card contact sheet](slides/card_asset_contact_sheet.png) |

</details>
