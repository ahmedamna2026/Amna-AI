# Run Assignment 4

## Set up on Windows

1. Open PowerShell in the project folder. Use Python 3.12.
2. Install the pinned packages.

   ```powershell
   py -3.12 -m pip install -r requirements-a4.txt
   ```

3. Create a folder named `data` in the project folder. Put the two Queens workbooks there as `2024_queens.xlsx` and `2025_queens.xlsx`. Extract `pluto_24v2.csv` from the PLUTO ZIP into the same folder.

## Rebuild and check

```powershell
py -3.12 -m a4.build
py -3.12 -m unittest a4.test_checks -v
```

The build writes `data/labeled_2025.csv` and its checks JSON. Look for **PASS** and verify 7,908 joined eligible sales and 7,894 labels.

## Rerun development comparisons

```powershell
py -3.12 -m a4.experiment experiments/00_benchmark.json
py -3.12 -m a4.experiment experiments/01_logistic.json
py -3.12 -m a4.experiment experiments/02_forest.json
py -3.12 -m a4.experiment experiments/03_logistic_log_area.json
```

Each command fits and scores the January–June folds and updates its adjacent result JSON. The frozen configuration is in `experiments/selection.json`. The final evaluation was run once using `py -3.12 -m a4.finalize`. Show the saved result in `handoff/holdout.json` during your recording. The command guards against overwriting the recorded final score.

## Use the handoff in A5

- Import `build_features` from `a4.features` and pass an address-resolved PLUTO mapping and the proposed sale date.
- Construct a pandas table using the order in `handoff/metadata.json`. Represent missing values as `numpy.nan` before predicting.
- Load the included trusted `handoff/model.joblib` under the pinned dependencies and call `predict_proba`. Compare the positive probability with the metadata threshold.
- Use `handoff/example.json` to check that the inputs, features and probability match the saved values.

## Recording cues

- **Show `A4.md` Part 1.** Explain the goal, what the pipeline takes in, and why later sales were reserved.
- **Run the build and tests.** Point to the reference counts. Pick one boundary check, such as a tie or the minimum of 20.
- **Show a config and its result.** Explain what changed in one comparison and how the timing of the folds prevents training on later sales.
- **Show the results table and handoff.** Explain why the forest won, the final AUC, what the two size features did in the example, and how A5 can reproduce the example. Keep your screen, voice and face on and finish within 10 minutes.
