# One Vowel, One Walk

This project tests if voice or stride measurements can tell people with Parkinson's apart from controls. Two [decision trees](tree.py) in Python. One for voice, one for walking. The speakers and walkers are not the same people.

## Run the experiment

Run these from this folder with Python 3.10 or newer. The [data](data/) are already processed. No downloads or extra packages needed.

```sh
python3 experiment.py
python3 -m unittest -v
```

The first command prints both trees and saves the scores and counts in [results.csv](results.csv). The second checks the results. To see how much the scores change with a different split, run `python3 split_sensitivity.py`. It tries seeds 0 through 99.

## Data

| Tree | Main study | Extra test only | Measurements |
|---|---|---|---|
| Voice | UCI 470: 252 speakers | UCI 489: 80 speakers | Mean relative jitter and local shimmer over three sustained vowels |
| Gait | PhysioNet gaitpdb: 165 walkers | PhysioNet gaitndd: 31 walkers | Median stride time, median absolute deviation, median absolute difference between left and right stride times |

Jitter measures changes in timing between vocal vibrations. Shimmer measures changes in amplitude. Stride time is the time between two landings of the same foot.

## Method

1. Use one row per person. The **label** is the study group: `0` for control, `1` for Parkinson's.
2. Shuffle each group separately with seed 42. About 75% for training, the rest for testing.
3. During training, try different **cutoffs** (values that split a measurement into two groups). Choose the split with the lowest weighted Gini impurity: less mixing of labels, with larger groups counting more.
4. For a test participant, follow at most two cutoffs using only their measurements. Predict the most common training label in the final group.

## Results

| Accuracy | Voice | Gait |
|---|---:|---:|
| Training | 156/189 (82.5%) | 87/124 (70.2%) |
| Testing on people set aside | 45/63 (71.4%) | 26/41 (63.4%) |

Test results by actual group:

| Actual group | Tree prediction | Outcome | Voice | Walking |
|---|---|---|---:|---:|
| Without Parkinson's (controls) | No Parkinson's | True negative (TN): specificity | 2/16 (12.5%) | 11/18 (61.1%) |
| Without Parkinson's (controls) | Parkinson's | False positive (FP): false alarm | 14/16 (87.5%) | 7/18 (38.9%) |
| With Parkinson's (cases) | Parkinson's | True positive (TP): sensitivity | 43/47 (91.5%) | 15/23 (65.2%) |
| With Parkinson's (cases) | No Parkinson's | False negative (FN): missed case | 4/47 (8.5%) | 8/23 (34.8%) |

For voice, just guessing Parkinson's every time gets 47/63 right. The tree got 45/63. Most cases right, but only 2 of 16 controls. For walking, the tree got 26/41 right instead of 23/41 from the same guess. That doesn't mean walking is a better way to diagnose Parkinson's.

Same trees on two other studies, no retraining. Voice got 44/80 right and walking got 24/31. Those datasets had been checked before, so not a blind test. The two walking studies also measured strides differently.

## Data sources and preprocessing

The four CSVs contain processed measurements. The participant `id` is used to check for duplicates, not to make predictions. Each table uses its source license.

- **Voice development:** Sakar et al., [Parkinson's Disease Classification](https://doi.org/10.24432/C5MS4X),
  UCI ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Average the three recordings for each speaker. Multiply `locPctJitter` by 100 to get a percent. Keep local shimmer as a fraction.
- **Voice external:** [Parkinson Dataset with replicated acoustic features](https://doi.org/10.24432/C5701F),
  UCI ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Average
  `Jitter_rel` and `Shim_loc` for each speaker. They're already on the matching scales.
- **Gait development:** [Gait in Parkinson's Disease, v1.0.0](https://doi.org/10.13026/C24H3N),
  PhysioNet ([ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)).
  Keep the 165 usual walks (`_01`) that match a person in the demographics file. The sensors measure force 100 times a second. Count a foot landing when its total force rises from below 20 newtons to 20 or more. Left, right, left, right gives one stride time for each foot. These landing times are estimates.
- **Gait external:** Hausdorff et al., [Gait in Neurodegenerative Disease Database, v1.0.0](https://physionet.org/content/gaitndd/1.0.0/),
  PhysioNet ([ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)).
  This study already gives the left and right stride times in seconds. Use the `.ts` files for the 16 controls and 15 people with Parkinson's. Leave out the other disease groups. Source publication:
  Hausdorff et al., *Dynamic markers of altered gait rhythm in amyotrophic
  lateral sclerosis* (2000). Platform: [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).

### Optional: start from the original study files

Skip this if you just want to run the trees. To rebuild the four processed CSVs yourself:

1. From the project folder, run `mkdir -p data/raw/gait`.
2. Download the files below. The voice studies provide measurements from recordings, not audio clips.

   | Download | What to put in the project |
   |---|---|
   | [UCI 470: voice](https://doi.org/10.24432/C5MS4X) | Extract `pd_speech_features.csv` from the nested RAR archive into `data/raw/`. |
   | [UCI 489: voice](https://doi.org/10.24432/C5701F) | Put `ReplicatedAcousticFeatures-ParkinsonDatabase.csv` in `data/raw/`. |
   | [PhysioNet: Gait in Parkinson's Disease](https://physionet.org/content/gaitpdb/1.0.0/) | Keep the downloaded ZIP intact and save it as `data/raw/gaitpdb-1.0.0.zip`. The code reads `demographics.txt` from inside it. |
   | [PhysioNet: Gait in Neurodegenerative Disease](https://physionet.org/content/gaitndd/1.0.0/) | Put `control1.ts` through `control16.ts` and `park1.ts` through `park15.ts` directly in `data/raw/gait/`. |

3. From the project folder, run:

   ```sh
   python3 prepare_data.py
   python3 experiment.py
   python3 -m unittest -v
   ```

The first command replaces the four CSVs in `data/`. The second regenerates `results.csv`, and the third checks the results against the expected counts.
