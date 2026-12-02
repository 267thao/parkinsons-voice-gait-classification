"""Fit two decision trees and report development and external performance."""

import csv
import random
from pathlib import Path

from tree import grow, predict

ROOT = Path(__file__).resolve().parent


# one row per person. the id is just there to catch repeats
# keep the measurements separate from the label (0 for control, 1 for parkinson's)
# the label is what the tree is trying to predict, not a clue it gets to use
def load(name):
    with (ROOT / "data" / f"{name}.csv").open() as file:
        rows = []
        seen = set()
        for row in csv.DictReader(file):
            pid, label = row.pop("id"), int(row.pop("label"))
            if pid in seen or label not in (0, 1):
                raise ValueError(f"Invalid participant or label in {name}: {pid}")
            seen.add(pid)
            rows.append(({key: float(value) for key, value in row.items()}, label))
    return rows


# shuffle cases and controls separately so about a quarter of each group ends up
# in the test set. the rest are for training. same data and seed, same split
def split_people(rows, seed=42):
    rng = random.Random(seed)
    train, holdout = [], []
    for label in (0, 1):
        group = [row for row in rows if row[1] == label]
        rng.shuffle(group)
        n = round(len(group) / 4)
        holdout.extend(group[:n])
        train.extend(group[n:])
    return train, holdout


# rows are the actual groups, columns are the tree's guesses
# so [0][1] counts false alarms: the person was a control but the tree guessed parkinson's
# balanced accuracy gives both groups equal weight even if one has way more people
def evaluate(tree, people):
    matrix = [[0, 0], [0, 0]]
    for features, actual in people:
        matrix[actual][predict(tree, features)] += 1
    (tn, fp), (fn, tp) = matrix
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(n=len(people), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tp + tn) / len(people),
                precision=tp / (tp + fp) if tp + fp else 0, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn),
                specificity=specificity, balanced_accuracy=(recall + specificity) / 2)


# one tree for voice, one for walking. each gets trained just once
# check it on the people it learned from, then on new people from the same study,
# then on people from a different study. all three scores go in results.csv
def main():
    results = []
    for study in ("voice", "gait"):
        train, holdout = split_people(load(f"{study}_development"))
        tree = grow(train)
        print(f"{study}: {tree}")
        for split, people in [("training", train), ("internal_holdout", holdout),
                              ("external_cohort", load(f"{study}_external"))]:
            scores = evaluate(tree, people)
            print(f"  {split}: {scores['tn'] + scores['tp']}/{scores['n']} correct")
            results.append(dict(study=study, evaluation=split, **scores))
    with (ROOT / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
