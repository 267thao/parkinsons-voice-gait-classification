"""Repeat the same-study holdout experiment with 100 different shuffles."""

from statistics import mean

from experiment import evaluate, load, split_people
from tree import grow


# how much does the score depend on who ends up in the test group?
# train a fresh tree for each seed without changing its settings, then compare
# seed 42 with the average and the range across all 100 splits
def main():
    for study in ("voice", "gait"):
        people = load(f"{study}_development")
        accuracies = []
        for seed in range(100):
            train, holdout = split_people(people, seed)
            tree = grow(train)
            scores = evaluate(tree, holdout)
            accuracies.append(scores["accuracy"])
        print(f"{study}: seed 42 {accuracies[42]:.1%}; "
              f"100-split mean {mean(accuracies):.1%}; "
              f"range {min(accuracies):.1%} to {max(accuracies):.1%}")


if __name__ == "__main__":
    main()
