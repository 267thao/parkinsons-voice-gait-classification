import unittest
from collections import Counter

from experiment import evaluate, load, split_people
from prepare_data import contact_intervals
from tree import grow, predict


class StudyTests(unittest.TestCase):
    # only the middle two people have label 1, so one cutoff isn't enough
    # check that two levels can separate the middle from both ends
    def test_two_level_rule(self):
        people = [({"x": i}, y) for i, y in enumerate([0, 0, 1, 1, 0, 0])]
        tree = grow(people)
        self.assertEqual([predict(tree, x) for x, _ in people], [0, 0, 1, 1, 0, 0])

    # nobody should show up in both training and testing. check the group sizes
    # too, then make sure the same split still gives the expected counts for
    # correct guesses, false alarms, and missed cases in both test groups
    def test_subject_split_and_held_out_predictions(self):
        for study, held, internal, external in [
            ("voice", {0: 16, 1: 47}, (2, 14, 4, 43), (14, 26, 10, 30)),
            ("gait", {0: 18, 1: 23}, (11, 7, 8, 15), (12, 4, 3, 12)),
        ]:
            people = load(f"{study}_development")
            train, holdout = split_people(people)
            self.assertEqual(len(train) + len(holdout), len(people))
            self.assertTrue(set(map(id, train)).isdisjoint(map(id, holdout)))
            self.assertEqual(Counter(y for _, y in holdout), held)
            tree = grow(train)
            for rows, expected in [(holdout, internal), (load(f"{study}_external"), external)]:
                scores = evaluate(tree, rows)
                self.assertEqual(tuple(scores[k] for k in ("tn", "fp", "fn", "tp")), expected)

    # fake a steady walk where each foot lands once a second
    # the feet land half a second apart, but a full stride should take one second
    def test_paired_foot_contacts(self):
        lines = []
        for i in range(260):
            phase = i % 100
            values = [i / 100] + [0] * 16 + [100 * (5 <= phase < 45), 100 * (55 <= phase < 95)]
            lines.append(" ".join(map(str, values)))
        self.assertEqual(list(contact_intervals(lines)), [(1, 1), (1, 1)])
