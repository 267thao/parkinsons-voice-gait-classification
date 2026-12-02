"""A binary decision tree for numeric features and labels 0 and 1."""

from dataclasses import dataclass


@dataclass
class Split:
    feature: str
    threshold: float
    left: "int | Split"
    right: "int | Split"


# how mixed is this group? p is the fraction of people labeled as cases
# all one label gives 0. half cases and half controls gives 0.5
def gini(rows):
    p = sum(label for _, label in rows) / len(rows)
    return 2 * p * (1 - p)

# try cutoffs halfway between neighboring values for each measurement
# a split has to lower the gini score to be worth keeping, and the bigger
# side counts more. when splitting stops, the more common label wins (0 on a tie)
def grow(rows, depth=2):
    """Build a tree from (feature dictionary, label) pairs."""
    positives = sum(label for _, label in rows)
    leaf = int(positives > len(rows) / 2)
    best_score = gini(rows)
    if depth == 0 or best_score == 0:
        return leaf

    best = None
    for feature in rows[0][0]:
        values = sorted({features[feature] for features, _ in rows})
        for low, high in zip(values, values[1:]):
            threshold = (low + high) / 2
            left = [row for row in rows if row[0][feature] <= threshold]
            right = [row for row in rows if row[0][feature] > threshold]
            score = (len(left) * gini(left) + len(right) * gini(right)) / len(rows)
            if score < best_score:
                best_score = score
                best = feature, threshold, left, right

    if best is None:
        return leaf
    feature, threshold, left, right = best
    return Split(feature, threshold, grow(left, depth - 1), grow(right, depth - 1))

# follow the cutoffs the tree already learned. at or below goes left, above goes right
# once there's a label instead of another cutoff, that's the guess for this person
def predict(tree, features):
    """Follow one person's measurements down to a class label."""
    while isinstance(tree, Split):
        tree = tree.left if features[tree.feature] <= tree.threshold else tree.right
    return tree
