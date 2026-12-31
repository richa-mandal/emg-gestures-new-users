"""Test every model on people it has never seen, and measure what calibration adds.

    python evaluate.py                 # all 21 people, about 30 minutes on a laptop CPU
    python evaluate.py --people 1 2    # just a few people
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gestures import data, features, models

CALIBRATION = [1, 2, 4]        # labelled cycles from the new person; one cycle is 55 s
VOTE = 10                      # windows in a one-second majority vote


def vote_accuracy(windows, predicted):
    """Accuracy when ten windows in a row (one second) vote together."""
    table = pd.DataFrame({"cycle": windows.cycle, "gesture": windows.gesture, "guess": predicted})
    right = []
    for (_, gesture), recording in table.groupby(["cycle", "gesture"]):
        guesses = recording.guess.to_numpy()
        for start in range(0, len(guesses) - VOTE + 1, VOTE):
            votes = np.bincount(guesses[start : start + VOTE], minlength=models.CLASSES)
            right.append(votes.argmax() == gesture)
    return np.mean(right)


def reference_mask(windows, person, cycles):
    """Which windows set the scale: session 1 for known people, only `cycles` for the new one."""
    limit = np.where(windows.person == person, cycles, 4)
    return windows.cycle < limit


def evaluate_person(windows, raw_features, person):
    """Train on everyone else, test on this person's second session."""
    new = windows.person == person
    test = new & (windows.cycle >= 4)
    y, truth = windows.gesture, windows.gesture[test]
    rows = []

    def record(method, cycles, predicted):
        rows.append({
            "person": person, "method": method, "calibration_cycles": cycles,
            "accuracy": np.mean(predicted == truth),
            "accuracy_1s_vote": vote_accuracy(windows.pick(test), predicted),
        })

    # 1. No labels from the new person. The scale comes from one unlabelled cycle.
    reference = reference_mask(windows, person, 1)
    z = features.standardise(raw_features, windows.person, reference)
    record("LDA, other people", 0, models.lda().fit(z[~new], y[~new]).predict(z[test]))
    record("Boosting, other people", 0, models.boosting().fit(z[~new], y[~new]).predict(z[test]))
    signal = features.scale_signal(windows.x, windows.person, reference)
    net = models.train_convnet(signal[~new], y[~new])
    predicted = models.predict_convnet(net, signal[test])
    record("Neural network, other people", 0, predicted)

    # 2. A few labelled cycles from the new person.
    for cycles in CALIBRATION:
        own = new & (windows.cycle < cycles)
        z = features.standardise(raw_features, windows.person, reference_mask(windows, person, cycles))
        record("LDA, own data only", cycles, models.lda().fit(z[own], y[own]).predict(z[test]))
        both = ~new | own
        weight = np.where(own, np.sum(~new) / np.sum(own), 1.0)[both]     # own data counts for half
        model = models.boosting().fit(z[both], y[both], sample_weight=weight)
        record("Boosting, other people + own data", cycles, model.predict(z[test]))
    return rows, pd.DataFrame({"truth": truth, "predicted": predicted, "person": person})


def random_split_accuracy(windows, raw_features):
    """The common mistake: shuffle all windows, so every person is in train and test."""
    order = np.random.default_rng(0).permutation(len(raw_features))
    test, train = np.split(order, [len(order) // 5])
    model = models.boosting().fit(raw_features[train], windows.gesture[train])
    return np.mean(model.predict(raw_features[test]) == windows.gesture[test])


def duplicate_accuracy():
    """What happens to person 19 if their copy, 'person 21', stays in the training data."""
    windows = data.load(keep_shared=True)
    z = features.standardise(features.extract(windows.x), windows.person, windows.cycle < 4)
    new = windows.person == 19
    test = new & (windows.cycle >= 4)
    scores = {}
    for name, train in {"copy kept": ~new, "copy removed": ~new & (windows.person != 21)}.items():
        model = models.boosting().fit(z[train], windows.gesture[train])
        scores[name] = np.mean(model.predict(z[test]) == windows.gesture[test])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--people", type=int, nargs="*")
    args = parser.parse_args()

    windows = data.load()
    raw_features = features.extract(windows.x)
    people = args.people or np.unique(windows.person)
    rows, guesses = [], []
    for person in people:
        new_rows, guess = evaluate_person(windows, raw_features, person)
        rows += new_rows
        guesses.append(guess)
        print(person, {r["method"][:18] + f" k={r['calibration_cycles']}": round(r["accuracy"], 2) for r in new_rows}, flush=True)

    table = pd.DataFrame(rows)
    print(table.groupby(["calibration_cycles", "method"])[["accuracy", "accuracy_1s_vote"]].mean().round(3))
    if args.people:
        return

    Path("results").mkdir(exist_ok=True)
    table.round(4).to_csv("results/per_person.csv", index=False)
    pd.concat(guesses).groupby(["truth", "predicted"]).size().unstack(fill_value=0).to_csv("results/confusion_new_people.csv")
    traps = {"random split of windows": random_split_accuracy(windows, raw_features)}
    traps |= {f"person 19, {k}": v for k, v in duplicate_accuracy().items()}
    pd.Series(traps, name="accuracy").round(4).to_csv("results/evaluation_traps.csv", index_label="setup")
    print(traps)


if __name__ == "__main__":
    main()
