"""Quick tests on made-up signals, so they run without the dataset."""

import numpy as np
import pytest

import evaluate
from gestures import data, features, models


@pytest.fixture(scope="module")
def easy():
    """Three people, 11 gestures, 8 cycles. Each gesture has its own pattern over ten channels."""
    rng = np.random.default_rng(0)
    pattern = rng.uniform(0.2, 5, (11, 10))
    parts, labels = [], []
    for person in (1, 2, 3):
        loudness = rng.uniform(50, 400)
        for cycle in range(8):
            for gesture in range(11):
                x = rng.normal(size=(12, 10, data.WINDOW)) * pattern[gesture][:, None] * loudness
                parts.append(x.astype(np.float32))
                labels += [(gesture, person, cycle)] * 12
    gesture, person, cycle = np.array(labels).T
    return data.Windows(np.concatenate(parts), gesture, person, cycle)


def test_windows_overlap_by_half():
    windows = data.cut(np.arange(1000.0)[:, None])
    assert windows.shape == (9, 1, data.WINDOW)
    assert windows[1, 0, 0] == data.STEP


def test_copied_recordings_are_dropped(tmp_path):
    def write(person, gesture, text):
        folder = tmp_path / f"Participant{person}" / "train" / "EMG"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"3dc_EMG_gesture_0_{gesture}.txt").write_text(text)

    for gesture in range(3):
        write(1, gesture, f"a{gesture}")
        write(2, gesture, f"a{gesture}")             # person 2 is a complete copy of person 1
        write(3, gesture, f"c{gesture}")
        write(4, gesture, f"c{gesture}" if gesture == 0 else f"d{gesture}")   # one shared file
    kept = data.drop_shared_recordings(data.list_recordings(tmp_path))
    assert {key[0] for key in kept} == {1, 3, 4}
    assert (3, 0, 0) not in kept and (4, 0, 0) not in kept
    assert len(kept) == 3 + 2 + 2


def test_scaling_removes_loudness(easy):
    raw = features.extract(easy.x)
    louder = features.extract(easy.x * 3)
    everyone = np.ones(len(raw), dtype=bool)
    a = features.standardise(raw, easy.person, everyone)
    b = features.standardise(louder, easy.person, everyone)
    assert np.allclose(a, b, atol=0.05)


def test_new_person_is_scaled_with_their_first_cycle_only(easy):
    mask = evaluate.reference_mask(easy, person=2, cycles=1)
    assert set(easy.cycle[mask & (easy.person == 2)]) == {0}
    assert set(easy.cycle[mask & (easy.person == 1)]) == {0, 1, 2, 3}


def test_models_recognise_easy_gestures_of_a_new_person(easy):
    new = easy.person == 3
    everyone = np.ones(len(new), dtype=bool)
    z = features.standardise(features.extract(easy.x), easy.person, everyone)
    lda = models.lda().fit(z[~new], easy.gesture[~new])
    assert np.mean(lda.predict(z[new]) == easy.gesture[new]) > 0.95

    x = features.scale_signal(easy.x, easy.person, everyone)
    net = models.train_convnet(x[~new], easy.gesture[~new], epochs=8, batch=64)
    assert np.mean(models.predict_convnet(net, x[new]) == easy.gesture[new]) > 0.8


def test_vote_fixes_single_mistakes(easy):
    one = easy.pick((easy.person == 1) & (easy.cycle == 0))
    predicted = one.gesture.copy()
    predicted[::12] = 10 - predicted[::12]            # one wrong window per recording
    assert evaluate.vote_accuracy(one, predicted) == 1.0
