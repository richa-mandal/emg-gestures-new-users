# EMG gestures for new users

**Can a computer read hand gestures from the muscles of someone it has never met?**

An armband that measures muscle activity (EMG) can recognise hand gestures, for example to control a prosthetic hand or a robot. Models often look excellent on paper. This project measures what happens when a new person puts the armband on, and how much of their own data it takes to fix it.

![Accuracy against the amount of calibration data](results/calibration.png)

## What I found

1. **90% on paper, 45% in real life.** If you shuffle all the data and test on a random part of it, the model gets 90%. For a person it has never seen, the same type of model gets 45%.
2. **One minute of calibration beats 20 other people's data.** With 55 seconds of the new person's own labelled data, a very simple model reaches 77%. That is better than the big model for all 21 people. With 220 seconds it reaches 90%.
3. **Adding other people's data did not help** once there was some calibration data. The model trained on both stayed behind the one trained on the new person alone.
4. **A small neural network was no better** than classic features here (42% against 45%, not a significant difference).

![Every person before and after calibration](results/people.png)

## Two traps that make a model look too good

| Trap | Accuracy it reports | Honest number |
|---|---|---|
| Random split: windows of the same person are in both training and test data | 90.3% | 44.6% |
| Copied person: the files of "person 21" are the same as those of person 19 | 93.8% for person 19 | 35.4% for person 19 |

The second one is a mistake in this copy of the dataset. `gestures/data.py` finds copied files by itself and removes them. Without that step, a test on "new" people would have been partly a test on known ones.

## Results

11 gestures, so guessing gives 9%. Average over 21 people. Each person is tested on a second session that no model has seen.

| Trained on | New person's labelled data | Accuracy per 0.2 s | Accuracy per 1 s (vote) |
|---|---|---|---|
| 20 other people, linear model (LDA) | none | 40.6% | 43.3% |
| 20 other people, neural network | none | 42.2% | 45.9% |
| 20 other people, boosted trees | none | 44.6% | 48.9% |
| 20 other people + new person, boosted trees | 55 s | 63.2% | 71.3% |
| | 110 s | 72.3% | 80.1% |
| | 220 s | 81.4% | 88.4% |
| **New person only, linear model (LDA)** | **55 s** | **76.6%** | **81.6%** |
| | 110 s | 85.0% | 89.4% |
| | 220 s | 89.6% | 94.1% |

For new people, the hardest gestures are the ones that look alike: a chuck grip is taken for a pinch grip 26% of the time. Rest is the easiest (79% correct). Every person's score is in [`results/per_person.csv`](results/per_person.csv).

## How it works

- **Data:** ten muscle channels at 1000 Hz, cut into windows of 200 ms. That is short enough for real-time control.
- **Features:** strength, length and wiggle rate of the signal in each channel. These are the classic features for EMG control.
- **Same scale for everyone:** each person's features are scaled with their own mean and spread. A new person needs only 55 seconds of unlabelled movement for this.
- **Fair test:** leave one person out. Train on 20 people, test on the 21st, repeat for everyone.
- **Models:** LDA, boosted trees (LightGBM) and a small convolutional network (PyTorch) on the raw signal.

## Run it

```bash
git clone https://github.com/richa-mandal/emg-gestures-new-users
cd emg-gestures-new-users
pip install -r requirements.txt
python -m pytest                   # 6 quick tests, no download needed
python get_data.py                 # about 570 MB, needs git
python evaluate.py --people 1 2    # try two people, about 3 minutes
python evaluate.py                 # all 21 people, about 35 minutes on 2 cores
python make_figures.py
```

## Files

| File | What it does |
|---|---|
| `gestures/data.py` | Reads the recordings, removes copies, cuts windows |
| `gestures/features.py` | Computes the features and puts people on the same scale |
| `gestures/models.py` | The three models |
| `evaluate.py` | All experiments; writes `results/` |

## Limits

- The two sessions were five minutes apart, and the armband stayed on. Taking it off and putting it on again would probably lower the scores.
- The network is small and trained for only four passes on a CPU. A larger one that is first trained on many people and then fine-tuned may do better.
- 21 able-bodied people, standing still. This says nothing about people with an amputation.

## Data and credits

3DC dataset, [LibEMG copy](https://github.com/LibEMG/3DCDataset). Côté-Allard et al., *A Low-Cost, Wireless, 3-D-Printed Custom Armband for sEMG Hand Gesture Recognition*, Sensors 2019, 19(12), 2811.

Code: MIT licence.
