# StellarVision AI – Deep Learning for Astronomical Star Detection

Can a small neural network find faint stars that a Gaussian peak detector misses? On 300 synthetic validation images, a **9,441-parameter PyTorch CNN** reduced missed stars from **74 to 1**. The trade-off was seven additional false detections and slightly less precise centre estimates.

![Scene 1537 with 28 true stars. The Gaussian detector finds 25 and the CNN finds all 28.](results/preview.png)

Teal circles mark known centres. Orange crosses mark detections. This example highlights a failure of the Gaussian detector. For the reverse case, try scene 1664, where the CNN adds four false detections.

## Run the comparison

Use Python 3.12 in a virtual environment. A CPU is sufficient. The first run recreates 2,000 images from fixed seeds. The trained weights are included.

```bash
git clone https://github.com/pseudo-abdallah/stellar-vision-ai.git
cd stellar-vision-ai
python -m pip install -r requirements.txt
python demo.py --scene 1537
python demo.py --scene 1664
```

Open the resulting `demo-1537.png` and `demo-1664.png` files. The demo accepts validation indices 1400 through 1699.

## How the detectors compare

The [simulator](astrolearn.py) places 10–40 Gaussian stars in each 128 × 128 grayscale field and varies brightness, width, background and noise. Each image has its own seed. The [split manifest](data/split_manifest.csv) assigns 1,400 images to training, 300 to validation and 300 to a reserved test set.

- **Gaussian detector** smooths the image, estimates background and noise, and selects local peaks above a tuned threshold.
- **CNN** learns a centre probability map using weighted binary cross-entropy and Adam on 32 × 32 crops. It processes entire images at inference.
- **Scoring** matches predictions to known centres nearest-first, allowing one match per star within three pixels. Counts are pooled across 7,533 validation stars.

| Initial run | Precision | Recall | F1 | Missed | False detections | Mean centre error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian peaks | 99.99% | 99.02% | 99.50% | 74 | 1 | 0.389 px |
| Small CNN | 99.89% | 99.99% | 99.94% | 1 | 8 | 0.421 px |

The [initial results](results/metrics.json) use the same validation images for selecting thresholds, choosing the CNN epoch and reporting performance. The test set remains untouched. Performance on real telescope images is unknown.

## What changed under noise?

In a [separate experiment](results/experiments/noise_robustness.csv), the retrained reference CNN led on the original images. With added Gaussian noise at a standard deviation of 0.05 on a 0–1 scale, CNN precision fell to 94.62%. The Gaussian detector retained the higher F1 score.

| Extra noise SD | Gaussian F1 | Reference CNN F1 |
| ---: | ---: | ---: |
| 0 | 99.50% | 99.87% |
| 0.025 | 99.49% | 99.72% |
| 0.050 | 99.23% | 97.07% |

The reference model used seed 439 and fixed crop schedules for controlled comparisons. Thresholds stayed fixed as noise increased. Across [six fits with two seeds](results/experiments/comparison_by_seed.csv), augmentation improved F1 by at most 0.02 percentage points. Increasing training data from 500 to 1,400 scenes helped one seed and slightly hurt the other.

## Reproduce the results

```bash
python verify.py
python experiments.py --verify
```

The first command checks dataset generation, one-to-one matching and both initial F1 scores. The second checks the six follow-up models against saved scores. Neither command retrains the models.

To rerun the noise experiment, use `python experiments.py --robustness`. To retrain the initial CNN, use `python astrolearn.py --train --epochs 6`. These commands update files in `results/`, so use a separate working copy to preserve the original measurements.

## Credits

A CpE 439 Deep Learning team project by Naser Jamal Alenezi, Meziad Turki Almutairi and Abdullah Abdelmonem Ibrahim. ChatGPT assisted with debugging, syntax corrections, report editing, the visual demo and repository preparation.
