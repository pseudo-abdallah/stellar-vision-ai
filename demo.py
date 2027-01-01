"""Compare both saved detectors on one validation scene."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from astrolearn import (
    ROOT, SmallCNN, classical_score, get_centres, load_data,
    match_detections, nms_points, predict_probs, set_seed,
)


def render(index):
    if not 1400 <= index < 1700:
        raise ValueError("Choose a validation scene from 1400 to 1699.")
    set_seed()
    data = load_data()
    image = data["images"][index].astype(np.float32) / 255
    truth = get_centres(data, index)
    results = ROOT / "results"
    metrics = json.loads((results / "metrics.json").read_text())
    model = SmallCNN()
    model.load_state_dict(torch.load(results / "best_model.pt", map_location="cpu", weights_only=True))
    peaks = nms_points(classical_score(image, sigma=1.1), metrics["baseline_threshold"])
    cnn = nms_points(predict_probs(model, data, [index])[0], metrics["cnn_threshold"])

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), facecolor="#0b1424")
    fig.subplots_adjust(left=.025, right=.975, bottom=.12, top=.88, wspace=.055)
    for ax, title, points in zip(axes, ["Simulated field", "Gaussian peaks", "Small CNN"], [None, peaks, cnn]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=.8, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, color="white", loc="left", pad=10, weight="bold")
        caption = f"Scene {index}   /   {len(truth)} stars"
        if points is not None:
            tp, fp, fn, _ = match_detections(points, truth)
            caption = f"{tp} matched    {fn} missed    {fp} false"
            ax.scatter(*truth.T, s=135, facecolors="none", edgecolors="#58f5cd", lw=1)
            ax.scatter(*points.T, s=25, marker="x", color="#ff9669", lw=1.3)
        ax.text(0, -.08, caption, transform=ax.transAxes, color="#c3d4ed", fontsize=11)
    path = ROOT / f"demo-{index}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, default=1537, help="Validation index (1400–1699)")
    render(parser.parse_args().scene)
