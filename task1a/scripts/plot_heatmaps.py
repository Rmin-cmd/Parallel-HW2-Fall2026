#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt


cases = [
    (
        "results/heat_256_k1.csv",
        "plots/heat_256_k1.png",
        "G=256, K=1"
    ),
    (
        "results/heat_256_k20.csv",
        "plots/heat_256_k20.png",
        "G=256, K=20"
    ),
    (
        "results/heat_256_k100.csv",
        "plots/heat_256_k100.png",
        "G=256, K=100"
    ),
]


for input_file, output_file, title in cases:

    grid = np.loadtxt(
        input_file,
        delimiter=","
    )

    plt.figure(figsize=(6, 5))

    image = plt.imshow(
        grid,
        origin="upper",
        vmin=0,
        vmax=100
    )

    plt.colorbar(
        image,
        label="Temperature"
    )

    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.close()
