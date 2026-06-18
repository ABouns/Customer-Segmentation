"""Generate a synthetic customer dataset with latent behavioural segments.

Four hidden segments are sampled with distinct spending / frequency / recency
profiles, then mixed and shuffled. The segment label is *dropped* from the output
so the clustering notebook has to recover the structure itself — but because the
structure is real, K-means finds genuine, interpretable clusters.

Run:  python data/generate_data.py
Output: data/customers.csv  (1200 rows)
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2024)

# (name, size, [recency_days, freq_orders, avg_basket, tenure_months])
SEGMENTS = {
    "Champions":      (300, [20,  24, 180, 40], [12,  6,  50, 14]),
    "Loyal":          (350, [45,  12, 110, 30], [18,  4,  35, 12]),
    "Bargain":        (300, [60,  10,  45, 22], [25,  4,  15, 10]),
    "At-risk/New":    (250, [160,  3,  70, 8],  [50,  2,  40,  6]),
}


def main() -> None:
    frames = []
    for name, (n, mean, sd) in SEGMENTS.items():
        recency = RNG.normal(mean[0], sd[0], n).clip(1, 365)
        freq = RNG.normal(mean[1], sd[1], n).clip(1, None).round()
        basket = RNG.normal(mean[2], sd[2], n).clip(5, None)
        tenure = RNG.normal(mean[3], sd[3], n).clip(1, 60).round()
        frames.append(pd.DataFrame({
            "recency_days": recency.round(0),
            "frequency": freq,
            "avg_basket_value": basket.round(2),
            "tenure_months": tenure,
            "_segment": name,            # ground truth, for later validation only
        }))

    df = pd.concat(frames, ignore_index=True)
    df["monetary_total"] = (df["frequency"] * df["avg_basket_value"]).round(2)
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)
    df.insert(0, "customer_id", [f"C{10000+i}" for i in range(len(df))])

    df.to_csv("data/customers.csv", index=False)
    print(f"Wrote data/customers.csv: {len(df)} rows, "
          f"{df['_segment'].nunique()} latent segments")


if __name__ == "__main__":
    main()
