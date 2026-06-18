# Customer Segmentation (Unsupervised ML)

Discovering actionable customer segments from behavioural data — **recency,
frequency, basket value and tenure** — with K-means clustering. No labels are used to
train; the segments are found from the data and then profiled for the business.

## Approach

1. **EDA & scaling** — standardise features (K-means is distance-based).
2. **Model selection** — pick *k* with the elbow method + silhouette score.
3. **Cluster** — fit K-means and assign every customer to a segment.
4. **Validate** — Adjusted Rand Index against held-out ground truth (synthetic data).
5. **Visualise** — project to 2-D with PCA.
6. **Profile** — describe each segment and tie it to a marketing action.

![Choosing k](images/choose_k.png)
![Clusters in PCA space](images/clusters_pca.png)
![Segment profiles](images/segment_profiles.png)

## Segments found

| Segment | Behaviour | Suggested action |
|---------|-----------|------------------|
| Champions | recent, frequent, big baskets | VIP / rewards |
| Loyal | steady mid-spend, long tenure | upsell, retain |
| Bargain hunters | frequent, small baskets | bundles, margin-aware offers |
| At-risk / new | high recency, few orders | win-back & onboarding |

## What's inside

```
customer-segmentation/
├── data/
│   ├── generate_data.py     # builds the synthetic dataset (4 latent segments)
│   └── customers.csv        # 1,200 customers
├── notebooks/
│   └── segmentation.ipynb   # full clustering analysis (outputs included)
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python data/generate_data.py
jupyter notebook notebooks/segmentation.ipynb
```

## Techniques

`StandardScaler`, `KMeans`, elbow + `silhouette_score` for choosing *k*, `PCA` for
visualisation, and `adjusted_rand_score` to validate against the latent labels.

## Notes

Data is **synthetic** — four latent segments are mixed and their labels hidden, so the
clustering is both realistic and verifiable. No external download required.

---
Part of my [data & ML portfolio](https://github.com/ABouns).
