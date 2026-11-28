import polars as pl
import matplotlib.pyplot as plt

df = pl.read_parquet("ntv3_predictions.parquet")

pathogenic = df.filter(pl.col("pathogenic"))["alt_probability"].to_numpy()
non_pathogenic = df.filter(~pl.col("pathogenic"))["alt_probability"].to_numpy()

plt.figure(figsize=(9, 5))

plt.hist(
    non_pathogenic,
    bins=40,
    density=True,
    alpha=0.5,
    color="steelblue",
    label=f"Non-pathogenic (n={len(non_pathogenic)})",
)

plt.hist(
    pathogenic,
    bins=40,
    density=True,
    alpha=0.6,
    color="crimson",
    label=f"Pathogenic (n={len(pathogenic)})",
)

plt.xlabel("NTv3 probability assigned to ALT nucleotide")
plt.ylabel("Density")
plt.title("ALT nucleotide probability distributions")
plt.legend()
plt.tight_layout()
plt.show()
