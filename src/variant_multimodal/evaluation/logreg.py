
from pathlib import Path

import torch
import polars as pl
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)

# 1. Load saved embeddings
embedding_path = Path(
    "artifacts/nucleotide-transformer-v2-50m-multi-species/13-11-2026_10-48-51.53765904/ref_embeddings.pt"
)

payload = torch.load(
    embedding_path,
    map_location="cpu",
    weights_only=True,
)

# 2. Combine batches into one matrix
X = torch.cat(
    payload["embeddings"],
    dim=0
).numpy()

# 3. Load labels
df = pl.read_parquet(
    "dataset_store/raw_files/seqs.parquet"
)

y = np.array(df["label"].to_list())

# 4. Check alignment
assert len(X) == len(y)

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# 6. Train linear probe
classifier = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
)

classifier.fit(X_train, y_train)

# 7. Evaluate
predictions = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)[:, 1]

print(classification_report(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))
