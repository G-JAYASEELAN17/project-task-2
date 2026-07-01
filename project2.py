import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN, KMeans
from scipy.spatial.distance import cdist

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

df = pd.read_csv("creditcard.csv")

print(df.head())
print(df.shape)

df["Time"] = StandardScaler().fit_transform(df[["Time"]])
df["Amount"] = StandardScaler().fit_transform(df[["Amount"]])

X = df.drop("Class", axis=1).values
y = df["Class"].values

results = []

def evaluate_model(name, y_true, pred, color):

    acc = accuracy_score(y_true, pred)
    pre = precision_score(y_true, pred, zero_division=0)
    rec = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    auc = roc_auc_score(y_true, pred)

    print("\n==============================")
    print(name)
    print("==============================")

    print("Accuracy :", acc)
    print("Precision:", pre)
    print("Recall   :", rec)
    print("F1 Score :", f1)
    print("AUC ROC  :", auc)

    print(classification_report(
        y_true,
        pred,
        zero_division=0
    ))

    cm = confusion_matrix(y_true, pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[0, 1]
    )

    disp.plot(cmap=color)

    plt.title(name + " Confusion Matrix")

    plt.show()

    fpr, tpr, _ = roc_curve(y_true, pred)

    plt.figure(figsize=(6, 5))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label="AUC = %.3f" % auc
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="red"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(name + " ROC Curve")

    plt.legend()

    plt.grid()

    plt.show()

    results.append([
        name,
        acc,
        pre,
        rec,
        f1,
        auc
    ])


print("\nRunning Isolation Forest...")

iso = IsolationForest(
    contamination=0.0017,
    random_state=42
)

pred = iso.fit_predict(X)

pred = np.where(pred == -1, 1, 0)

evaluate_model(
    "Isolation Forest",
    y,
    pred,
    "Blues"
)


print("\nRunning DBSCAN...")

SAMPLE_SIZE = 20000
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X), size=min(SAMPLE_SIZE, len(X)), replace=False)

X_db = X[sample_idx]
y_db = y[sample_idx]

db = DBSCAN(
    eps=2,
    min_samples=10
)

pred = db.fit_predict(X_db)

pred = np.where(pred == -1, 1, 0)

evaluate_model(
    "DBSCAN",
    y_db,
    pred,
    "Greens"
)


print("\nRunning K-Means...")

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

distance = np.min(
    cdist(
        X,
        kmeans.cluster_centers_,
        metric="euclidean"
    ),
    axis=1
)

threshold = np.percentile(
    distance,
    99.9
)

pred = np.where(
    distance > threshold,
    1,
    0
)

evaluate_model(
    "K-Means",
    y,
    pred,
    "Oranges"
)



result = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "AUC ROC"
    ]
)

print("\n================ MODEL COMPARISON ================\n")
print(result)


plt.figure(figsize=(8, 5))

bars = plt.bar(
    result["Model"],
    result["Accuracy"]
)

plt.title("Accuracy Comparison")

plt.ylabel("Accuracy")

plt.ylim(0.98, 1.00)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.0002,
        f"{height:.4f}",
        ha="center"
    )

plt.grid(axis="y")

plt.show()


plt.figure(figsize=(8, 5))

bars = plt.bar(
    result["Model"],
    result["Precision"]
)

plt.title("Precision Comparison")

plt.ylabel("Precision")

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.3f}",
        ha="center"
    )

plt.grid(axis="y")

plt.show()



plt.figure(figsize=(8, 5))

bars = plt.bar(
    result["Model"],
    result["Recall"]
)

plt.title("Recall Comparison")

plt.ylabel("Recall")

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.3f}",
        ha="center"
    )

plt.grid(axis="y")

plt.show()



plt.figure(figsize=(8, 5))

bars = plt.bar(
    result["Model"],
    result["F1 Score"]
)

plt.title("F1 Score Comparison")

plt.ylabel("F1 Score")

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.3f}",
        ha="center"
    )

plt.grid(axis="y")

plt.show()


plt.figure(figsize=(8, 5))

bars = plt.bar(
    result["Model"],
    result["AUC ROC"]
)

plt.title("AUC ROC Comparison")

plt.ylabel("AUC ROC")

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.3f}",
        ha="center"
    )

plt.grid(axis="y")

plt.show()


best = result.loc[result["F1 Score"].idxmax()]

print("\n===================================")
print("        BEST MODEL")
print("===================================")

print(best)

print("\nReason:")
print(
    f"{best['Model']} achieved the highest F1 Score "
    "while maintaining strong Precision, Recall, and AUC-ROC, "
    "making it the most effective model for detecting fraudulent "
    "credit card transactions."
)