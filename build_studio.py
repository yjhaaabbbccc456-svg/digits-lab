"""Train and export the four-model Digits Lab. All fitting uses training images only."""
import base64
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from build_lab import read_rows
from experiment import vote, neighbors

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT / "docs/studio.html"
SEED = 42
EPOCHS = 48
NAMES = ["knn", "svm", "forest", "mlp"]


def packed(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode("ascii")


def network(model):
    return packed(np.concatenate([item.ravel() for layer in
                                  zip(model.coefs_, model.intercepts_) for item in layer]))


def tree_data(est):
    # Split nodes [pixel, threshold, left, right]. Leaves store only nonzero class masses.
    t = est.tree_
    out = []
    for j, left in enumerate(t.children_left):
        if left >= 0:
            out.append([int(t.feature[j]), float(t.threshold[j]), int(left), int(t.children_right[j])])
        else:
            p = t.value[j, 0]
            out.append([-1] + [v for k in np.flatnonzero(p) for v in (int(k), float(p[k]))])
    return out


def source():
    raw, labels = load_digits(return_X_y=True)
    rows = read_rows("split")
    if sorted(int(r["id"]) for r in rows) != list(range(len(labels))):
        raise ValueError("Invalid split")
    train, test = [np.array([int(r["id"]) for r in rows if r["subset"] == key])
                   for key in ("train", "test")]
    if (len(train), len(test)) != (1437, 360):
        raise ValueError("Expected the report split")
    return raw, labels, train, test


def knn_predict(bank, labels, x):
    ids = neighbors(bank, x, 3)
    ys = labels[ids]
    p = (ys[:, :, None] == np.arange(10)).mean(1)
    return vote(ys), p, ids


def train_all():
    raw, y, train, test = source()
    x = raw / 16
    a, b = x[train], y[train]
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    svm = CalibratedClassifierCV(LinearSVC(C=1.0, dual=False, random_state=SEED),
                                 cv=folds, method="sigmoid", ensemble=False).fit(a, b)
    calibrated = svm.calibrated_classifiers_[0]
    linear = calibrated.estimator
    forest = RandomForestClassifier(n_estimators=48, random_state=SEED, n_jobs=1).fit(a, b)
    net = MLPClassifier(hidden_layer_sizes=(24, 16), activation="relu",
                        batch_size=64, learning_rate_init=.005, random_state=SEED)
    history = []
    for epoch in range(1, EPOCHS+1):
        net.partial_fit(a, b, classes=np.arange(10))
        probs = net.predict_proba(a)
        history.append(dict(epoch=epoch, weights=network(net), loss=float(log_loss(b, probs)),
                            acc=float(np.mean(probs.argmax(1) == b))))
    pca = PCA(n_components=3, svd_solver="full").fit(a)
    pred, probs, near = knn_predict(raw[train], b, raw[test])
    predictions = [pred]
    probabilities = [probs]
    for model in (svm, forest, net):
        predictions.append(model.predict(x[test]))
        probabilities.append(model.predict_proba(x[test]))
    pred = np.stack(predictions, axis=1)
    correct = (pred == y[test, None])
    # Resolve the intro from a correctly classified held-out 8, not a fixed output.
    candidates = np.flatnonzero((y[test] == 8) & correct.all(1))
    start = 654 if 654 in test[candidates] else int(test[candidates[0]])
    errors = [dict(id=int(test[j]), pred=row.tolist()) for j, row in enumerate(pred)
              if not correct[j].all()]
    payload = dict(train=train.tolist(), test=test.tolist(), labels=y.tolist(),
                   images=base64.b64encode(raw.astype("u1").tobytes()).decode(),
                   svm=dict(w=linear.coef_.tolist(), b=linear.intercept_.tolist(),
                            ab=[[float(c.a_), float(c.b_)] for c in calibrated.calibrators]),
                   forest=[tree_data(est) for est in forest.estimators_],
                   history=history, sizes=[64, 24, 16, 10], start=start,
                   pca=dict(mean=pca.mean_.tolist(), axes=pca.components_.tolist(),
                            variance=pca.explained_variance_ratio_.tolist()),
                   hits=correct.sum(0).tolist(), errors=errors)
    refs = dict(labels=pred.tolist(), probabilities=np.stack(probabilities, axis=1).tolist(),
                neighbors=train[near].tolist(), projections=pca.transform(x[test]).tolist())
    return payload, refs


def render(payload):
    html = (ROOT / "studio.html.in").read_text(encoding="utf-8")
    for key, file in [("ENGINE", "inference.js"), ("SCENE", "intro.js"), ("UI", "studio.js")]:
        html = html.replace("{{"+key+"}}", (ROOT / file).read_text(encoding="utf-8"))
    return html.replace("{{MODEL}}", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def write_report(payload, refs, target):
    with target.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "true", *NAMES, *[m+"_max" for m in NAMES], "distinct"])
        for sid, row, p in zip(payload["test"], refs["labels"], refs["probabilities"]):
            out.writerow([sid, payload["labels"][sid], *row, *[max(v) for v in p], len(set(row))])


if __name__ == "__main__":
    with threadpool_limits(1):
        model, ref = train_all()
    STUDIO.write_text(render(model), encoding="utf-8", newline="\n")
    write_report(model, ref, ROOT / "results/studio.csv")
    print("Held-out correct / 360", dict(zip(NAMES, model["hits"])))
