"""Machine-learning engine: training, model registry, valuation and explainability.

Pipeline
--------
* Preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical) in a ColumnTransformer.
* Regression (price in ₹ lakh): Linear, Ridge, Random Forest, Gradient Boosting.
* Classification (price segment Budget / Mid-range / Premium): Logistic Regression, Random Forest,
  Gradient Boosting.
* Evaluation: stratified 80/20 hold-out split + 5-fold cross-validation.
* Selection: best hold-out R^2 (regression) and best accuracy (classification).
* Price range: 80 % interval from the 10th / 90th percentile of the test-set errors.
* Explainability: exact additive contributions of the linear price model
  (prediction = baseline + sum of per-feature contributions).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import __version__
from .config import (ACTIONABLE, CATEGORICAL, CV_FOLDS, DATA_FILE, DEAL_BANDS, FEATURE_SPEC, FEATURES,
                     LABELS, MODEL_DIR, MODEL_FILE, MODEL_META, NUMERIC, RANDOM_STATE, SEGMENTS, TEST_SIZE,
                     get_logger)
from .data import load_dataset

log = get_logger(__name__)


# --------------------------------------------------------------------------- building blocks
def make_pipeline(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def _base_feature(transformed_name: str) -> str:
    col = transformed_name.split("__", 1)[1]
    return next((c for c in CATEGORICAL if col.startswith(c + "_")), col)


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def deal_for(asking: float, fair: float) -> str:
    """Compare an asking price with the model's fair value."""
    gap = asking / fair - 1
    return next(d for d, cut in DEAL_BANDS if gap >= cut)


def grouped_importance(pipeline: Pipeline) -> pd.Series:
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    raw = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_).ravel()
    imp = pd.Series(raw, index=[_base_feature(n) for n in names]).groupby(level=0).sum()
    return (imp / imp.sum()).sort_values(ascending=False)


REGRESSORS = {
    "Ridge Regression": lambda: Ridge(alpha=1.0),
    "Linear Regression": LinearRegression,
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}
CLASSIFIERS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}


# --------------------------------------------------------------------------- training
def train(df: pd.DataFrame | None = None) -> dict:
    """Train, evaluate and select models. Returns a model bundle (dict)."""
    df = load_dataset() if df is None else df
    started = datetime.now(timezone.utc)
    X, y_price, y_seg = df[FEATURES], df["price_lakh"], df["segment"]
    X_tr, X_te, yp_tr, yp_te, ys_tr, ys_te = train_test_split(
        X, y_price, y_seg, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_seg)
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y_seg))

    reg_rows, reg_fitted = [], {}
    for name, factory in REGRESSORS.items():
        pipe = make_pipeline(factory()).fit(X_tr, yp_tr)
        pred = pipe.predict(X_te)
        cv = cross_val_score(make_pipeline(factory()), X, y_price, cv=folds, scoring="r2")
        reg_fitted[name] = (pipe, pred)
        reg_rows.append({"Model": name, "R²": r2_score(yp_te, pred), "MAE": mean_absolute_error(yp_te, pred),
                         "RMSE": float(np.sqrt(np.mean((yp_te - pred) ** 2))),
                         "MAPE": mean_absolute_percentage_error(yp_te, pred),
                         "CV R²": cv.mean(), "CV R² std": cv.std()})
    reg_table = pd.DataFrame(reg_rows).sort_values(["R²", "CV R²"], ascending=False, kind="stable").reset_index(drop=True)
    best_reg = reg_table.loc[0, "Model"]
    regressor, reg_pred = reg_fitted[best_reg]
    resid = reg_pred - yp_te.to_numpy()
    interval = (float(np.percentile(resid, 10)), float(np.percentile(resid, 90)))

    cls_rows, cls_fitted = [], {}
    for name, factory in CLASSIFIERS.items():
        pipe = make_pipeline(factory()).fit(X_tr, ys_tr)
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)
        cv = cross_val_score(make_pipeline(factory()), X, y_seg, cv=folds, scoring="accuracy")
        cls_fitted[name] = (pipe, pred, proba)
        cls_rows.append({"Model": name, "Accuracy": accuracy_score(ys_te, pred),
                         "Precision (macro)": precision_score(ys_te, pred, average="macro"),
                         "Recall (macro)": recall_score(ys_te, pred, average="macro"),
                         "F1 (macro)": f1_score(ys_te, pred, average="macro"),
                         "ROC AUC": roc_auc_score(ys_te, proba, multi_class="ovr", labels=pipe.classes_),
                         "CV accuracy": cv.mean()})
    cls_table = pd.DataFrame(cls_rows).sort_values(["Accuracy", "ROC AUC"], ascending=False, kind="stable").reset_index(drop=True)
    best_cls = cls_table.loc[0, "Model"]
    classifier, cls_pred, cls_proba = cls_fitted[best_cls]
    roc = {}
    for i, seg in enumerate(classifier.classes_):
        fpr, tpr, _ = roc_curve((ys_te == seg).astype(int), cls_proba[:, i])
        roc[seg] = (fpr, tpr, float(roc_auc_score((ys_te == seg).astype(int), cls_proba[:, i])))

    # Explainer: the best regressor if it is linear (exact), otherwise the linear model.
    explainer = regressor if hasattr(regressor.named_steps["model"], "coef_") else reg_fitted["Linear Regression"][0]
    x_mean = _dense(explainer.named_steps["prep"].transform(X_tr)).mean(axis=0)
    baseline = float(explainer.named_steps["model"].intercept_ + x_mean @ explainer.named_steps["model"].coef_)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    bundle = {
        "regressor": regressor, "classifier": classifier, "explainer": explainer,
        "explainer_mean": x_mean, "baseline": baseline, "interval": interval,
        "best_reg": best_reg, "best_cls": best_cls, "reg_table": reg_table, "cls_table": cls_table,
        "confusion": confusion_matrix(ys_te, cls_pred, labels=list(SEGMENTS)),
        "importance": grouped_importance(reg_fitted["Random Forest"][0]),
        "roc": roc,
        "test_actual": yp_te.to_numpy(), "test_pred": reg_pred, "test_segment": ys_te.to_numpy(),
        "n_train": len(X_tr), "n_test": len(X_te),
        "market_average": float(yp_tr.mean()),
        "meta": {
            "app_version": __version__, "trained_at": started.isoformat(timespec="seconds"),
            "training_seconds": round(elapsed, 1), "rows": len(df),
            "data_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values).hexdigest()[:16],
            "sklearn_version": sklearn.__version__, "best_regressor": best_reg, "best_classifier": best_cls,
            "r2": round(float(reg_table.loc[0, "R²"]), 4), "mae": round(float(reg_table.loc[0, "MAE"]), 3),
            "mape": round(float(reg_table.loc[0, "MAPE"]), 4),
            "cv_r2": round(float(reg_table.loc[0, "CV R²"]), 4),
            "accuracy": round(float(cls_table.loc[0, "Accuracy"]), 4),
            "roc_auc": round(float(cls_table.loc[0, "ROC AUC"]), 4),
        },
    }
    log.info("Trained models in %.1fs: %s (R2 %.3f), %s (acc %.3f)", elapsed, best_reg,
             bundle["meta"]["r2"], best_cls, bundle["meta"]["accuracy"])
    return bundle


# --------------------------------------------------------------------------- registry
def save_bundle(bundle: dict) -> dict:
    """Save the bundle and metadata; version number increases on every save."""
    MODEL_DIR.mkdir(exist_ok=True)
    version = 1
    if MODEL_META.exists():
        try:
            version = json.loads(MODEL_META.read_text())["version"] + 1
        except Exception:
            pass
    bundle["meta"]["version"] = version
    joblib.dump(bundle, MODEL_FILE)
    MODEL_META.write_text(json.dumps(bundle["meta"], indent=2))
    log.info("Saved model registry version %s", version)
    return bundle["meta"]


def load_bundle(retrain_if_missing: bool = True) -> dict:
    """Load the saved model bundle, training a new one if none (or an incompatible one) exists."""
    try:
        bundle = joblib.load(MODEL_FILE)
        if bundle.get("meta", {}).get("sklearn_version") != sklearn.__version__:
            raise ValueError("scikit-learn version changed")
        return bundle
    except Exception as exc:  # missing, corrupt or incompatible
        if not retrain_if_missing:
            raise
        log.info("Model registry not usable (%s); training a new model", exc)
        bundle = train()
        save_bundle(bundle)
        return bundle


# --------------------------------------------------------------------------- inference
def _frame(houses) -> pd.DataFrame:
    if isinstance(houses, dict):
        houses = pd.DataFrame([houses])
    return houses[FEATURES]


def predict(bundle: dict, houses) -> pd.DataFrame:
    """Fair price, 80 % price range, price per sq ft and segment for one (dict) or many (DataFrame) houses."""
    X = _frame(houses)
    price = np.clip(bundle["regressor"].predict(X), 10, None)
    lo_err, hi_err = bundle["interval"]
    cls = bundle["classifier"]
    proba = cls.predict_proba(X)
    out = pd.DataFrame({
        "predicted_price": price.round(1),
        "price_low": np.clip(price - hi_err, 5, None).round(1),
        "price_high": (price - lo_err).round(1),
        "price_per_sqft": (price * 100000 / X["area_sqft"].astype(float).to_numpy()).round(0),
        "predicted_segment": cls.classes_[proba.argmax(axis=1)],
        "segment_confidence": proba.max(axis=1).round(4),
    }, index=X.index)
    return out


def predict_one(bundle: dict, house: dict) -> dict:
    return predict(bundle, house).iloc[0].to_dict()


def segment_probabilities(bundle: dict, house: dict) -> pd.Series:
    cls = bundle["classifier"]
    return pd.Series(cls.predict_proba(_frame(house))[0], index=cls.classes_).reindex(list(SEGMENTS))


def explain(bundle: dict, house: dict) -> pd.Series:
    """Exact additive contribution (in ₹ lakh) of each feature vs. the average house.

    baseline + contributions.sum() == linear model prediction.
    """
    pipe = bundle["explainer"]
    x = _dense(pipe.named_steps["prep"].transform(_frame(house)))[0]
    contrib = (x - bundle["explainer_mean"]) * pipe.named_steps["model"].coef_
    names = [_base_feature(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(contrib, index=names).groupby(level=0).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index)


def what_if(bundle: dict, house: dict, feature: str, values) -> pd.DataFrame:
    rows = pd.DataFrame([house] * len(values))
    rows[feature] = list(values)
    res = predict(bundle, rows)
    return pd.DataFrame({feature: list(values), "price": res["predicted_price"].to_numpy(),
                         "price_per_sqft": res["price_per_sqft"].to_numpy()})


def sensitivity(bundle: dict, house: dict, span: float = 0.15) -> pd.DataFrame:
    """Price change when each numeric feature moves down / up by `span` of its range."""
    base = predict_one(bundle, house)["predicted_price"]
    rows = []
    for name in NUMERIC:
        f = FEATURE_SPEC[name]
        delta = (f.max - f.min) * span
        lo = dict(house, **{name: max(f.min, house[name] - delta)})
        hi = dict(house, **{name: min(f.max, house[name] + delta)})
        rows.append({"feature": name, "label": LABELS[name],
                     "down": predict_one(bundle, lo)["predicted_price"] - base,
                     "up": predict_one(bundle, hi)["predicted_price"] - base})
    out = pd.DataFrame(rows)
    out["swing"] = out["up"].abs() + out["down"].abs()
    return out.sort_values("swing").reset_index(drop=True)


# Typical upgrade costs in ₹ lakh (rough market estimates, used for the ROI of each value booster)
UPGRADE_COST = {
    ("furnishing", "Unfurnished", "Semi-Furnished"): 3.0,
    ("furnishing", "Unfurnished", "Furnished"): 8.0,
    ("furnishing", "Semi-Furnished", "Furnished"): 5.0,
    "parking_spaces": 3.5,   # per space
    "bathrooms": 2.5,        # per bathroom
}


def _booster(name: str, house: dict):
    """Return (target value, action text, cost in lakh) or None if the upgrade does not apply."""
    cur = house[name]
    if name == "furnishing":
        if cur == "Furnished":
            return None
        return "Furnished", "Fully furnish the home", UPGRADE_COST[("furnishing", cur, "Furnished")]
    if name == "parking_spaces":
        if cur >= 2:
            return None
        return 2, "Add covered parking (2 spaces)", UPGRADE_COST["parking_spaces"] * (2 - cur)
    if name == "bathrooms":
        if cur >= min(5, house["bedrooms"] + 1):
            return None
        return int(cur) + 1, "Add one more bathroom", UPGRADE_COST["bathrooms"]
    return None


def value_boosters(bundle: dict, house: dict) -> tuple[pd.DataFrame, dict]:
    """Upgrades an owner could make before selling, ranked by net gain (value added - cost).

    Returns (upgrades table, valuation if all profitable upgrades are made).
    """
    base = predict_one(bundle, house)
    rows, improved = [], dict(house)
    for name in ACTIONABLE:
        b = _booster(name, house)
        if b is None:
            continue
        target, text, cost = b
        changed = predict_one(bundle, dict(house, **{name: target}))
        gain = changed["predicted_price"] - base["predicted_price"]
        if gain < 0.3:
            continue
        rows.append({"feature": name, "action": text, "from": house[name], "to": target,
                     "value_gain": round(gain, 1), "cost": round(cost, 1), "net_gain": round(gain - cost, 1),
                     "roi": round((gain - cost) / cost, 2)})
        if gain > cost:
            improved[name] = target
    table = pd.DataFrame(rows, columns=["feature", "action", "from", "to", "value_gain", "cost", "net_gain", "roi"])
    table = table.sort_values("net_gain", ascending=False).reset_index(drop=True)
    return table, predict_one(bundle, improved)


def model_summary(bundle: dict) -> dict:
    return dict(bundle["meta"], n_train=bundle["n_train"], n_test=bundle["n_test"], segments=list(SEGMENTS),
                price_unit="INR lakh", features=FEATURES)


if __name__ == "__main__":  # python -m core.ml
    b = train()
    meta = save_bundle(b)
    print(json.dumps(meta, indent=2))
    print(DATA_FILE)
