"""Training-only radiomics ensemble and confidence-adaptive clinical fusion."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_selection import select_features, select_zhang_reference

SEED = 42
CLINICAL_COLUMNS = ["age", "sex", "site"]
RF_GRID = list(ParameterGrid({"max_depth": [None, 3, 5], "min_samples_leaf": [1, 2, 4], "n_estimators": [300]}))
C_GRID = [{"C": c} for c in (.01, .1, 1, 10, 100)]
GRIDS = {"RF": RF_GRID, "LR": C_GRID, "ExtraTrees": RF_GRID}


def inner_folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def fit_classifier(name, params, x, y):
    if name == "RF":
        model = RandomForestClassifier(**params, class_weight="balanced", random_state=SEED, n_jobs=1)
    elif name == "LR":
        model = make_pipeline(StandardScaler(), LogisticRegression(**params, solver="liblinear",
                              class_weight="balanced", max_iter=5000, random_state=SEED))
    elif name == "ExtraTrees":
        model = ExtraTreesClassifier(**params, class_weight="balanced", random_state=SEED, n_jobs=1)
    else:
        raise ValueError(f"Unknown classifier {name}")
    return model.fit(x, y)


def clinical_model(x, y):
    transforms = [
        ("age", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age"]),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["sex", "site"]),
    ]
    model = Pipeline([("preprocess", ColumnTransformer(transforms)),
                      ("model", LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED))])
    search = GridSearchCV(model, {"model__C": [.01, .1, 1, 10, 100]}, cv=inner_folds(),
                          scoring="roc_auc", n_jobs=1, error_score="raise", refit=True)
    return search.fit(x[CLINICAL_COLUMNS], y)


def blend_weights(y, probs):
    """Nonnegative Brier-optimal weights with mild shrinkage toward equal weights."""
    equal = np.full(probs.shape[1], 1 / probs.shape[1])
    result = minimize(lambda w: np.mean((y - probs @ w) ** 2) + .01 * np.sum((w - equal) ** 2),
                      equal, method="SLSQP", bounds=[(0, 1)] * len(equal),
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                      options={"ftol": 1e-12, "maxiter": 300})
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def calibrate(y, p):
    z = logit(np.clip(p, 1e-6, 1-1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=SEED)
    model.fit(z, y)
    return [float(model.intercept_[0]), float(model.coef_[0, 0])]


def confidence_fusion(radiomics, clinical, calibration, alpha):
    calibrated = expit(calibration[0] + calibration[1] * logit(np.clip(radiomics, 1e-6, 1-1e-6)))
    confidence = abs(2 * calibrated - 1)
    clinical_weight = alpha * (1 - confidence)
    return radiomics + clinical_weight * (clinical - radiomics)


def fit_confidence(y, radiomics_oof, clinical_oof):
    settings = calibrate(y, radiomics_oof)
    choices = []
    for alpha in np.linspace(0, 1, 11):
        p = confidence_fusion(radiomics_oof, clinical_oof, settings, alpha)
        choices.append((float(alpha), float(roc_auc_score(y, p))))
    alpha, _ = min(choices, key=lambda row: (-round(row[1], 12), row[0]))
    return settings, alpha


def fit_ensemble(radiomics, clinical, y, candidates):
    """Fit one development partition, including its own five inner folds.

    The radiomics and clinical rows and binary labels must already be aligned.
    Use this function on each outer training partition for OOF estimates and
    once on the complete development cohort for external predictions.
    """
    y = np.asarray(y, dtype=int)
    if len(radiomics) != len(clinical) or len(y) != len(radiomics):
        raise ValueError("Input rows must be aligned")
    oof = {name: np.empty((len(y), len(grid))) for name, grid in GRIDS.items()}
    scores = {name: np.empty((5, len(grid))) for name, grid in GRIDS.items()}
    clinical_oof = np.empty(len(y))
    for fold, (train, validation) in enumerate(inner_folds().split(radiomics, y)):
        selected, _ = select_features(radiomics.iloc[train], y[train], candidates)
        imputer = SimpleImputer(strategy="median")
        a = imputer.fit_transform(radiomics.iloc[train][selected])
        b = imputer.transform(radiomics.iloc[validation][selected])
        for name, grid in GRIDS.items():
            for j, params in enumerate(grid):
                p = fit_classifier(name, params, a, y[train]).predict_proba(b)[:, 1]
                oof[name][validation, j] = p
                scores[name][fold, j] = roc_auc_score(y[validation], p)
        clinical_oof[validation] = clinical_model(clinical.iloc[train], y[train]).predict_proba(
            clinical.iloc[validation][CLINICAL_COLUMNS])[:, 1]
    chosen = {name: int(np.argmax(scores[name].mean(axis=0))) for name in GRIDS}
    component_oof = np.column_stack([oof[name][:, chosen[name]] for name in GRIDS])
    weights = blend_weights(y, component_oof)
    calibration, alpha = fit_confidence(y, component_oof @ weights, clinical_oof)

    selected, selection = select_features(radiomics, y, candidates)
    imputer = SimpleImputer(strategy="median")
    x = imputer.fit_transform(radiomics[selected])
    params = {name: grid[chosen[name]] for name, grid in GRIDS.items()}
    members = {name: fit_classifier(name, params[name], x, y) for name in GRIDS}
    clinical_fit = clinical_model(clinical, y)
    return {"features": selected, "imputer": imputer, "members": members,
            "weights": weights, "clinical": clinical_fit, "calibration": calibration, "alpha": alpha,
            "selection": selection, "classifier_params": params}


def predict_ensemble(fitted, radiomics, clinical):
    """Use fitted transformations and weights without any test-set fitting."""
    x = fitted["imputer"].transform(radiomics[fitted["features"]])
    components = {name: classifier.predict_proba(x)[:, 1] for name, classifier in fitted["members"].items()}
    p = np.column_stack(list(components.values())) @ fitted["weights"]
    c = fitted["clinical"].predict_proba(clinical[CLINICAL_COLUMNS])[:, 1]
    return {**components, "Equal_weight_ensemble": np.column_stack(list(components.values())).mean(axis=1),
            "Brier_weighted_ensemble": p, "Clinical_LR": c,
            "Confidence_adaptive_fusion": confidence_fusion(p, c, fitted["calibration"], fitted["alpha"])}


def fit_rf_comparator(radiomics, y, candidates, selector="zhang"):
    """Reimplement the reported Zhang selector on the supplied common features.

    Both the reported five-tree RF and the common retuned RF are fitted.
    The adapted radiomics RF uses the proposed selector on shape/texture features.
    """
    selection_fn = {"zhang": select_zhang_reference, "adapted": select_features}[selector]
    y = np.asarray(y, dtype=int)
    scores = np.empty((5, len(RF_GRID)))
    for k, (train, validation) in enumerate(inner_folds().split(radiomics, y)):
        selected, _ = selection_fn(radiomics.iloc[train], y[train], candidates)
        imputer = SimpleImputer(strategy="median")
        a = imputer.fit_transform(radiomics.iloc[train][selected])
        b = imputer.transform(radiomics.iloc[validation][selected])
        for j, params in enumerate(RF_GRID):
            p = fit_classifier("RF", params, a, y[train]).predict_proba(b)[:, 1]
            scores[k, j] = roc_auc_score(y[validation], p)
    selected, _ = selection_fn(radiomics, y, candidates)
    imputer = SimpleImputer(strategy="median")
    x = imputer.fit_transform(radiomics[selected])
    best = RF_GRID[int(np.argmax(scores.mean(axis=0)))]
    tuned = fit_classifier("RF", best, x, y)
    fixed = RandomForestClassifier(n_estimators=5, max_depth=3, min_samples_split=2,
                                   random_state=SEED, n_jobs=1).fit(x, y)
    return {"features": selected, "imputer": imputer, "fixed_RF": fixed, "tuned_RF": tuned, "params": best}


def predict_rf_comparator(fitted, radiomics):
    x = fitted["imputer"].transform(radiomics[fitted["features"]])
    return {"fixed_RF": fitted["fixed_RF"].predict_proba(x)[:, 1],
            "tuned_RF": fitted["tuned_RF"].predict_proba(x)[:, 1]}
