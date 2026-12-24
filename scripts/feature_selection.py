"""Frozen feature classes and training-only feature selection for CBCT radiomics."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_ind
from sklearn.feature_selection import f_classif, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SEED = 42
MI_NEIGHBORS = 3
TEXTURE_CLASSES = ("_shape_", "_glcm_", "_glrlm_", "_glszm_", "_gldm_", "_ngtdm_")
EXCLUDED = {"Autocorrelation", "JointAverage", "SumAverage", "GrayLevelVariance",
            "Busyness", "Complexity", "Coarseness", "Contrast", "Strength",
            "ClusterProminence", "ClusterShade", "ClusterTendency", "SumSquares"}


def shape_texture_features(frozen_features):
    return [name for name in frozen_features if any(term in name.lower() for term in TEXTURE_CLASSES)]


def low_gray_dependence(features):
    """Filter descriptors directly weighted by gray-level indices or moments."""
    return [name for name in features if not any(term in name for term in (
        "GrayLevelEmphasis", "GrayLevelRunEmphasis", "GrayLevelZoneEmphasis"))
        and name.rsplit("_", 1)[-1] not in EXCLUDED]


def mi_classif_safe(X, y, n_jobs=-1):
    try:
        return mutual_info_classif(
            X,
            y,
            discrete_features=False,
            n_neighbors=MI_NEIGHBORS,
            random_state=SEED,
            n_jobs=n_jobs,
        )
    except TypeError:
        return mutual_info_classif(
            X,
            y,
            discrete_features=False,
            n_neighbors=MI_NEIGHBORS,
            random_state=SEED,
        )


def mi_regression_safe(X, y, n_jobs=-1):
    try:
        return mutual_info_regression(
            X,
            y,
            discrete_features=False,
            n_neighbors=MI_NEIGHBORS,
            random_state=SEED,
            n_jobs=n_jobs,
        )
    except TypeError:
        return mutual_info_regression(
            X,
            y,
            discrete_features=False,
            n_neighbors=MI_NEIGHBORS,
            random_state=SEED,
        )


def mrmr_select(X, y, feature_names, k=10, n_jobs=-1):
    """
    Canonical MI-based mRMR.

    Relevance:
        MI(feature, class)

    Redundancy:
        average MI(feature, already-selected-features)

    Selection criterion:
        relevance - average redundancy

    IMPORTANT:
    This function must only receive training-fold data.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    n_features = X.shape[1]

    if k > n_features:
        k = n_features

    # Relevance to outcome
    relevance = mi_classif_safe(X, y, n_jobs=n_jobs)
    relevance = np.nan_to_num(
        relevance,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    remaining = list(range(n_features))
    selected = []

    # Sum of redundancy MI with already selected features
    redundancy_sum = np.zeros(n_features, dtype=float)

    scores_record = []

    for step in range(k):

        rem = np.asarray(remaining, dtype=int)

        if step == 0:
            score = relevance[rem]

        else:
            avg_redundancy = redundancy_sum[rem] / step
            score = relevance[rem] - avg_redundancy

        best_local = int(np.argmax(score))
        best_feature = int(rem[best_local])

        selected.append(best_feature)

        scores_record.append(
            {
                "rank": step + 1,
                "feature": feature_names[best_feature],
                "relevance_mi": float(relevance[best_feature]),
                "mrmr_score": float(score[best_local]),
            }
        )

        remaining.remove(best_feature)

        if len(remaining) > 0:

            rem_next = np.asarray(remaining, dtype=int)

            # Redundancy between every remaining feature
            # and the newly selected feature
            red = mi_regression_safe(
                X[:, rem_next],
                X[:, best_feature],
                n_jobs=n_jobs,
            )

            red = np.nan_to_num(
                red,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            redundancy_sum[rem_next] += red

    selected_names = [
        feature_names[i]
        for i in selected
    ]

    return selected_names, scores_record


def iterative_spearman(frame,pvals):
    """Remove the highly correlated feature with greatest average redundancy."""
    if frame.shape[1]<2:return list(frame.columns)
    ranks=rankdata(frame.to_numpy(dtype=float),axis=0)
    with np.errstate(invalid="ignore",divide="ignore"):
        correlation=np.abs(np.nan_to_num(np.corrcoef(ranks,rowvar=False),nan=0))
    np.fill_diagonal(correlation,0)
    active=np.ones(len(correlation),dtype=bool)
    redundancy=correlation.sum(axis=1)
    high=(correlation>.90)
    high_count=high.sum(axis=1)
    names=list(frame.columns)
    while np.any(active & (high_count>0)):
        eligible=np.flatnonzero(active & (high_count>0))
        remove=max(eligible,key=lambda k:(redundancy[k],pvals[names[k]],names[k]))
        active[remove]=False
        redundancy-=correlation[:,remove]
        high_count-=high[:,remove]
    return [name for i,name in enumerate(names) if active[i]]


def select_features(frame,y,candidates):
    """Select features within a training partition for the proposed model."""
    x=frame[candidates].astype(float)
    imputed=SimpleImputer(strategy="median").fit_transform(x)
    pvals=ttest_ind(imputed[y==1],imputed[y==0],axis=0,equal_var=True,nan_policy="omit").pvalue
    pvals=np.where(np.isfinite(pvals),pvals,1.0)
    p={name:float(v) for name,v in zip(candidates,pvals)}
    positive=[name for name in candidates if p[name]<.05]
    fallback=[]
    if not positive:
        positive=[min(candidates,key=lambda name:(p[name],name))];fallback.append("no t-test pass: smallest p used")
    standardized=pd.DataFrame(StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(x[positive])),columns=positive)
    decorrelated=iterative_spearman(standardized,p)
    # Published one-element rule: candidate count must be strictly below 10% of training n.
    cap=max(1,(len(y)-1)//10)
    ranking,_=mrmr_select(standardized[decorrelated].to_numpy(),y,decorrelated,k=min(cap,len(decorrelated)),n_jobs=1)
    model=LassoCV(alphas=np.logspace(-4,0,100),cv=KFold(n_splits=10,shuffle=True,random_state=SEED),max_iter=10000,n_jobs=1)
    model.fit(standardized[ranking],y)
    nonzero=[name for name,coef in zip(ranking,model.coef_) if abs(coef)>1e-8]
    if not nonzero:
        nonzero=ranking[:1];fallback.append("all LASSO coefficients zero: top mRMR feature used")
    return nonzero,{"n_candidates":len(candidates),"n_ttest":len(positive),"n_after_spearman":len(decorrelated),
                    "mrmr_cap":cap,"mrmr_features":ranking,"lasso_alpha":float(model.alpha_),
                    "lasso_coefficients":model.coef_.tolist(),"selected_features":nonzero,"fallback":fallback}


def prune(frame, p_values):
    names = list(frame.columns)
    if len(names) <= 1:
        return names
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.corrcoef(rankdata(frame.to_numpy(), axis=0), rowvar=False), nan=0.0)
    np.fill_diagonal(corr, 0)
    high = corr > .9
    degree = high.sum(axis=1)
    total = corr.sum(axis=1)
    active = np.ones(len(corr), dtype=bool)
    while np.any(active & (degree > 0)):
        candidates = np.flatnonzero(active & (degree > 0))
        worst = max(candidates, key=lambda i: (degree[i], total[i], p_values[names[i]], names[i]))
        active[worst] = False
        degree -= high[:, worst]
        total -= corr[:, worst]
    return [name for index, name in enumerate(names) if active[index]]


def f_correlation_mrmr(x, y, names, cap):
    relevance = np.nan_to_num(f_classif(x, y)[0], nan=0.0, posinf=0.0)
    if len(names) == 1:
        return names
    with np.errstate(divide="ignore", invalid="ignore"):
        redundancy = np.abs(np.nan_to_num(np.corrcoef(x, rowvar=False), nan=0.0))
    selected, available = [], list(range(len(names)))
    for _ in range(min(cap, len(names))):
        def score(index):
            divisor = max(float(np.mean(redundancy[index, selected])), .001) if selected else 1.0
            return relevance[index] / divisor
        best = max(available, key=lambda index: (score(index), -index))
        available.remove(best)
        selected.append(best)
    return [names[index] for index in selected]


def select_zhang_reference(frame, y, candidates, method="MI"):
    data = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(frame[candidates]), columns=candidates)
    p = ttest_ind(data.to_numpy()[y == 1], data.to_numpy()[y == 0], axis=0, equal_var=True).pvalue
    p = np.where(np.isfinite(p), p, 1.0)
    p_values = dict(zip(candidates, p))
    passed = [name for name in candidates if p_values[name] < .05]
    fallback = []
    if not passed:
        passed = [min(candidates, key=lambda name: (p_values[name], name))]
        fallback.append("No t-test survivor; use lowest training p value")
    filtered = prune(data[passed], p_values)
    x = pd.DataFrame(StandardScaler().fit_transform(data[filtered]), columns=filtered)
    cap = max(1, (len(y)-1)//10)
    if method == "MI":
        ranked, _ = mrmr_select(x.to_numpy(), y, filtered, k=min(cap, len(filtered)), n_jobs=1)
    elif method == "F_correlation":
        ranked = f_correlation_mrmr(x.to_numpy(), y, filtered, cap)
    else:
        raise ValueError(method)
    lasso = LassoCV(alphas=np.logspace(-3, 0, 50), cv=10, max_iter=10000, n_jobs=1).fit(x[ranked], y)
    selected = [name for name, coefficient in zip(ranked, lasso.coef_) if abs(coefficient) > 1e-8]
    if not selected:
        selected = ranked[:1]
        fallback.append("All LASSO coefficients zero; use top mRMR feature")
    return selected, {"t_test_survivors": len(passed), "spearman_survivors": len(filtered),
                     "mrmr_method": method, "mrmr_cap": cap, "mrmr_features": ranked,
                     "lasso_alpha": float(lasso.alpha_), "lasso_coefficients": lasso.coef_.tolist(),
                     "selected_features": selected, "fallback": fallback}
