#!/usr/bin/env python3
"""Run the main radiomics and fusion analysis on authorized coded tables."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from ensemble import (CLINICAL_COLUMNS, fit_ensemble, predict_ensemble,
                      fit_rf_comparator, predict_rf_comparator)
from feature_selection import low_gray_dependence, shape_texture_features
from shap_summary import exact_shap


def load_table(path, development):
    table = pd.read_csv(path, dtype={"patient_id": str, "sex": "string", "site": "string"}, float_precision="round_trip")
    required = {"patient_id", *CLINICAL_COLUMNS}
    if development:
        required |= {"label", "fold"}
    if not required <= set(table.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(table.columns))}")
    if table.patient_id.isna().any() or not table.patient_id.is_unique:
        raise ValueError("Each table must have unique non-missing patient identifiers")
    if "label" in table and not table.label.isin([0, 1]).all():
        raise ValueError("Diagnosis coding must be FD=1 and OF=0")
    if development and set(table.fold) != set(range(1, 11)):
        raise ValueError("Supply the ten original outer fold assignments, coded 1 through 10")
    return table


def predict_partition(model, train, test, all_features, shape_texture, comparators):
    output = pd.DataFrame(predict_ensemble(model, test, test))
    if comparators:
        for method, pool, prefix in [("zhang", all_features, "Zhang"),
                                      ("adapted", shape_texture, "Adapted")]:
            fitted = fit_rf_comparator(train, train.label.to_numpy(), pool, method)
            for name, values in predict_rf_comparator(fitted, test).items():
                output[f"{prefix}_{name}"] = values
    meta = [name for name in ["patient_id", "label", "fold", "cohort"] if name in test]
    return pd.concat([test[meta].reset_index(drop=True), output], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True, type=Path)
    parser.add_argument('--external', type=Path, help='Optional external table with the same feature names')
    parser.add_argument('--icc-features', type=Path, default=Path(__file__).resolve().parents[1]/'schema/frozen_icc_feature_names.csv')
    parser.add_argument('--out-dir', type=Path, required=True, help='Private output directory')
    parser.add_argument('--comparators', action='store_true', help='Also evaluate the shared-feature Zhang and adapted RF models')
    parser.add_argument('--shap', action='store_true', help='Export exact SHAP from the complete development refit')
    args = parser.parse_args()
    development = load_table(args.development, True)
    all_features = [name for name in development if name.startswith(('original_', 'wavelet-'))]
    frozen = pd.read_csv(args.icc_features).feature.astype(str).tolist()
    if len(set(frozen)) != len(frozen) or not set(frozen) <= set(all_features):
        raise ValueError('The development features do not match the frozen feature list')
    shape_texture = shape_texture_features(frozen)
    candidates = low_gray_dependence(shape_texture)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(all_features)} extracted; {len(shape_texture)} stable shape/texture; {len(candidates)} reduced gray-level candidates')
    outputs = []
    for fold in range(1, 11):
        train = development.loc[development.fold != fold]
        test = development.loc[development.fold == fold]
        fitted = fit_ensemble(train, train, train.label.to_numpy(), candidates)
        outputs.append(predict_partition(fitted, train, test, all_features, shape_texture, args.comparators))
        print(f'Outer fold {fold}/10 complete', flush=True)
    oof = pd.concat(outputs, ignore_index=True)
    oof.to_csv(args.out_dir/'development_oof.csv', index=False)
    print('OOF AUC:', {c: round(roc_auc_score(oof.label, oof[c]), 4) for c in oof if c not in {'patient_id', 'label', 'fold', 'cohort'}})
    if args.external is None and not args.shap:
        return
    fitted = fit_ensemble(development, development, development.label.to_numpy(), candidates)
    lock = {"features": fitted["features"], "classifier_params": fitted["classifier_params"],
            "classifier_weights": dict(zip(fitted["members"], fitted["weights"].tolist())),
            "clinical_params": fitted["clinical"].best_params_,
            "confidence_calibration": fitted["calibration"], "alpha": fitted["alpha"]}
    (args.out_dir/'fitted_parameters.json').write_text(json.dumps(lock, indent=2))
    if args.external is not None:
        external = load_table(args.external, False)
        output = predict_partition(fitted, development, external, all_features, shape_texture, args.comparators)
        output.to_csv(args.out_dir/'external_predictions.csv', index=False)
    if args.shap:
        base, values = exact_shap(fitted, development)
        table = pd.DataFrame(values, columns=fitted['features'])
        table.insert(0, 'base_probability', base)
        table.insert(0, 'patient_id', development.patient_id.to_numpy())
        table.to_csv(args.out_dir/'ensemble_shap.csv', index=False)


if __name__ == '__main__':
    main()
