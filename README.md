# CBCT radiomics for differentiating ossifying fibroma from fibrous dysplasia

Core research code for whole-lesion feature extraction, selection, nested cross-validation and SHAP analysis. The runner evaluates equal-weight and Brier-weighted radiomics ensembles and applies confidence-adaptive clinical fusion to the Brier-weighted ensemble.

The initial 60-case ICC assessment yielded the 228 feature names in `schema/`. Model fitting used 63 development cases. Both external cohorts were used for exploratory comparisons.

## Run the models

Supply separate development and external CSVs with unique `patient_id`, `age`, `sex`, `site` and matching radiomic features. Include `label` (FD = 1, OF = 0) and the original outer `fold` (1–10) in the development CSV.

```sh
python -m pip install -r requirements.txt
python scripts/run_models.py --development private_inputs/development.csv \
  --external private_inputs/external.csv --out-dir outputs --comparators --shap
```

Image extraction requires a separate environment with `requirements-extraction.txt`, image manifests and ICC tables.

## Availability

Patient data, predictions and fitted models are excluded. De-identified analytical data and additional scripts may be requested from the corresponding authors, subject to institutional approval.
