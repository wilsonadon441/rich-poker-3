"""Variant identity for this miner deployment.

rich-poker-3 runs the "dart" variant: a dropout-boosted stack (LightGBM DART
+ XGBoost + ExtraTrees) over a dispersion-extended chunk-feature space (IQR
and skewness aggregates) with a hand-ngram side model, calibrated
holdout-first against the validator reward.
"""
from __future__ import annotations

VARIANT: dict = {
    "key": "dart",
    "name": "rich-poker-3",
    "framework": "stack-lgbdart-xgb-et-hgram-dart-r3",
    "seed": 3037,
    "cv_folds": 7,
    "human_weight": 20.0,
    "recency_boost": 10.0,
    "recent_days": 12,
    "holdout_days": 2,
    "quantile_blend": 0.5,
    "hgram_lgb_weight": 0.7,
    "hgram_min_token": 50,
    "meta_c": 0.4,
    "description": (
        "Dropout-boosted stacked ensemble (LightGBM DART, XGBoost, "
        "ExtraTrees) with hand-ngram side features over a "
        "dispersion-extended chunk-feature space (IQR and skewness "
        "aggregates)."
    ),
}
