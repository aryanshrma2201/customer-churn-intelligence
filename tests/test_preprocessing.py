import numpy as np
import pytest

from src import config
from src.preprocessing import (
    add_engineered_features, build_preprocessor, compute_class_weights, fit_transform_splits,
    get_feature_names, select_features, split_data,
)
from src.utils import PredictionError


def test_select_features_excludes_ids_and_target(synthetic_df):
    X = select_features(synthetic_df)
    assert list(X.columns) == list(config.RAW_FEATURES)
    for banned in (*config.IDENTIFIER_COLUMNS, config.TARGET_COLUMN):
        assert banned not in X.columns


def test_select_features_missing_column(synthetic_df):
    with pytest.raises(PredictionError):
        select_features(synthetic_df.drop(columns=["Age"]))


def test_split_is_stratified_and_sized(synthetic_df):
    s = split_data(synthetic_df, 0.2, 0.2, random_state=1)
    n = len(synthetic_df)
    assert abs(len(s.X_test) - 0.2 * n) <= 1
    assert abs(len(s.X_val) - 0.16 * n) <= 2
    overall = synthetic_df["Exited"].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - overall) < 0.03
    # no overlap between partitions
    assert not set(s.X_train.index) & set(s.X_test.index)
    assert not set(s.X_val.index) & set(s.X_test.index)
    assert not set(s.X_train.index) & set(s.X_val.index)


def test_split_is_reproducible(synthetic_df):
    a, b = split_data(synthetic_df, random_state=3), split_data(synthetic_df, random_state=3)
    assert a.X_test.index.equals(b.X_test.index)


def test_preprocessor_fitted_on_train_only(synthetic_df):
    s = split_data(synthetic_df)
    pre = build_preprocessor()
    X_train, X_val, X_test, names = fit_transform_splits(s, pre)
    scaler = pre.named_steps["transform"].named_transformers_["numeric"].named_steps["scale"]
    idx = list(config.NUMERIC_FEATURES).index("Age")
    assert scaler.mean_[idx] == pytest.approx(s.X_train["Age"].mean())
    assert scaler.mean_[idx] != pytest.approx(synthetic_df["Age"].mean())
    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1] == len(names)


def test_output_is_numeric_finite_and_named(synthetic_df):
    s = split_data(synthetic_df)
    X_train, *_, names = fit_transform_splits(s, build_preprocessor())
    assert np.isfinite(X_train).all()
    assert len(set(names)) == len(names)
    assert {"Geography_France", "Geography_Germany", "Gender_Male"} <= set(names)
    assert not any(n in names for n in (*config.IDENTIFIER_COLUMNS, config.TARGET_COLUMN))


def test_feature_consistency_between_fit_and_inference(synthetic_df):
    s = split_data(synthetic_df)
    pre = build_preprocessor()
    X_train, *_ = fit_transform_splits(s, pre)
    again = pre.transform(s.X_train.iloc[:5])
    assert np.allclose(again, X_train[:5], atol=1e-5)
    assert len(get_feature_names(pre)) == X_train.shape[1]


def test_missing_values_are_imputed(synthetic_df):
    s = split_data(synthetic_df)
    pre = build_preprocessor()
    fit_transform_splits(s, pre)
    holes = s.X_test.copy()
    holes.iloc[0, holes.columns.get_loc("Age")] = np.nan
    holes.iloc[1, holes.columns.get_loc("Geography")] = None
    assert np.isfinite(pre.transform(holes)).all()


def test_unseen_category_does_not_crash(synthetic_df):
    s = split_data(synthetic_df)
    pre = build_preprocessor()
    fit_transform_splits(s, pre)
    odd = s.X_test.iloc[:2].copy()
    odd["Geography"] = "Atlantis"
    out = pre.transform(odd)
    assert np.isfinite(out).all()


def test_engineered_features(synthetic_df):
    out = add_engineered_features(select_features(synthetic_df))
    assert {"BalanceSalaryRatio", "TenureAgeRatio", "HasZeroBalance"} <= set(out.columns)
    assert (out["HasZeroBalance"] == (synthetic_df["Balance"] == 0)).all()


def test_without_engineered_features_has_fewer_columns(synthetic_df):
    s = split_data(synthetic_df)
    with_fe = fit_transform_splits(s, build_preprocessor(True))[0].shape[1]
    without = fit_transform_splits(s, build_preprocessor(False))[0].shape[1]
    assert with_fe - without == 3


def test_class_weights_balanced(synthetic_df):
    w = compute_class_weights(synthetic_df["Exited"])
    assert w[1] > w[0] if synthetic_df["Exited"].mean() < 0.5 else w[1] < w[0]
