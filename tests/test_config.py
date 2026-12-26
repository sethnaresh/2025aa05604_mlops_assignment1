from heart_disease import config


def test_schema_has_the_13_uci_features_in_order():
    expected = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal"
    assert config.FEATURE_NAMES == expected.split()


def test_every_feature_is_in_exactly_one_group():
    groups = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + config.BINARY_FEATURES
    assert sorted(groups) == sorted(config.FEATURE_NAMES)


def test_features_define_a_range_or_categories():
    for feature in config.FEATURES:
        if feature.kind == "numeric":
            assert feature.low < feature.high
        else:
            assert len(feature.categories) >= 2
