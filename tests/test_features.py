from spamshield.features import (
    SIGNAL_NAMES,
    SpamFeatureExtractor,
    extract_signal_vector,
    normalize_text,
    signals_as_dict,
)


def test_normalize_keeps_sentinels_and_lowercases():
    result = normalize_text("CALL 09001234567 at http://example.com now!")
    assert "phonetoken" in result
    assert "urltoken" in result
    assert "call" in result
    assert result == result.lower()
    assert "  " not in result


def test_normalize_handles_non_strings():
    assert normalize_text(None) == ""
    assert normalize_text(123) == ""


def test_signal_vector_is_stable():
    vector = extract_signal_vector("FREE! Call now: $1000")
    assert vector.shape == (len(SIGNAL_NAMES),)
    assert vector[5] > 0  # exclamation
    assert vector[10] > 0  # money
    assert (extract_signal_vector("") == 0).all()
    assert len(signals_as_dict("win free prize")) == len(SIGNAL_NAMES)


def test_transformer_shapes_and_feature_names():
    texts = [
        "Congratulations you won a free prize call now",
        "You won a free cash prize today",
        "Hey are we still on for lunch",
        "Lunch tomorrow sounds good to me",
    ] * 4
    extractor = SpamFeatureExtractor(min_df=1).fit(texts)
    matrix = extractor.transform(texts[:2])
    assert matrix.shape[0] == 2
    names = extractor.get_feature_names_out()
    assert len(names) == matrix.shape[1]
    assert any(name.startswith("word:") for name in names)
    assert any(name.startswith("char:") for name in names)
    assert sum(name.startswith("signal:") for name in names) == len(SIGNAL_NAMES)
