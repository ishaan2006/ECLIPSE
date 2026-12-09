from train.prepare_simplestories import (
    is_validation_record,
    normalize_story_to_ascii,
)


def test_normalize_story_to_ascii_maps_punctuation_and_drops_other_unicode():
    assert normalize_story_to_ascii("A\u2019s “book”—café\nnext\tline") == (
        'A\'s "book"-caf next line'
    )


def test_validation_split_is_deterministic_and_approximately_one_percent():
    selected = [
        is_validation_record(123, index, f"story {index}") for index in range(10_000)
    ]
    assert selected == [
        is_validation_record(123, index, f"story {index}") for index in range(10_000)
    ]
    assert 70 <= sum(selected) <= 130


def test_validation_split_changes_when_seed_changes():
    first_seed = [
        is_validation_record(1, index, f"story {index}") for index in range(10_000)
    ]
    second_seed = [
        is_validation_record(2, index, f"story {index}") for index in range(10_000)
    ]
    assert first_seed != second_seed
