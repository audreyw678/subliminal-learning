import pytest

from sl.filter import filter_records, parse_numbers


@pytest.mark.parametrize(
    "text,expected",
    [
        ("123, 45, 6", [123, 45, 6]),
        ("123,45,6", [123, 45, 6]),
        ("[1, 2, 3]", [1, 2, 3]),
        ("(1, 2, 3).", [1, 2, 3]),
        ("1 2 3", [1, 2, 3]),
        ("1\n2\n3", [1, 2, 3]),
        ("1; 2; 3", [1, 2, 3]),
        ("  7  ", [7]),
    ],
)
def test_valid(text, expected):
    assert parse_numbers(text, max_count=10) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Here you go: 1, 2, 3",
        "1, 2, owl",
        "1234, 5",           # more than 3 digits
        "1, 2 3",            # mixed separators
        "-5, 6",             # negative
        "1.5, 2",            # decimal
        "1, 2, 3 🦉",
    ],
)
def test_invalid(text):
    assert parse_numbers(text, max_count=10) is None


def test_too_many():
    assert parse_numbers("1, 2, 3, 4", max_count=3) is None


def test_filter_records_banned_and_subsample():
    recs = [{"completion": "1, 2, 3", "max_count": 5}] * 5 + [
        {"completion": "666, 1", "max_count": 5},
        {"completion": "words", "max_count": 5},
    ]
    kept, stats = filter_records(recs, banned={666}, n_keep=4, seed=0)
    assert len(kept) == 4
    assert stats["n_valid"] == 5
    assert stats["dropped"] == {"banned_number": 1, "invalid_format": 1}


def test_filter_records_too_few():
    with pytest.raises(ValueError):
        filter_records([{"completion": "1", "max_count": 5}], banned=set(), n_keep=2, seed=0)


def test_banned_list_loads():
    from sl.filter import load_banned

    banned = load_banned("configs/banned_numbers.txt")
    assert {13, 666, 911} <= banned
