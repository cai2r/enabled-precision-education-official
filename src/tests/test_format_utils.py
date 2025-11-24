import pytest

from src.format_utils import remove_duplicates, clean_string, find_elements_in_n_sublists


@pytest.mark.parametrize(
    "test_input,expected",
    [
        ([], []),
        (["", "foo", ""], ["", "foo"]),
        (["fOo"], ["fOo"]),
        (["foo "], ["foo "]),
        (["foo", "Bar"], ["Bar", "foo"]),
        (["foo", "Foo"], ["Foo", "foo"]),
        (["foo", "bar", "foo"], ["bar", "foo"]),
    ]
)
def test_remove_duplicates(test_input, expected):
    assert remove_duplicates(test_input) == expected


@pytest.mark.parametrize(
    "string_input,lower_flag_input,expected",
    [
        ("  foo", True, "foo"),
        ("FOO  ", True, "foo"),
        ("  FOO  ", True, "foo"),
        ("FoO bAr", True, "foo bar"),
        ("FOO   BAR", True, "foo bar"),
        ("Foo Bar  ", True, "foo bar"),
        ("  FoO   bAr  BaZ  ", True, "foo bar baz"),
        ("  FOO", False, "FOO"),
        ("FOO  ", False, "FOO"),
        ("  FOO  ", False, "FOO"),
        ("FoO bAr", False, "FoO bAr"),
        ("", True, ""),
        ("", False, ""),
        ("FoO bAr \n {baz}  \t\n\r {text} ", True, "foo bar {baz} {text}"),
        ("FoO bAr \n {baz}  \t\n\r {text} ", False, "FoO bAr {baz} {text}"),
        ("  11 22 3 ", True, "11 22 3"),
    ]
)
def test_clean_string(string_input, lower_flag_input, expected):
    assert clean_string(string_input, lower_flag_input) == expected


@pytest.mark.parametrize(
    "list_input,n_input,expected",
    [
        ([], 1, []),
        ([["foo", "bar"]], 1, ["foo", "bar"]),
        ([["foo", "bar"]], 2, []),
        ([["foo", "bar"], ["foo"]], 2, ["foo"]),
    ]
)
def test_find_elements_in_n_sublists(list_input, n_input, expected):
    assert sorted(find_elements_in_n_sublists(list_input, n_input)) == sorted(expected)
