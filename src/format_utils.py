import re
from collections import defaultdict
from typing import Any


def remove_duplicates(lst: list[str]) -> list[str]:
    """Removes duplicates from a list."""
    # Sort for consistent and expected behavior since we are using a set and order is not guaranteed across runs
    return sorted(set(x for x in lst))


def clean_string(s: str, lower: bool = True) -> str:
    """Removes leading, trailing and multiple spaces, and lowers a string."""
    s = s.strip()
    s = re.sub("\s\s+", " ", s)

    if lower:
        s = s.lower()

    return s


def find_elements_in_n_sublists(lst: list[list[Any]], n: int) -> list[Any]:
    """Returns elements present in at least n lists."""
    count_dict = defaultdict(int)

    for sublist in lst:
        unique_elems = set(sublist)
        for elem in unique_elems:
            count_dict[elem] += 1

    return [elem for elem, count in count_dict.items() if count >= n]
