#!/usr/bin/env python3
"""Convert numbers 0-25 to letters (a-z) and optionally run the result."""

def nums_to_str(nums: list[int]) -> str:
    """Convert list of 0-25 to letters (a=0, b=1, ..., z=25)."""
    return "".join(chr(n + ord("a")) for n in nums)


def str_to_nums(s: str) -> list[int]:
    """Convert string to list of 0-25 (a=0, b=1, ..., z=25)."""
    return [ord(c.lower()) - ord("a") for c in s if c.isalpha()]


if __name__ == "__main__":
    raw = "23 4 11 21 17 4 11 19 11 3 14 6"
    nums = [int(x) for x in raw.split()]
    decoded = nums_to_str(nums)
    print("Decoded:", decoded)
    try:
        exec(decoded)
    except Exception as e:
        print("(exec failed:", e, ")")
