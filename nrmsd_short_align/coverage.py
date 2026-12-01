"""Bilateral minimum matched-fraction constraint."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Rational, Real
from operator import index
from typing import TypeAlias


@dataclass(frozen=True, slots=True, init=False)
class Coverage:
    """An exact coverage ratio in (0, 1], applied to both input chains."""

    _ratio: Fraction

    def __init__(self, value: CoverageLike) -> None:
        if isinstance(value, Coverage):
            ratio = value._ratio
        else:
            if isinstance(value, bool) or not isinstance(
                value, (str, Decimal, Real)
            ):
                raise TypeError("coverage must be a decimal or rational number")
            if isinstance(value, Integral):
                value = int(value)
            elif isinstance(value, Real) and not isinstance(value, Rational):
                value = str(value)
            try:
                ratio = Fraction(value)
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(
                    "coverage must be a finite decimal or rational number"
                ) from exc
            if not 0 < ratio <= 1:
                raise ValueError("coverage must satisfy 0 < coverage <= 1")
        object.__setattr__(self, "_ratio", ratio)

    @classmethod
    def parse(cls, value: CoverageLike) -> Coverage:
        return value if isinstance(value, cls) else cls(value)

    def __str__(self) -> str:
        return str(self._ratio)

    def __float__(self) -> float:
        return float(self._ratio)

    def to_metadata(self) -> str:
        return f"{self._ratio.numerator}/{self._ratio.denominator}"

    def native_ratio(self) -> tuple[int, int]:
        """Encode the canonical ratio for the uint64 topology bindings."""
        if self._ratio.denominator >= 1 << 64:
            raise OverflowError(
                "coverage exact rational must fit unsigned 64-bit numerator/denominator"
            )
        return self._ratio.numerator, self._ratio.denominator

    def minimum_matches(self, length: int, other_length: int = 0) -> int:
        """Minimum common match count for one or both chain lengths."""
        length = index(length)
        other_length = index(other_length)
        if min(length, other_length) < 0:
            raise ValueError("chain lengths must be nonnegative")
        numerator, denominator = self._ratio.as_integer_ratio()
        return (max(length, other_length) * numerator + denominator - 1) // denominator

    def maximum_chain_length(self, matches: int) -> int:
        """Largest chain length that can meet coverage with this match count."""
        matches = index(matches)
        if matches < 0:
            raise ValueError("match count must be nonnegative")
        numerator, denominator = self._ratio.as_integer_ratio()
        return matches * denominator // numerator

    @staticmethod
    def observed_fraction(matches: int, length: int) -> float:
        return matches / length


CoverageLike: TypeAlias = Coverage | str | Decimal | Fraction | float | int


__all__ = ["Coverage", "CoverageLike"]
