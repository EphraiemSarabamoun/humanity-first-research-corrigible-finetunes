"""Exact polynomials in one variable, with rational coefficients: enough to prove an equation linear.

The reasoning-gym adapter keeps a simple_equations item only when its equation has exactly one
solution. Evaluating the left side
at a few points cannot prove that: x - x(x-1)(x-2)/2 agrees with the line x at 0, 1 and 2 and
has two solutions. So the equation is read as a polynomial instead, by running the adapter's
own exact parser (`rgym.parse_arithmetic`) with a `Polynomial` standing for the variable: every
+ - * / in the expression then builds the polynomial, with `fractions.Fraction` coefficients
(never floats), and its degree is known exactly.

Division is allowed only by a non-zero constant; dividing by anything holding the variable is
not a polynomial (`NotAPolynomial`). sympy is deliberately not used here, so sympy stays free to
check the adapter's answers from outside: an oracle must not be the code it checks.
"""

from __future__ import annotations

from fractions import Fraction
from numbers import Rational


class NotAPolynomial(ValueError):
    """An expression divides by something that holds the variable."""


class Polynomial:
    """A polynomial in one variable: {degree: non-zero Fraction coefficient}, immutable."""

    __slots__ = ("_terms",)

    def __init__(self, terms: dict[int, Fraction] | None = None):
        self._terms = {k: Fraction(v) for k, v in (terms or {}).items() if v != 0}

    @classmethod
    def variable(cls) -> Polynomial:
        """Return the polynomial x."""
        return cls({1: Fraction(1)})

    @classmethod
    def of(cls, value: Polynomial | Rational) -> Polynomial:
        """Return `value` as a polynomial: a number becomes a constant."""
        return value if isinstance(value, Polynomial) else cls({0: Fraction(value)})

    def degree(self) -> int:
        """Return the degree; the zero polynomial has degree -1."""
        return max(self._terms, default=-1)

    def coefficient(self, k: int) -> Fraction:
        """Return the coefficient of x**k."""
        return self._terms.get(k, Fraction(0))

    def __add__(self, other):
        other = Polynomial.of(other)
        keys = self._terms.keys() | other._terms.keys()
        return Polynomial({k: self.coefficient(k) + other.coefficient(k) for k in keys})

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({k: -v for k, v in self._terms.items()})

    def __sub__(self, other):
        return self + -Polynomial.of(other)

    def __rsub__(self, other):
        return Polynomial.of(other) + -self

    def __mul__(self, other):
        other = Polynomial.of(other)
        out: dict[int, Fraction] = {}
        for i, a in self._terms.items():
            for j, b in other._terms.items():
                out[i + j] = out.get(i + j, Fraction(0)) + a * b
        return Polynomial(out)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Polynomial.of(other)
        if other.degree() > 0:
            raise NotAPolynomial("division by an expression that holds the variable")
        if other.degree() < 0:
            raise ZeroDivisionError("division by zero")
        c = other.coefficient(0)
        return Polynomial({k: v / c for k, v in self._terms.items()})

    def __rtruediv__(self, other):
        return Polynomial.of(other) / self

    def __eq__(self, other):
        return isinstance(other, (Polynomial, Rational)) and self._terms == Polynomial.of(other)._terms

    def __hash__(self):
        return hash(tuple(sorted(self._terms.items())))

    def __repr__(self):
        return f"Polynomial({dict(sorted(self._terms.items()))})"
