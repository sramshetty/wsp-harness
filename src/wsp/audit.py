"""MATH-500 arithmetic-failure audit: how often do Gemma's answers contain a false arithmetic statement?

`equalities` extracts simple numeric equalities `expr = number` (numbers, + - * / ^, parentheses; LaTeX times, cdot,
div and $ are normalised) and checks each exactly. Statements with letters, fractions or an expression on the right
are skipped. A statement is false when the exact value differs from the stated number by more than rounding to the
stated decimals. The share of answers with a false statement among right answers is the control; the excess among
wrong answers bounds how often an arithmetic slip is involved. This is a screen, not a causal claim; the
counterfactual check is done by hand on a sample."""

from __future__ import annotations

import ast
import re
from fractions import Fraction

from wsp.types import Json

_NUM = r"\d[\d,]*(?:\.\d+)?|\.\d+"
_OPS = "+-*/^"


def normalise(text: str) -> str:
    """Rewrite LaTeX and unicode operators and spacing into plain ASCII arithmetic."""
    normalised = (
        text.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/").replace("×", "*").replace("·", "*")
    )
    normalised = (
        normalised.replace("÷", "/")
        .replace("−", "-")
        .replace("\\,", "")
        .replace("\\!", "")
        .replace("\\left", "")
        .replace("\\right", "")
    )
    normalised = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", normalised)  # 2^{16} -> 2^(16)
    normalised = (
        normalised.replace("$", " ").replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    )
    return normalised


def _eval(expr: str) -> Fraction | None:
    """Exact value of an expression of numbers, + - * / ^ and parentheses, or None if it is not a plain numeric
    expression."""
    expression = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr).replace("^", "**")
    if re.search(r"[^\d.+\-*/() \t]", expression):
        return None
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        return None

    def ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand_value = ev(node.operand)
            return -operand_value if isinstance(node.op, ast.USub) else operand_value
        if isinstance(node, ast.BinOp):
            left_value, right_value = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left_value + right_value
            if isinstance(node.op, ast.Sub):
                return left_value - right_value
            if isinstance(node.op, ast.Mult):
                return left_value * right_value
            if isinstance(node.op, ast.Div):
                return left_value / right_value
            if isinstance(node.op, ast.Pow):
                if (
                    right_value.denominator != 1
                    or abs(right_value) > 64
                    or left_value.denominator != 1
                    or abs(left_value).numerator.bit_length() * abs(int(right_value)) > 4096
                ):
                    raise ValueError("power too large")
                return left_value ** int(right_value)
        raise ValueError("unsupported")

    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def equalities(text: str) -> list[tuple[int, str, str, Fraction, bool]]:
    """List of (position, expression, stated number, exact value, is_false) for each checkable `expr = number` in the
    text."""
    normalised = normalise(text)
    found = []
    for equals_sign in re.finditer(r"=", normalised):
        left = normalised[: equals_sign.start()]
        expression_match = re.search(r"[\d.,()+\-*/^\s]+$", left)
        if not expression_match:
            continue
        expr = expression_match.group(0).strip()
        start = (
            equals_sign.start()
            - (len(left) - expression_match.start())
            + (len(expression_match.group(0)) - len(expression_match.group(0).lstrip()))
        )
        if not re.search(
            r"\d\s*[+\-*/^]\s*[\d(]|\)\s*[+\-*/^]|[\d)]\s*[*/^]\s*\(?\d", expr
        ):  # needs a binary operator between operands
            continue
        if start > 0 and re.match(
            r"[A-Za-z_\\{}]", normalised[start - 1]
        ):  # "2x + 3", "x_1 + 2": not a pure numeric statement
            continue
        prev = normalised[:start].rstrip()[-1:]  # the last character before the expression ("" at the start)
        continues = bool(prev) and (prev.isalnum() or prev in ")}_")
        if expr[0] in "+*/^" or (expr[0] == "-" and continues):
            continue  # a leading operator continues a previous term: "n + n - 1 - 2 = ..."
        right = re.match(r"\s*(-?(?:" + _NUM + r"))", normalised[equals_sign.end() :])
        if not right:
            continue
        if normalised[equals_sign.end() + right.end() :][:1].isalpha():  # a coefficient: "= 15x - 79", "= 2n"
            continue
        after = normalised[equals_sign.end() + right.end() :].lstrip()[:1]
        if after and (
            after in "+-*/^(" or after == "\\"
        ):  # the right side is itself an expression: skip (a unit or a word after the number does not change its truth)
            continue
        exact_value = _eval(expr)
        if exact_value is None:
            continue
        stated_txt = right.group(1).replace(",", "")
        stated = Fraction(stated_txt)
        decimals = len(stated_txt.split(".")[1]) if "." in stated_txt else 0
        # a rounded decimal (e.g. 10 / 3 = 3.33) is not a false statement
        false = (exact_value != stated) and not (decimals > 0 and round(exact_value, decimals) == stated)
        found.append((start, expr, stated_txt, exact_value, bool(false)))
    return found


def summarize(text: str) -> Json:
    """Count the equalities in `text` and the false ones, with the first false one."""
    equalities_found = equalities(text)
    first_false = next((equality for equality in equalities_found if equality[4]), None)
    return {
        "n_eq": len(equalities_found),
        "n_false": sum(equality[4] for equality in equalities_found),
        "first_false": first_false,
    }
