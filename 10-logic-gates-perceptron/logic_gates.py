"""
Exp-1 — Logic gates via threshold activation (perceptron-style).
From exp_1.ipynb.
"""

from __future__ import annotations

import argparse
from typing import List


def activation_function(n: float, theta: float, more_than_equal_to: bool = True) -> int:
    if more_than_equal_to:
        return 1 if n >= theta else 0
    return 1 if n <= theta else 0


def gate_output(choice: int, inputs: List[int]) -> int:
    weights = [1] * len(inputs)
    n = sum(inputs[i] * weights[i] for i in range(len(inputs)))

    if choice == 1:  # AND
        return activation_function(n, 2, True)
    if choice == 2:  # OR
        return activation_function(n, 1, True)
    if choice == 3:  # NOT
        return activation_function(n, 0, False)
    if choice == 4:  # NAND
        return activation_function(n, 1, False)
    if choice == 5:  # NOR
        return activation_function(n, 0, False)
    raise ValueError("choice must be 1..5")


GATE_NAMES = {1: "AND", 2: "OR", 3: "NOT", 4: "NAND", 5: "NOR"}


def truth_table(choice: int) -> None:
    name = GATE_NAMES[choice]
    print(f"\n{name} truth table")
    if choice == 3:
        print("x | out")
        for x in (0, 1):
            print(f"{x} | {gate_output(choice, [x])}")
    else:
        print("x1 x2 | out")
        for x1 in (0, 1):
            for x2 in (0, 1):
                print(f" {x1}  {x2} | {gate_output(choice, [x1, x2])}")


def demo_all() -> None:
    for c in range(1, 6):
        truth_table(c)


def interactive() -> None:
    while True:
        try:
            raw = input(
                "\nChoose the logic gate:\n"
                "1.AND\n2.OR\n3.NOT\n4.NAND\n5.NOR\n0.Exit\n"
            ).strip()
            choice = int(raw)
        except (ValueError, EOFError):
            print("Bye.")
            break

        if choice == 0:
            break
        if choice not in range(1, 6):
            print("invalid choice!!")
            continue

        num_inputs = 1 if choice == 3 else 2
        inputs: List[int] = []
        try:
            for _ in range(num_inputs):
                x = int(input("Enter input (0 or 1): ").strip())
                if x not in (0, 1):
                    raise AssertionError("binary only")
                inputs.append(x)
        except (ValueError, AssertionError, EOFError):
            print("Please enter binary inputs (0 or 1).")
            continue

        weights = [1] * num_inputs
        n = sum(inputs[i] * weights[i] for i in range(num_inputs))
        out = gate_output(choice, inputs)
        print(f"weights: {weights}")
        print(f"inputs:  {inputs}")
        print(f"n:       {n}")
        print(f"Output:  {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Logic gates with threshold activation")
    parser.add_argument("--demo", action="store_true", help="Print all truth tables and exit")
    args = parser.parse_args()
    if args.demo:
        demo_all()
    else:
        interactive()


if __name__ == "__main__":
    main()
