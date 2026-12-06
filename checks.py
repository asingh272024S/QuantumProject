import numpy as np
from qiskit.quantum_info import Statevector

import model
from circuits import build_A


def check(name, passed, detail):
    if passed:
        print("[PASS] " + name + ": " + detail)
    else:
        print("[FAIL] " + name + ": " + detail)
    return passed


def build_A_for_model():
    prices, probabilities = model.discretize_distribution()
    payoffs = model.compute_payoffs(prices)
    a, max_payoff = model.get_amplitude(prices, probabilities)
    normalized_payoffs = payoffs / max_payoff
    A = build_A(probabilities, normalized_payoffs)
    return A, probabilities, normalized_payoffs, a


def check_A(results):
    A, probabilities, normalized_payoffs, a = build_A_for_model()
    state_probabilities = Statevector(A).probabilities()
    n = len(probabilities)

    max_error = 0.0
    for i in range(n):
        loaded = state_probabilities[i] + state_probabilities[i + n]
        error = abs(loaded - probabilities[i])
        if error > max_error:
            max_error = error
    passed = max_error < 1e-9
    results.append(check("A loads the price distribution", passed, f"max error = {max_error:.2e}"))

    max_error = 0.0
    for i in range(n):
        bucket_total = state_probabilities[i] + state_probabilities[i + n]
        chance_of_one = state_probabilities[i + n] / bucket_total
        error = abs(chance_of_one - normalized_payoffs[i])
        if error > max_error:
            max_error = error
    passed = max_error < 1e-9
    results.append(check("each bucket's ancilla matches its payoff", passed, f"max error = {max_error:.2e}"))

    a_from_circuit = 0.0
    for i in range(n):
        a_from_circuit = a_from_circuit + state_probabilities[i + n]
    passed = abs(a_from_circuit - a) < 1e-9
    results.append(check("P(ancilla = 1) equals a", passed, f"circuit {a_from_circuit:.12f}, model {a:.12f}"))


def main():
    results = []
    check_A(results)

    num_passed = 0
    for result in results:
        if result:
            num_passed = num_passed + 1
    print()
    print(f"{num_passed}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
