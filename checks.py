import numpy as np
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, Statevector

import model
from circuits import build_A, build_controlled_Q, build_Q, build_qae_circuit, build_qft
from qae import outcome_to_amplitude, theory_distribution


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


def chance_ancilla_is_one(state, n):
    probabilities = state.probabilities()
    total = 0.0
    for i in range(n, 2 * n):
        total = total + probabilities[i]
    return total


def check_Q(results):
    A, probabilities, normalized_payoffs, a = build_A_for_model()
    n = len(probabilities)
    theta = np.arcsin(np.sqrt(a))
    Q = build_Q(A)

    state = Statevector(A)
    max_error = 0.0
    for k in range(6):
        measured = chance_ancilla_is_one(state, n)
        expected = np.sin((2 * k + 1) * theta) ** 2
        print(f"    after {k} Grover steps: P(ancilla = 1) = {measured:.6f}, theory sin^2((2k+1)theta) = {expected:.6f}")
        error = abs(measured - expected)
        if error > max_error:
            max_error = error
        state = state.evolve(Q)
    passed = max_error < 1e-9
    results.append(check("each Q step rotates by 2*theta", passed, f"max error = {max_error:.2e}"))

    Q_matrix = Operator(Q).data
    start_state = Statevector(A).data
    eigenvalues, eigenvectors = np.linalg.eig(Q_matrix)
    phases = []
    weights = []
    for j in range(len(eigenvalues)):
        overlap = np.vdot(eigenvectors[:, j], start_state)
        weight = abs(overlap) ** 2
        if weight > 1e-6:
            phases.append(np.angle(eigenvalues[j]))
            weights.append(weight)

    passed = len(phases) == 2
    if passed:
        for j in range(2):
            if abs(abs(phases[j]) - 2 * theta) > 1e-7 or abs(weights[j] - 0.5) > 1e-7:
                passed = False
    detail = f"phases = {np.round(phases, 6)}, 2*theta = {2 * theta:.6f}, weights = {np.round(weights, 6)}"
    results.append(check("A|0> is half each of two Q eigenvectors with phases +/-2*theta", passed, detail))

    controlled_matrix = Operator(build_controlled_Q(A)).data
    size = len(Q_matrix)
    on_block = np.zeros((size, size), dtype=complex)
    off_block = np.zeros((size, size), dtype=complex)
    for row in range(size):
        for col in range(size):
            on_block[row, col] = controlled_matrix[2 * row + 1, 2 * col + 1]
            off_block[row, col] = controlled_matrix[2 * row, 2 * col]
    on_error = np.max(np.abs(on_block - Q_matrix))
    off_error = np.max(np.abs(off_block - np.eye(size)))
    passed = on_error < 1e-8 and off_error < 1e-8
    detail = f"control on: max error {on_error:.2e}, control off: max error {off_error:.2e}"
    results.append(check("controlled-Q is Q when control = 1 and nothing when control = 0", passed, detail))


def check_qft(results):
    for m in range(1, 7):
        my_qft = Operator(build_qft(m))
        qiskit_qft = Operator(QFTGate(m))
        passed = my_qft.equiv(qiskit_qft)
        results.append(check("my QFT matches Qiskit's QFTGate for m = " + str(m), passed, "same unitary"))


def check_qae(results):
    A, probabilities, normalized_payoffs, a = build_A_for_model()
    prices, bucket_probabilities = model.discretize_distribution()
    a_model, max_payoff = model.get_amplitude(prices, bucket_probabilities)

    for m in range(1, 6):
        qc = build_qae_circuit(A, m, measure=False)
        eval_qubits = list(range(m))
        circuit_probabilities = Statevector(qc).probabilities(qargs=eval_qubits)
        expected_probabilities = theory_distribution(a, m)

        total_difference = 0.0
        for y in range(2 ** m):
            total_difference = total_difference + abs(circuit_probabilities[y] - expected_probabilities[y])
        distance = 0.5 * total_difference

        most_likely_y = int(np.argmax(circuit_probabilities))
        estimate = model.amplitude_to_price(outcome_to_amplitude(most_likely_y, m), max_payoff)
        print(f"    m = {m}: most likely y = {most_likely_y}, estimated price = ${estimate:.4f}")

        passed = distance < 1e-8
        results.append(check("QAE output matches the Brassard formula for m = " + str(m), passed, f"distance = {distance:.2e}"))


def main():
    results = []
    check_A(results)
    check_Q(results)
    check_qft(results)
    check_qae(results)

    num_passed = 0
    for result in results:
        if result:
            num_passed = num_passed + 1
    print()
    print(f"{num_passed}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
