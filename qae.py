import numpy as np


def outcome_to_amplitude(y, num_eval_qubits):
    M = 2 ** num_eval_qubits
    return np.sin(np.pi * y / M) ** 2


def counts_to_outcomes(counts):
    outcomes = []
    frequencies = []
    for bitstring in counts:
        outcomes.append(int(bitstring, 2))
        frequencies.append(counts[bitstring])
    return outcomes, frequencies


def single_peak(distance, M):
    denominator = (M * np.sin(np.pi * distance / M)) ** 2
    if denominator < 1e-15:
        return 1.0
    numerator = np.sin(np.pi * distance) ** 2
    return numerator / denominator


def theory_distribution(a, num_eval_qubits):
    M = 2 ** num_eval_qubits
    theta = np.arcsin(np.sqrt(a))
    probabilities = []
    for y in range(M):
        first_peak = single_peak(y - M * theta / np.pi, M)
        second_peak = single_peak(y + M * theta / np.pi, M)
        probabilities.append(0.5 * first_peak + 0.5 * second_peak)
    return np.array(probabilities)


def error_bound(a, num_eval_qubits):
    M = 2 ** num_eval_qubits
    return 2 * np.pi * np.sqrt(a * (1 - a)) / M + np.pi ** 2 / M ** 2


def oracle_calls(num_eval_qubits):
    return 2 ** (num_eval_qubits + 1) - 1
