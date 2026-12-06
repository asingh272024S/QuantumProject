import numpy as np
from qiskit import QuantumCircuit, QuantumRegister


def get_bit(number, position):
    return (number // (2 ** position)) % 2


def controlled_ry_on_state(qc, angle, controls, target, control_state):
    flipped = []
    for k in range(len(controls)):
        if get_bit(control_state, k) == 0:
            qc.x(controls[k])
            flipped.append(controls[k])

    if len(controls) == 0:
        qc.ry(angle, target)
    else:
        qc.mcry(angle, controls, target)

    for q in flipped:
        qc.x(q)


def load_distribution(probabilities):
    num_qubits = int(np.log2(len(probabilities)))
    qc = QuantumCircuit(num_qubits, name="A_p")

    for level in range(num_qubits):
        target = num_qubits - 1 - level
        controls = []
        for q in range(target + 1, num_qubits):
            controls.append(q)

        block_size = 2 ** (num_qubits - level)
        half = block_size // 2

        for prefix in range(2 ** level):
            start = prefix * block_size
            block_total = 0.0
            lower_total = 0.0
            for i in range(start, start + block_size):
                block_total = block_total + probabilities[i]
                if i < start + half:
                    lower_total = lower_total + probabilities[i]

            if block_total == 0:
                continue

            ratio = lower_total / block_total
            if ratio > 1.0:
                ratio = 1.0
            angle = 2 * np.arccos(np.sqrt(ratio))

            controlled_ry_on_state(qc, angle, controls, target, prefix)

    return qc


def encode_payoff(normalized_payoffs):
    num_qubits = int(np.log2(len(normalized_payoffs)))
    qc = QuantumCircuit(num_qubits + 1, name="A_f")

    controls = []
    for q in range(num_qubits):
        controls.append(q)
    target = num_qubits

    for i in range(len(normalized_payoffs)):
        if normalized_payoffs[i] > 0:
            angle = 2 * np.arcsin(np.sqrt(normalized_payoffs[i]))
            controlled_ry_on_state(qc, angle, controls, target, i)

    return qc


def build_A(probabilities, normalized_payoffs):
    num_qubits = int(np.log2(len(probabilities)))
    price_register = QuantumRegister(num_qubits, "price")
    ancilla_register = QuantumRegister(1, "anc")
    qc = QuantumCircuit(price_register, ancilla_register, name="A")

    distribution_gate = load_distribution(probabilities).to_gate()
    payoff_gate = encode_payoff(normalized_payoffs).to_gate()

    qc.append(distribution_gate, list(price_register))
    qc.append(payoff_gate, list(price_register) + list(ancilla_register))

    return qc
