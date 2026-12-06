import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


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


def zero_reflection(num_qubits):
    qc = QuantumCircuit(num_qubits, name="S_0")
    last = num_qubits - 1

    for q in range(num_qubits):
        qc.x(q)

    controls = []
    for q in range(last):
        controls.append(q)
    qc.h(last)
    qc.mcx(controls, last)
    qc.h(last)

    for q in range(num_qubits):
        qc.x(q)

    return qc


def build_Q(A):
    num_qubits = A.num_qubits
    ancilla = num_qubits - 1
    all_qubits = list(range(num_qubits))

    qc = QuantumCircuit(*A.qregs, name="Q")
    qc.z(ancilla)
    qc.append(A.inverse().to_gate(label="A_dg"), all_qubits)
    qc.append(zero_reflection(num_qubits).to_gate(), all_qubits)
    qc.append(A.to_gate(), all_qubits)
    qc.global_phase = qc.global_phase + np.pi

    return qc


def build_controlled_Q(A):
    num_qubits = A.num_qubits
    control = 0

    state_qubits = []
    for q in range(1, num_qubits + 1):
        state_qubits.append(q)
    ancilla = state_qubits[-1]

    qc = QuantumCircuit(num_qubits + 1, name="c-Q")

    qc.cz(control, ancilla)

    qc.append(A.inverse().to_gate(label="A_dg"), state_qubits)

    for q in state_qubits:
        qc.x(q)
    mcx_controls = [control]
    for q in state_qubits[:-1]:
        mcx_controls.append(q)
    qc.h(ancilla)
    qc.mcx(mcx_controls, ancilla)
    qc.h(ancilla)
    for q in state_qubits:
        qc.x(q)

    qc.append(A.to_gate(), state_qubits)

    qc.z(control)

    return qc


def build_qft(num_qubits):
    qc = QuantumCircuit(num_qubits, name="QFT")

    for j in range(num_qubits - 1, -1, -1):
        qc.h(j)
        for k in range(j - 1, -1, -1):
            angle = np.pi / (2 ** (j - k))
            qc.cp(angle, j, k)

    for i in range(num_qubits // 2):
        qc.swap(i, num_qubits - 1 - i)

    return qc


def build_qae_circuit(A, num_eval_qubits, measure=True):
    num_state_qubits = A.num_qubits
    eval_register = QuantumRegister(num_eval_qubits, "eval")
    qc = QuantumCircuit(eval_register, *A.qregs)
    if measure:
        qc.add_register(ClassicalRegister(num_eval_qubits, "y"))

    eval_qubits = []
    for q in range(num_eval_qubits):
        eval_qubits.append(q)
    state_qubits = []
    for q in range(num_eval_qubits, num_eval_qubits + num_state_qubits):
        state_qubits.append(q)

    qc.append(A.to_gate(), state_qubits)

    for q in eval_qubits:
        qc.h(q)

    controlled_Q = build_controlled_Q(A).to_gate()
    for j in range(num_eval_qubits):
        repetitions = 2 ** j
        for rep in range(repetitions):
            qc.append(controlled_Q, [eval_qubits[j]] + state_qubits)

    inverse_qft = build_qft(num_eval_qubits).inverse().to_gate(label="QFT_dg")
    qc.append(inverse_qft, eval_qubits)

    if measure:
        qc.measure(eval_qubits, list(range(num_eval_qubits)))

    return qc
