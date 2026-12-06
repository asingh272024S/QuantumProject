import csv
import os

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

import model
from circuits import build_A, build_qae_circuit
from qae import counts_to_outcomes, error_bound, oracle_calls, outcome_to_amplitude

EVAL_QUBIT_VALUES = [1, 2, 3, 4, 5, 6, 7]
SHOTS = 8192
MC_TRIALS = 2000
SEED = 7
RESULTS_FOLDER = "results"


def weighted_median(values, weights):
    pairs = []
    for i in range(len(values)):
        pairs.append((values[i], weights[i]))
    pairs.sort()

    total_weight = 0
    for pair in pairs:
        total_weight = total_weight + pair[1]

    running_weight = 0
    for pair in pairs:
        running_weight = running_weight + pair[1]
        if running_weight >= total_weight / 2:
            return pair[0]
    return pairs[-1][0]


def run_qae(A, num_eval_qubits, simulator):
    qc = build_qae_circuit(A, num_eval_qubits)
    compiled = transpile(qc, simulator, seed_transpiler=SEED)
    job = simulator.run(compiled, shots=SHOTS, seed_simulator=SEED)
    counts = job.result().get_counts()
    return counts


def summarize_qae(counts, num_eval_qubits, a, max_payoff, exact_price):
    outcomes, frequencies = counts_to_outcomes(counts)

    price_totals = {}
    errors = []
    shots_within_bound = 0
    bound = error_bound(a, num_eval_qubits)

    for i in range(len(outcomes)):
        a_estimate = outcome_to_amplitude(outcomes[i], num_eval_qubits)
        price_estimate = model.amplitude_to_price(a_estimate, max_payoff)
        price_key = round(price_estimate, 6)

        if price_key in price_totals:
            price_totals[price_key] = price_totals[price_key] + frequencies[i]
        else:
            price_totals[price_key] = frequencies[i]

        errors.append(abs(price_estimate - exact_price))

        if abs(a_estimate - a) <= bound:
            shots_within_bound = shots_within_bound + frequencies[i]

    most_likely_price = 0.0
    most_shots = 0
    for price_key in price_totals:
        if price_totals[price_key] > most_shots:
            most_shots = price_totals[price_key]
            most_likely_price = price_key

    median_error = weighted_median(errors, frequencies)
    chance_within_bound = shots_within_bound / SHOTS

    return most_likely_price, median_error, chance_within_bound


def monte_carlo_median_error(prices, probabilities, num_samples, exact_price, rng):
    errors = []
    for trial in range(MC_TRIALS):
        estimate = model.monte_carlo_price(prices, probabilities, num_samples, rng)
        errors.append(abs(estimate - exact_price))
    return np.median(errors)


def save_table(rows):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    filename = os.path.join(RESULTS_FOLDER, "noiseless_results.csv")
    columns = ["m", "oracle_calls", "qae_price", "qae_error", "qae_median_error",
               "error_bound", "chance_within_bound", "mc_median_error"]

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row in rows:
            line = []
            for column in columns:
                line.append(row[column])
            writer.writerow(line)

    return filename


def main():
    rng = np.random.default_rng(SEED)
    simulator = AerSimulator()

    prices, probabilities = model.discretize_distribution()
    payoffs = model.compute_payoffs(prices)
    a, max_payoff = model.get_amplitude(prices, probabilities)
    normalized_payoffs = payoffs / max_payoff
    exact_price = model.exact_discretized_price(prices, probabilities)
    black_scholes = model.black_scholes_price()

    A = build_A(probabilities, normalized_payoffs)

    print(f"a = {a:.6f}, max payoff = {max_payoff:.4f}")
    print(f"Exact discretized price = {exact_price:.4f}, Black-Scholes price = {black_scholes:.4f}")
    print(f"{SHOTS} shots per m, Monte Carlo median over {MC_TRIALS} trials")
    print()
    print(" m   calls   QAE price   |error|   QAE median   bound    P(in bound)   MC median")

    rows = []
    for m in EVAL_QUBIT_VALUES:
        calls = oracle_calls(m)
        counts = run_qae(A, m, simulator)
        qae_price, median_error, chance_within_bound = summarize_qae(counts, m, a, max_payoff, exact_price)
        bound_in_dollars = model.amplitude_to_price(error_bound(a, m), max_payoff)
        mc_error = monte_carlo_median_error(prices, probabilities, calls, exact_price, rng)

        row = {
            "m": m,
            "oracle_calls": calls,
            "qae_price": round(qae_price, 4),
            "qae_error": round(abs(qae_price - exact_price), 4),
            "qae_median_error": round(median_error, 4),
            "error_bound": round(bound_in_dollars, 4),
            "chance_within_bound": round(chance_within_bound, 4),
            "mc_median_error": round(mc_error, 4),
        }
        rows.append(row)

        print(f"{m:>2}   {calls:>5}   {row['qae_price']:>9.4f}   {row['qae_error']:>7.4f}   "
              f"{row['qae_median_error']:>10.4f}   {row['error_bound']:>6.3f}   "
              f"{row['chance_within_bound']:>11.3f}   {row['mc_median_error']:>9.4f}")

    filename = save_table(rows)
    print()
    print("Saved table to " + filename)


if __name__ == "__main__":
    main()
