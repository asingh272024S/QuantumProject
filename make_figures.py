import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit_aer import AerSimulator

import model
from circuits import build_A, build_controlled_Q, build_Q, build_qae_circuit, load_distribution
from qae import counts_to_outcomes, outcome_to_amplitude, theory_distribution
from run_noiseless import RESULTS_FOLDER, SHOTS, run_qae

HISTOGRAM_M = 5
QAE_COLOR = "#257de0"
MC_COLOR = "#f47230"
BOUND_COLOR = "#8a8a8a"


def build_A_for_model():
    prices, probabilities = model.discretize_distribution()
    payoffs = model.compute_payoffs(prices)
    a, max_payoff = model.get_amplitude(prices, probabilities)
    normalized_payoffs = payoffs / max_payoff
    A = build_A(probabilities, normalized_payoffs)
    return A, a, max_payoff, probabilities


def read_table():
    filename = os.path.join(RESULTS_FOLDER, "noiseless_results.csv")
    rows = []
    with open(filename, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(row)
    return rows


def plot_error_scaling(rows):
    calls = []
    qae_errors = []
    mc_errors = []
    bounds = []
    for row in rows:
        calls.append(int(row["oracle_calls"]))
        qae_errors.append(float(row["qae_error"]))
        mc_errors.append(float(row["mc_median_error"]))
        bounds.append(float(row["error_bound"]))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(calls, qae_errors, color=QAE_COLOR, linewidth=2, marker="o", markersize=8, label="QAE (most likely price)")
    ax.plot(calls, mc_errors, color=MC_COLOR, linewidth=2, marker="s", markersize=8, label="Monte Carlo (median of 2000 runs)")
    ax.plot(calls, bounds, color=BOUND_COLOR, linewidth=1.5, linestyle="--", label="QAE error bound (Brassard et al.)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 30)
    ax.set_xticks(calls)
    ax.set_xticklabels([str(c) for c in calls])
    ax.set_xlabel("Oracle calls (uses of A or its inverse)")
    ax.set_ylabel("Price error (dollars)")
    ax.set_title("Price error vs number of oracle calls")
    ax.grid(True, color="#e4e4e4")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    filename = os.path.join(RESULTS_FOLDER, "error_scaling.png")
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    return filename


def plot_histogram(A, a, max_payoff):
    simulator = AerSimulator()
    counts = run_qae(A, HISTOGRAM_M, simulator)
    outcomes, frequencies = counts_to_outcomes(counts)

    simulated = {}
    for i in range(len(outcomes)):
        price = round(model.amplitude_to_price(outcome_to_amplitude(outcomes[i], HISTOGRAM_M), max_payoff), 6)
        if price in simulated:
            simulated[price] = simulated[price] + frequencies[i] / SHOTS
        else:
            simulated[price] = frequencies[i] / SHOTS

    expected = {}
    theory = theory_distribution(a, HISTOGRAM_M)
    for y in range(2 ** HISTOGRAM_M):
        price = round(model.amplitude_to_price(outcome_to_amplitude(y, HISTOGRAM_M), max_payoff), 6)
        if price in expected:
            expected[price] = expected[price] + theory[y]
        else:
            expected[price] = theory[y]

    plot_prices = []
    simulated_values = []
    expected_values = []
    for price in sorted(simulated.keys()):
        if price <= 40:
            plot_prices.append(price)
            simulated_values.append(simulated[price])
            expected_values.append(expected[price])

    exact_price = model.exact_discretized_price(*model.discretize_distribution())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(plot_prices, simulated_values, width=0.6, color=QAE_COLOR, label="Simulator (" + str(SHOTS) + " shots)")
    ax.plot(plot_prices, expected_values, linestyle="none", marker="D", markersize=7, color="#222222", label="Theory")
    ax.axvline(exact_price, color=MC_COLOR, linewidth=2, label=f"Exact price (\\${exact_price:.2f})")

    ax.set_xlabel("Estimated price (dollars)")
    ax.set_ylabel("Probability")
    ax.set_title("QAE output with m = " + str(HISTOGRAM_M) + " evaluation qubits")
    ax.grid(True, axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    filename = os.path.join(RESULTS_FOLDER, "histogram_m" + str(HISTOGRAM_M) + ".png")
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    return filename


def draw_circuits(A, probabilities):
    circuits = []
    circuits.append(("circuit_load_distribution", load_distribution(probabilities)))
    circuits.append(("circuit_Q", build_Q(A)))
    circuits.append(("circuit_controlled_Q", build_controlled_Q(A)))
    circuits.append(("circuit_qae_m3", build_qae_circuit(A, 3)))

    filenames = []
    for name, qc in circuits:
        filename = os.path.join(RESULTS_FOLDER, name + ".png")
        qc.draw("mpl", fold=-1, filename=filename)
        plt.close("all")
        filenames.append(filename)
    return filenames


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    A, a, max_payoff, probabilities = build_A_for_model()

    rows = read_table()
    print("Saved " + plot_error_scaling(rows))
    print("Saved " + plot_histogram(A, a, max_payoff))
    for filename in draw_circuits(A, probabilities):
        print("Saved " + filename)


if __name__ == "__main__":
    main()
