import numpy as np
from scipy.stats import norm

S0 = 100.0
K = 105.0
r = 0.05
sigma = 0.2
T = 1.0
num_price_qubits = 3
width = 3.0


def get_lognormal_parameters():
    mu = np.log(S0) + (r - 0.5 * sigma ** 2) * T
    s = sigma * np.sqrt(T)
    return mu, s


def discretize_distribution():
    mu, s = get_lognormal_parameters()
    num_points = 2 ** num_price_qubits

    low = np.exp(mu - width * s)
    high = np.exp(mu + width * s)
    edges = np.linspace(low, high, num_points + 1)

    prices = []
    probabilities = []
    for i in range(num_points):
        left = edges[i]
        right = edges[i + 1]
        midpoint = (left + right) / 2

        cdf_left = norm.cdf((np.log(left) - mu) / s)
        cdf_right = norm.cdf((np.log(right) - mu) / s)
        bucket_probability = cdf_right - cdf_left

        prices.append(midpoint)
        probabilities.append(bucket_probability)

    total_probability = sum(probabilities)
    for i in range(num_points):
        probabilities[i] = probabilities[i] / total_probability

    return np.array(prices), np.array(probabilities)


def call_payoff(price):
    if price > K:
        return price - K
    else:
        return 0.0


def compute_payoffs(prices):
    payoffs = []
    for price in prices:
        payoffs.append(call_payoff(price))
    return np.array(payoffs)


def discount_factor():
    return np.exp(-r * T)


def black_scholes_price():
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return price


def exact_discretized_price(prices, probabilities):
    payoffs = compute_payoffs(prices)
    expected_payoff = 0.0
    for i in range(len(prices)):
        expected_payoff = expected_payoff + probabilities[i] * payoffs[i]
    return discount_factor() * expected_payoff


def get_amplitude(prices, probabilities):
    payoffs = compute_payoffs(prices)
    max_payoff = max(payoffs)
    a = 0.0
    for i in range(len(prices)):
        a = a + probabilities[i] * payoffs[i] / max_payoff
    return a, max_payoff


def amplitude_to_price(a, max_payoff):
    return discount_factor() * max_payoff * a


def monte_carlo_price(prices, probabilities, num_samples, rng):
    payoffs = compute_payoffs(prices)
    sampled_indices = rng.choice(len(prices), size=num_samples, p=probabilities)
    total_payoff = 0.0
    for index in sampled_indices:
        total_payoff = total_payoff + payoffs[index]
    average_payoff = total_payoff / num_samples
    return discount_factor() * average_payoff


if __name__ == "__main__":
    prices, probabilities = discretize_distribution()
    payoffs = compute_payoffs(prices)
    a, max_payoff = get_amplitude(prices, probabilities)

    print("Bucket   Price    Probability   Payoff")
    for i in range(len(prices)):
        print(f"{i:>6}   {prices[i]:7.2f}   {probabilities[i]:.4f}        {payoffs[i]:6.2f}")
    print()
    print(f"Sum of probabilities:     {sum(probabilities):.6f}")
    print(f"Max payoff:               {max_payoff:.4f}")
    print(f"a = E[payoff] / max:      {a:.6f}")
    print(f"Exact discretized price:  {exact_discretized_price(prices, probabilities):.4f}")
    print(f"Black-Scholes price:      {black_scholes_price():.4f}")
