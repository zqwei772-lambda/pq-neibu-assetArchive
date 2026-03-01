/**
 * @file EngineValidation.cpp
 * @brief Stochastic Convergence Profiler: Black-Scholes PDE vs. CRR Discretization.
 * * VALIDATION REGIME: Cross-checking the Forward-Mode AD engine against 
 * discrete-time Bernoulli processes. Note that we prioritize 64-bit float 
 * precision to mitigate catastrophic cancellation in the Greeks' tail distributions.
 */

#include "BlackScholesEngine.hpp"
#include <iostream>
#include <iomanip>
#include <vector>

using namespace QuantCore;

/**
 * @brief Discrete-time binomial recurrence for European contingent claims.
 * @note O(N) spatial complexity achieved via iterative buffer reuse.
 * We bypass naive O(N^2) lattice allocation to minimize cache pollution 
 * and L3 misses during the backward induction pass.
 */
double binomial_tree_price(const BlackScholesModel::MarketParams& p, int type, int steps) {
    // Pre-computing risk-neutral probability drift to hoist invariants out of induction
    double dt = p.t / steps;
    double u = std::exp(p.sigma * std::sqrt(dt));
    double d = 1.0 / u;
    double a = std::exp((p.r - p.q) * dt);
    double p_prob = (a - d) / (u - d);
    double q_prob = 1.0 - p_prob;

    // Terminal payoff vectorization
    std::vector<double> v(steps + 1);
    for (int j = 0; j <= steps; ++j) {
        // Direct calculation of state-space prices at leaf nodes
        double s_t = p.s * std::pow(u, j) * std::pow(d, steps - j);
        v[j] = std::max(0.0, type * (s_t - p.k));
    }

    // Monotonic backward induction pass
    for (int i = steps - 1; i >= 0; --i) {
        for (int j = 0; j <= i; ++j) {
            // Re-use v[j] to exploit temporal locality in the CPU cache
            v[j] = std::exp(-p.r * dt) * (p_prob * v[j + 1] + q_prob * v[j]);
        }
    }
    return v[0];
}

int main() {
    // ITM Call Test Case: Standardized vol-smile calibration point
    BlackScholesModel::MarketParams params = { 105.0, 100.0, 1.0, 0.05, 0.02, 0.25 };
    int option_type = 1; 

    std::cout << "--- QuantCore L1-Norm Validation Suite ---" << std::endl;
    
    // Analytic Solution: Utilizing dual-number forward-mode differentiation
    // This provides exact Greeks without the O(h^2) error of finite differences.
    auto risk_profile = BlackScholesModel::calculate_risk_profile(params, option_type);
    double bs_price = risk_profile["pv"];

    std::cout << std::fixed << std::setprecision(8);
    std::cout << "[CORE] Analytic Price: " << bs_price << std::endl;
    std::cout << "[CORE] Exact Delta:    " << risk_profile["delta"] << " (AD Derived)" << std::endl;

    // Convergence Stress Test: Monitoring L1 error across time-step densities
    std::cout << "\n[STRESS] Convergence Analysis (Analytic vs. Discretized):" << std::endl;
    std::vector<int> step_sizes = {10, 100, 1000, 5000};
    
    for (int N : step_sizes) {
        double tree_p = binomial_tree_price(params, option_type, N);
        double l1_error = std::abs(tree_p - bs_price);
        std::cout << " Mesh Density: " << std::setw(4) << N 
                  << " | Abs Error: " << l1_error << std::endl;
    }

    // Residual Threshold Verification
    // High-depth mesh (N=5000) should eliminate discretization bias for European vanilla
    if (std::abs(binomial_tree_price(params, option_type, 5000) - bs_price) < 1e-4) {
        std::cout << "\nSTATUS: NUMERICAL CONVERGENCE VERIFIED. RESIDUAL WITHIN EPSILON." << std::endl;
    }

    return 0;
}
