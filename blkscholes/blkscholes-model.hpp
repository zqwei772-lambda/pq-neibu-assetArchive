/**
 * @file BlackScholesEngine.hpp
 * @brief High-performance Analytic Option Pricing via Forward-Mode Automatic Differentiation.
 * * Numerical sensitivity analysis utilizing Dual Number arithmetic to bypass 
 * the stability issues inherent in central finite difference approximations.
 */

#ifndef QUANT_CORE_BS_ENGINE_HPP
#define QUANT_CORE_BS_ENGINE_HPP

#include <cmath>
#include <map>
#include <string>
#include <algorithm>

namespace QuantCore {

    /**
     * @struct Dual
     * @brief Dual number implementation for first-order partial derivatives.
     * f(a + εb) = f(a) + εb f'(a)
     */
    struct Dual {
        double val; // Real component (Price)
        double eps; // Infinitesimal component (Sensitivity)

        Dual(double v = 0.0, double e = 0.0) : val(v), eps(e) {}

        // Overloads for AD arithmetic chain rule
        Dual operator+(const Dual& other) const { return {val + other.val, eps + other.eps}; }
        Dual operator-(const Dual& other) const { return {val - other.val, eps - other.eps}; }
        Dual operator*(const Dual& other) const { return {val * other.val, val * other.eps + eps * other.val}; }
        Dual operator/(const Dual& other) const { 
            return {val / other.val, (eps * other.val - val * other.eps) / (other.val * other.val)}; 
        }
    };

    // Transcendental function overloads for AD
    inline Dual exp(Dual d) { return {std::exp(d.val), d.eps * std::exp(d.val)}; }
    inline Dual log(Dual d) { return {std::log(d.val), d.eps / d.val}; }
    inline Dual sqrt(Dual d) { return {std::sqrt(d.val), d.eps / (2.0 * std::sqrt(d.val))}; }
    
    // Normal CDF approximation (Abramowitz & Stegun) for branchless performance
    inline Dual norm_cdf(Dual d) {
        auto cdf = [](double x) { return 0.5 * std::erfc(-x * M_SQRT1_2); };
        auto pdf = [](double x) { return std::exp(-0.5 * x * x) * M_1_SQRT2PI; };
        return {cdf(d.val), d.eps * pdf(d.val)};
    }

    class BlackScholesModel {
    public:
        struct MarketParams {
            double s, k, t, r, q, sigma;
        };

        /**
         * @brief Compute theoretical value and Greeks via vectorized dual arithmetic.
         * @param type 1 for Call, -1 for Put
         */
        static std::map<std::string, double> calculate_risk_profile(const MarketParams& p, int type) {
            std::map<std::string, double> greeks;

            // Spot sensitivity (Delta)
            Dual S{p.s, 1.0};
            Dual price = compute_price(S, p.k, p.t, p.r, p.q, p.sigma, type);
            greeks["delta"] = price.eps;
            greeks["pv"] = price.val;

            // Volatility sensitivity (Vega)
            Dual Sigma{p.sigma, 1.0};
            greeks["vega"] = compute_price(p.s, p.k, p.t, p.r, p.q, Sigma, type).eps;

            // Rate sensitivity (Rho)
            Dual R{p.r, 1.0};
            greeks["rho"] = compute_price(p.s, p.k, p.t, R, p.q, p.sigma, type).eps;

            return greeks;
        }

    private:
        template<typename T1, typename T2, typename T3, typename T4, typename T5, typename T6>
        static auto compute_price(T1 s, T2 k, T3 t, T4 r, T5 q, T6 sigma, int type) {
            auto d1 = (log(s / k) + (r - q + sigma * sigma * 0.5) * t) / (sigma * sqrt(t));
            auto d2 = d1 - sigma * sqrt(t);

            if (type == 1) // Call logic
                return s * exp(q * t * -1.0) * norm_cdf(d1) - k * exp(r * t * -1.0) * norm_cdf(d2);
            else // Put logic
                return k * exp(r * t * -1.0) * norm_cdf(d2 * -1.0) - s * exp(q * t * -1.0) * norm_cdf(d1 * -1.0);
        }
    };
}

#endif
