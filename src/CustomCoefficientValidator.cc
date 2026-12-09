#include "CRADLE/CustomCoefficientValidator.hh"
#include "CRADLE/Polarisation.hh"
#include "CRADLE/Utilities.hh"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <chrono>

namespace CRADLE {
namespace polarisation {
    namespace {
        constexpr double kPositivityTolerance = 1.0e-12;
    } // namespace

GridScanResult GridScanMinimum(
    double E_min,
    double E_max,
    int N_E,
    int N_u,
    int N_v,
    const std::function<CRADLE::customcoefficients::CorrelationCoefficients(double)>& evaluateCoefficients)
{
    // Validate grid parameters.
    if (N_E < 2 || N_u < 2 || N_v < 2 ||
        !std::isfinite(E_min) ||
        !std::isfinite(E_max) ||
        E_min <= EMASSC2 ||
        E_max <= E_min ||
        !evaluateCoefficients) {

        throw std::invalid_argument(
            "Invalid grid scan parameters"
        );
    }

    GridScanResult result;

    // Loop over electron energies.
    for (int i = 0; i < N_E; ++i) {

        const double Ee = E_min + i * (E_max - E_min) / (N_E - 1);

        // Evaluate correlation coefficients once per energy.
        const customcoefficients::CorrelationCoefficients coeff = evaluateCoefficients(Ee);

        // Check the evaluated coefficients.
        if (!std::isfinite(coeff.a) ||
            !std::isfinite(coeff.b) ||
            !std::isfinite(coeff.c) ||
            !std::isfinite(coeff.A) ||
            !std::isfinite(coeff.B) ||
            !std::isfinite(coeff.D)) {

            throw std::runtime_error("Non-finite correlation coefficient");
        }

        // Loop over electron polar angle.
        for (int j = 0; j < N_u; ++j) {

            const double u = -1.0 + 2.0 * j / (N_u - 1);

            // Loop over neutrino polar angle.
            for (int k = 0; k < N_v; ++k) {

                const double v = -1.0 + 2.0 * k / (N_v - 1);

                // Exact minimization over azimuthal angle phi.
                const double W = AnalyticalMinimumAngCorrFactor(coeff.a,coeff.b,coeff.c,coeff.A,coeff.B,coeff.D,Ee,u,v);

                // Check numerical validity.
                if (!std::isfinite(W)) {

                    throw std::runtime_error(
                        "Non-finite angular correlation factor"
                    );
                }

                // Update global minimum.
                if (W < result.minimumValue) {
                    result.minimumValue = W;
                    result.energy = Ee;
                    result.u = u;
                    result.v = v;
                }
            }
        }
    }

    // Reject only negative values beyond numerical round-off.
    result.negativeFound = (result.minimumValue < -kPositivityTolerance);

    return result;
}

// ============================================================
// Adaptive grid-scan minimum
// ============================================================

AdaptiveGridScanResult AdaptiveGridScanMinimum(
    double E_min,
    double E_max,
    int initial_N_E,
    int initial_N_u,
    int initial_N_v,
    double tolerance,
    int maxIterations,
    int consecutivePasses,
    const std::function<customcoefficients::CorrelationCoefficients(double)>& evaluateCoefficients)
{

    if (!std::isfinite(tolerance) || tolerance <= 0.0) {
        throw std::invalid_argument(
            "AdaptiveGridScan: tolerance must be positive and finite."
        );
    }

    if (initial_N_E < 2 || initial_N_u < 2 || initial_N_v < 2) {
        throw std::invalid_argument(
            "AdaptiveGridScan: initial grid sizes must be >= 2."
        );
    }

    if (maxIterations < 2 ||
        consecutivePasses < 1) {

        throw std::invalid_argument(
            "AdaptiveGridScan: invalid convergence settings."
        );
        }

        AdaptiveGridScanResult adaptiveResult;

        int N_E = initial_N_E;
        int N_u = initial_N_u;
        int N_v = initial_N_v;

        double previousMinimum = std::numeric_limits<double>::quiet_NaN();

        int successfulPasses = 0;

        // Safety limit on the total number of grid points.
        constexpr long long maxGridPoints = 100000000LL;

        for (int iteration = 1; iteration <= maxIterations; ++iteration) {

            const long long gridPoints =
            static_cast<long long>(N_E) * N_u * N_v;

            if (gridPoints > maxGridPoints) {
                throw std::runtime_error(
                    "AdaptiveGridScan: maximum grid size exceeded."
                );
            }

            // Evaluate the minimum on the current grid.
            const GridScanResult currentResult = GridScanMinimum(E_min, E_max, N_E, N_u, N_v, evaluateCoefficients);

            // Store iteration information.
            GridScanIteration step;

            step.iteration = iteration;
            step.N_E = N_E;
            step.N_u = N_u;
            step.N_v = N_v;
            step.result = currentResult;

            if (iteration > 1) {

                step.delta = std::abs(
                    currentResult.minimumValue - previousMinimum
                );

                if (step.delta < tolerance) {
                    ++successfulPasses;
                } else {
                    successfulPasses = 0;
                }
            }

            // Save the current iteration.
            adaptiveResult.history.push_back(step);
            adaptiveResult.finalResult = currentResult;
            adaptiveResult.iterations = iteration;
            adaptiveResult.finalDelta = step.delta;

            if (currentResult.negativeFound) {
                return adaptiveResult;
            }

            if (successfulPasses >= consecutivePasses) {
                adaptiveResult.converged = true;
                return adaptiveResult;
            }

            if (iteration < maxIterations) {

                // Avoid integer overflow during refinement.
                const int maxSafeN =
                (std::numeric_limits<int>::max() - 1) / 2;

                if (N_E > maxSafeN ||
                    N_u > maxSafeN ||
                    N_v > maxSafeN) {

                    throw std::runtime_error(
                        "AdaptiveGridScan: grid resolution overflow."
                    );
                    }

                    // Nested-grid refinement:
                    // N_new = 2*N_old - 1

                    N_E = 2 * N_E - 1;
                    N_u = 2 * N_u - 1;
                    N_v = 2 * N_v - 1;
            }

            previousMinimum = currentResult.minimumValue;
        }

        // Maximum iterations reached without convergence.
        return adaptiveResult;
}

GridScanResult ValidateCorrelationCoefficients(
    double E_min,
    double E_max,
    int N_E,
    int N_u,
    int N_v,
    const customcoefficients::CustomCoefficientContext& ctx,
    const customcoefficients::BetaTransitionParameters& parameters,
    const customcoefficients::CustomCoefficientExpressions& expressions)
{
    auto evaluateCoefficients = [&](double Ee) {
        return customcoefficients::EvaluateCorrelationCoefficients(Ee, ctx, parameters, expressions);
    };

    return GridScanMinimum(E_min, E_max, N_E, N_u, N_v, evaluateCoefficients);
}

void ValidateTransitionOnce(
    const std::string& transitionKey,
    const std::vector<std::vector<double>>& spectrum,
    const customcoefficients::CustomCoefficientContext& ctx,
    const customcoefficients::BetaTransitionParameters& parameters,
    const customcoefficients::CustomCoefficientExpressions& expressions,
    int N_E,
    int N_u,
    int N_v,
    bool autoConvergence,
    double tolerance,
    int maxIterations,
    int consecutivePasses)
{
    static std::mutex validationMutex;
    static std::set<std::string> validatedConfigurations;

    // Protect the complete check-validation-register sequence.
    std::lock_guard<std::mutex> lock(validationMutex);

    double Tmin = std::numeric_limits<double>::infinity();
    double Tmax = -std::numeric_limits<double>::infinity();

    for (const auto& point : spectrum) {

        if (point.empty()) {
            throw std::runtime_error("GridScan: invalid spectrum entry.");
        }

        const double T = point[0];

        if (!std::isfinite(T)) {
            throw std::runtime_error("GridScan: non-finite spectrum energy.");
        }

        if (T > 0.0) {
            Tmin = std::min(Tmin, T);
        }

        Tmax = std::max(Tmax, T);
    }

    if (!std::isfinite(Tmin) || !std::isfinite(Tmax) || Tmin > Tmax) {
        throw std::runtime_error("GridScan: invalid energy interval.");
    }

    const double E_min = Tmin + utilities::EMASSC2;
    const double E_max = Tmax + utilities::EMASSC2;

    std::ostringstream keyStream;
    keyStream << std::setprecision(17);

    keyStream << transitionKey << "|" << E_min << "|" << E_max << "|" << N_E << "|" << N_u
              << "|" << N_v << "|" << ctx.rho << "|" << ctx.rM << "|" << ctx.mf << "|" << ctx.mgt
              << "|" << ctx.ji << "|" << ctx.jf << "|" << ctx.Z << "|" << ctx.betaType << "|" << ctx.CS
              << "|" << ctx.CSP << "|" << ctx.CV << "|" << ctx.CVP << "|" << ctx.CT<< "|" << ctx.CTP
              << "|" << ctx.CA << "|" << ctx.CAP << "|" << parameters.a_conf << "|" << parameters.b_conf
              << "|" << parameters.polMag << "|" << parameters.alignment
              << "|" << static_cast<int>(parameters.calculationMode) << "|" << expressions.a
              << "|" << expressions.b << "|" << expressions.c << "|" << expressions.A
              << "|" << expressions.B << "|" << expressions.D
              << "|" << autoConvergence
              << "|" << tolerance
              << "|" << maxIterations
              << "|" << consecutivePasses;

    const std::string validationKey = keyStream.str();

    if (validatedConfigurations.count(validationKey) != 0) {
        return;
    }

    std::ostringstream report;

    report << std::fixed << std::setprecision(10);

    report
    << "\n========================================================\n"
    << "          ANGULAR DISTRIBUTION GRID SCAN\n"
    << "========================================================\n\n"

    << "Transition      : " << transitionKey << "\n\n"

    << "Energy range    : ["
    << E_min << ", " << E_max << "] keV\n\n";

    report
    << (autoConvergence
    ? "Initial grid resolution :\n"
    : "Grid resolution :\n")
    << "    Energy (NE) : " << N_E << '\n'
    << "    u      (NU) : " << N_u << '\n'
    << "    v      (NV) : " << N_v << "\n\n";

    if (autoConvergence) {
        report
        << "Convergence mode : Automatic\n"
        << "Tolerance        : " << std::scientific
        << tolerance << std::fixed << '\n'
        << "Max iterations   : " << maxIterations << '\n'
        << "Required passes  : " << consecutivePasses
        << "\n\n";

    } else {
        report
        << "Grid points     : "
        << static_cast<long long>(N_E) * N_u * N_v
        << "\n\n";
    }

    // ============================================================
    // Execute fixed or adaptive grid scan
    // ============================================================
    const auto scanStart = std::chrono::steady_clock::now();

    GridScanResult result;
    AdaptiveGridScanResult adaptiveResult;

    if (autoConvergence) {

        // Evaluate coefficients using the same physics implementation
        // employed by the event generator.
        auto evaluateCoefficients = [&](double Ee) {
            return customcoefficients::EvaluateCorrelationCoefficients(Ee, ctx, parameters, expressions);
        };

        adaptiveResult = AdaptiveGridScanMinimum(E_min, E_max, N_E, N_u, N_v, tolerance, maxIterations,
            consecutivePasses, evaluateCoefficients);

        result = adaptiveResult.finalResult;

    } else {
        // Preserve the original fixed-grid implementation.
        result = ValidateCorrelationCoefficients(E_min, E_max, N_E, N_u, N_v, ctx, parameters, expressions);
    }

    const auto scanEnd = std::chrono::steady_clock::now();
    const double scanTime = std::chrono::duration<double>(scanEnd - scanStart).count();

    // ============================================================
    // Adaptive convergence history
    // ============================================================

    if (autoConvergence) {

        report
        << "--------------------------------------------------------\n"
        << "ADAPTIVE GRID REFINEMENT\n"
        << "--------------------------------------------------------\n\n";

        report
        << "Iteration | NE | NU | NV | W_min | Delta\n";

        for (const auto& step : adaptiveResult.history) {

            report
            << step.iteration << " | "
            << step.N_E << " | "
            << step.N_u << " | "
            << step.N_v << " | "
            << step.result.minimumValue << " | ";

            if (std::isfinite(step.delta)) {
                report << std::scientific
                << step.delta
                << std::fixed;
            } else {
                report << "N/A";
            }

            report << '\n';
        }

        report
        << "\nConvergence     : "
        << (adaptiveResult.converged
        ? "ACHIEVED"
        : "NOT ACHIEVED")
        << "\n\n";

        report
        << "Final resolution:\n"
        << "    Energy (NE) : " << adaptiveResult.history.back().N_E << '\n'
        << "    u      (NU) : " << adaptiveResult.history.back().N_u << '\n'
        << "    v      (NV) : " << adaptiveResult.history.back().N_v
        << "\n\n";
    }

    // ============================================================
    // 5. Print validation results
    // ============================================================
    // Check whether the minimum is finite.
    const bool finiteMinimum =
    std::isfinite(result.minimumValue);

    // Keep full precision for numerical diagnostics.
    std::cout << std::scientific << std::setprecision(17)
    << "W_MIN = " << result.minimumValue << '\n';

    // Allow small negative values caused by floating-point round-off.
    const bool positivityPassed =
    finiteMinimum &&
    !result.negativeFound &&
    result.minimumValue >= -kPositivityTolerance;

    const bool roundoffDetected =
    finiteMinimum &&
    result.minimumValue < 0.0 &&
    result.minimumValue >= -kPositivityTolerance;

    const bool convergencePassed =
    !autoConvergence || adaptiveResult.converged;

    const bool validationPassed =
    positivityPassed && convergencePassed;

    report
    << "--------------------------------------------------------\n"
    << "MINIMUM ANGULAR DISTRIBUTION\n"
    << "--------------------------------------------------------\n\n"

    << "W_min           : " << result.minimumValue << '\n'
    << "Electron energy : " << result.energy << " keV\n"
    << "u               : " << result.u << '\n'
    << "v               : " << result.v << "\n\n"

    << "--------------------------------------------------------\n"

    << "Validation      : "
    << (validationPassed
    ? "PASS"
    : (positivityPassed ? "INCOMPLETE" : "FAIL"))
    << '\n'

    << (!positivityPassed
    ? "Negative or non-finite angular distribution detected.\n"
    : (!convergencePassed
    ? "No negative values found, but convergence was not achieved.\n"
    : "No negative values found in the scanned grid.\n"))

    << "Grid scan time  : "
    << scanTime << " s\n"

    << "========================================================\n";

    std::cout << report.str();

    if (roundoffDetected) {
        std::cout
        << "WARNING: Small negative angular minimum accepted "
        << "within numerical tolerance.\n"
        << "W_min = " << std::scientific
        << std::setprecision(17)
        << result.minimumValue << '\n'
        << "Tolerance = " << kPositivityTolerance << '\n';
    }

    if (!positivityPassed) {
        throw std::runtime_error(
            "GridScan failed: negative angular distribution."
        );
    }

    if (!convergencePassed) {
        throw std::runtime_error(
            "GridScan failed: adaptive convergence not achieved."
        );
    }

    // Reject invalid distributions.
    if (!finiteMinimum) {
        throw std::runtime_error(
            "GridScan: non-finite angular distribution."
        );
    }

    if (!validationPassed) {
        throw std::runtime_error(
            "GridScan failed: negative angular distribution."
        );
    }

    // Register only successful validations.
    validatedConfigurations.insert(validationKey);

}

} // namespace polarisation
} // namespace CRADLE
