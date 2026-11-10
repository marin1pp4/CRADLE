#include "CRADLE/CustomCoefficientValidator.hh"
#include "CRADLE/Utilities.hh"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace CRADLE;

int main() {

    // ========================================================
    // Test 1: Adaptive convergence for constant coefficients
    // ========================================================

    const double E_min = utilities::EMASSC2 + 1.0;
    const double E_max = utilities::EMASSC2 + 1000.0;

    // Constant beta-neutrino correlation coefficient
    const double a = 0.3;

    auto evaluator = [](double) {

        customcoefficients::CorrelationCoefficients coeff{};

        coeff.a = 0.3;
        coeff.b = 0.0;
        coeff.c = 0.0;
        coeff.A = 0.0;
        coeff.B = 0.0;
        coeff.D = 0.0;

        return coeff;
    };

    // Execute adaptive grid scan
    const auto result = polarisation::AdaptiveGridScanMinimum(
        E_min,
        E_max,
        11,      // Initial NE
        21,      // Initial NU
        21,      // Initial NV
        1e-8,    // Convergence tolerance
        5,       // Maximum iterations
        2,       // Required consecutive passes
        evaluator
    );

    // ========================================================
    // Analytical minimum
    // ========================================================

    const double beta =
        std::sqrt(
            1.0 -
            std::pow(utilities::EMASSC2 / E_max, 2)
        );

    const double expectedMinimum = 1.0 - a * beta;

    // ========================================================
    // Verify convergence
    // ========================================================

    assert(result.converged);

    assert(result.iterations == 3);

    assert(
        std::abs(
            result.finalResult.minimumValue - expectedMinimum
        ) < 1e-10
    );

    assert(result.history.size() == 3);

    // Verify nested-grid refinement
    assert(result.history[0].N_E == 11);
    assert(result.history[1].N_E == 21);
    assert(result.history[2].N_E == 41);

    assert(result.history[0].N_u == 21);
    assert(result.history[1].N_u == 41);
    assert(result.history[2].N_u == 81);

    // Verify monotonicity
    for (std::size_t i = 1; i < result.history.size(); ++i) {

        const double previous =
            result.history[i - 1].result.minimumValue;

        const double current =
            result.history[i].result.minimumValue;

        assert(current <= previous + 1e-12);
    }

    // ========================================================
    // Print results
    // ========================================================

    std::cout << "\nAdaptive grid scan test\n";

    for (const auto& step : result.history) {

        std::cout
            << "Iteration " << step.iteration
            << " | NE=" << step.N_E
            << " NU=" << step.N_u
            << " NV=" << step.N_v
            << " | W_min=" << step.result.minimumValue
            << " | Delta=" << step.delta
            << '\n';
    }

    std::cout
        << "\nAnalytical minimum : "
        << expectedMinimum
        << "\nNumerical minimum  : "
        << result.finalResult.minimumValue
        << "\nConverged          : "
        << std::boolalpha << result.converged
        << "\nIterations         : "
        << result.iterations
        << "\n";

    std::cout << "\nTEST PASSED\n";

    // ========================================================
    // Test 2: Stop immediately when a negative value is found
    // ========================================================

    auto negativeEvaluator = [](double) {

        customcoefficients::CorrelationCoefficients coeff{};

        coeff.a = 2.0;
        coeff.b = 0.0;
        coeff.c = 0.0;
        coeff.A = 0.0;
        coeff.B = 0.0;
        coeff.D = 0.0;

        return coeff;
    };

    const auto negativeResult = polarisation::AdaptiveGridScanMinimum(
        E_min,
        E_max,
        11,
        21,
        21,
        1e-8,
        5,
        2,
        negativeEvaluator
    );

    // A negative distribution must be detected.
    assert(negativeResult.finalResult.negativeFound);

    // The scan must stop after the first iteration.
    assert(negativeResult.iterations == 1);

    // Negative distributions must never be marked as converged.
    assert(!negativeResult.converged);

    // Only one grid evaluation should be recorded.
    assert(negativeResult.history.size() == 1);

    std::cout
    << "\nNegative distribution test"
    << "\nW_min     : "
    << negativeResult.finalResult.minimumValue
    << "\nIterations: "
    << negativeResult.iterations
    << "\nTEST PASSED\n";

    // ========================================================
    // Test 3: Maximum iterations reached before convergence
    // ========================================================

    const auto limitedResult = polarisation::AdaptiveGridScanMinimum(
        E_min,
        E_max,
        11,       // Initial NE
        21,       // Initial NU
        21,       // Initial NV
        1e-8,     // Convergence tolerance
        2,        // Maximum iterations
        2,        // Required consecutive passes
        evaluator
    );

    // Two iterations provide only one convergence comparison.
    assert(!limitedResult.converged);
    assert(limitedResult.iterations == 2);
    assert(limitedResult.history.size() == 2);
    assert(!limitedResult.finalResult.negativeFound);

    std::cout
    << "\nMaximum iterations test"
    << "\nConverged  : " << std::boolalpha
    << limitedResult.converged
    << "\nIterations : " << limitedResult.iterations
    << "\nTEST PASSED\n";

    return 0;
}
