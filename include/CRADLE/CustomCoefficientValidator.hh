#ifndef CRADLE_CUSTOM_COEFFICIENT_VALIDATOR_HH
#define CRADLE_CUSTOM_COEFFICIENT_VALIDATOR_HH

#include <functional>
#include <limits>
#include <string>
#include <vector>
#include "CRADLE/CustomCoefficients.hh"

namespace CRADLE{
    namespace polarisation {

        struct GridScanResult {
            double minimumValue = std::numeric_limits<double>::infinity();
            double energy = 0.0;
            double u = 0.0;
            double v = 0.0;
            bool negativeFound = false;
        };

        struct GridScanIteration {
            int iteration = 0;
            int N_E = 0;
            int N_u = 0;
            int N_v = 0;

            GridScanResult result;
            double delta = std::numeric_limits<double>::quiet_NaN();
        };

        struct AdaptiveGridScanResult {
            GridScanResult finalResult;
            bool converged = false;
            int iterations = 0;
            double finalDelta = std::numeric_limits<double>::quiet_NaN();

            std::vector<GridScanIteration> history;
        };

        GridScanResult GridScanMinimum(
            double E_min,
            double E_max,
            int N_E,
            int N_u,
            int N_v,
            const std::function<
            customcoefficients::CorrelationCoefficients(double)
            >& evaluateCoefficients
        );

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
            const std::function<customcoefficients::CorrelationCoefficients(double)>& evaluateCoefficients
        );

        // Validate the angular distribution using the same
        // coefficient evaluator employed by the event generator.
        GridScanResult ValidateCorrelationCoefficients(
            double E_min,
            double E_max,
            int N_E,
            int N_u,
            int N_v,
            const customcoefficients::CustomCoefficientContext& ctx,
            const customcoefficients::BetaTransitionParameters& parameters,
            const customcoefficients::CustomCoefficientExpressions& expressions
        );

        // Validate the angular distribution once per transition/configuration.
        // A negative distribution raises std::runtime_error.
        void ValidateTransitionOnce(
            const std::string& transitionKey,
            const std::vector<std::vector<double>>& spectrum,
            const customcoefficients::CustomCoefficientContext& ctx,
            const customcoefficients::BetaTransitionParameters& parameters,
            const customcoefficients::CustomCoefficientExpressions& expressions,
            int N_E,
            int N_u,
            int N_v,
            bool autoConvergence = false,
            double tolerance = 1e-5,
            int maxIterations = 8,
            int consecutivePasses = 2
        );
    }
}

#endif
