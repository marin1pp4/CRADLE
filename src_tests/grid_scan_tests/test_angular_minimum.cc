#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <tuple>

#include "CRADLE/CustomCoefficientValidator.hh"
#include "CRADLE/Polarisation.hh"
#include "CRADLE/Utilities.hh"
#include "CRADLE/CustomCoefficients.hh"

int main() {

    // Energy in keV
    const double Ee = 2000.0;

    // Effective correlation coefficients
    const double a = 0.3;
    const double b = -0.05;
    const double c = 0.0;
    const double A = 0.4;
    const double B = -0.2;
    const double D = 0.3;

    // Angular variables
    const double u = -1.0;
    const double v = 1.0;

    // Analytical minimum over phi
    const double W_min = CRADLE::polarisation::AnalyticalMinimumAngCorrFactor(a, b, c, A, B, D, Ee, u, v);

    // Python reference
    const double W_python = 0.11045859;

    std::cout << std::fixed << std::setprecision(10);

    std::cout << "C++ minimum    : " << W_min << '\n';
    std::cout << "Python minimum : " << W_python << '\n';
    std::cout << "Difference     : " << std::abs(W_min - W_python) << '\n';

   // ============================================
   // Read custom coefficients from JSON
   // ============================================

   const std::string filename = "test_grid_coefficients.json";
   const std::string transition = "11C";

   const std::string aExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "a"
   );

   const std::string bExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "b"
   );

   const std::string cExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "c"
   );

   const std::string AExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "A"
   );

   const std::string BExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "B"
   );

   const std::string DExpression =
   CRADLE::customcoefficients::GetCustomCoefficientExpression(
       filename, transition, "D"
   );

   // ============================================
   // Test the new GridScanMinimum implementation
   // ============================================

   // ============================================
   // Evaluate all six coefficients using ExprTk
   // ============================================

   auto evaluateCoefficients = [&](double Ee) {

       // Initialize the physical context
       CRADLE::customcoefficients::CustomCoefficientContext ctx;

       ctx.Ee = Ee;

       // Structure containing the evaluated coefficients
       CRADLE::customcoefficients::CorrelationCoefficients coeff;

       // Evaluate all coefficients from JSON expressions
       coeff.a = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           aExpression, ctx
       );

       coeff.b = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           bExpression, ctx
       );

       coeff.c = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           cExpression, ctx
       );

       coeff.A = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           AExpression, ctx
       );

       coeff.B = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           BExpression, ctx
       );

       coeff.D = CRADLE::customcoefficients::EvaluateCustomCoefficient(
           DExpression, ctx
       );

       return coeff;
   };


   // ============================================
   // Check evaluated coefficients at Ee = 2000 keV
   // ============================================

   const double E_test = 2000.0;

   const auto test_coeff = evaluateCoefficients(E_test);

   std::cout << "\n===== ExprTk Coefficients =====\n";

   std::cout << "Ee = " << E_test << " keV\n";

   std::cout << "a = " << test_coeff.a << '\n';
   std::cout << "b = " << test_coeff.b << '\n';
   std::cout << "c = " << test_coeff.c << '\n';
   std::cout << "A = " << test_coeff.A << '\n';
   std::cout << "B = " << test_coeff.B << '\n';
   std::cout << "D = " << test_coeff.D << '\n';


   const auto result =
   CRADLE::polarisation::GridScanMinimum(
       600.0,               // E_min (keV)
       2000.0,              // E_max (keV)
       50,                  // N_E
       100,                 // N_u
       100,                 // N_v
       evaluateCoefficients
   );

   std::cout << "\n===== Validator Test =====\n";

   std::cout << "Minimum W : " << result.minimumValue << '\n';
   std::cout << "Ee (keV)  : " << result.energy << '\n';
   std::cout << "u         : " << result.u << '\n';
   std::cout << "v         : " << result.v << '\n';

   std::cout << "Status    : " << (result.negativeFound ? "NEGATIVE REGION FOUND" : "NO NEGATIVE POINTS FOUND") << '\n';

   // Compare against the Python reference
   const double expected_min = 0.1104585899;
   const double tolerance = 1e-8;

   const bool test_passed =
   std::abs(result.minimumValue - expected_min) < tolerance
   && std::abs(result.energy - 2000.0) < tolerance
   && std::abs(result.u + 1.0) < tolerance
   && std::abs(result.v - 1.0) < tolerance
   && !result.negativeFound;

   std::cout << "Test      : "
   << (test_passed ? "PASS" : "FAIL") << '\n';

   // ============================================
   // Test: Detect negative angular distributions
   // ============================================

   auto invalidCoefficients = [](double Ee) {

       CRADLE::customcoefficients::CorrelationCoefficients coeff;

       // Only the effective A coefficient is nonzero.
       coeff.A = 2.0;

       return coeff;
   };

   const auto invalidResult =
   CRADLE::polarisation::GridScanMinimum(
       600.0,
       2000.0,
       50,
       100,
       100,
       invalidCoefficients
   );

   // Analytical reference
   const double m_e = CRADLE::utilities::EMASSC2;

   const double beta_max = std::sqrt(
       1.0 - (m_e / 2000.0) * (m_e / 2000.0)
   );

   const double expected_invalid_min = 1.0 - 2.0 * beta_max;

   const bool invalid_test_passed =
   invalidResult.negativeFound &&
   std::abs(
       invalidResult.minimumValue - expected_invalid_min
   ) < 1e-8;

   std::cout << "\n===== Negative Distribution Test =====\n";

   std::cout << "Minimum W  : "
   << invalidResult.minimumValue << '\n';

   std::cout << "Expected W : "
   << expected_invalid_min << '\n';

   std::cout << "Status     : "
   << (invalidResult.negativeFound
   ? "NEGATIVE REGION FOUND"
   : "NO NEGATIVE POINTS FOUND")
   << '\n';

   std::cout << "Test       : "
   << (invalid_test_passed ? "PASS" : "FAIL")
   << '\n';

   return (test_passed && invalid_test_passed) ? 0 : 1;

}
