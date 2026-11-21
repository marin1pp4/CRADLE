#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iomanip>

// Reproduce the original CRADLE++ sampling algorithm.
double RandomFromDistribution(
    std::vector<std::vector<double>>& pd)
{
    double begin = pd[0][0];
    double end = pd[pd.size()-1][0];
    double max = 0.0;

    for (std::size_t i = 0; i < pd.size(); i++) {
        if (pd[i][1] > max) {
            max = pd[i][1];
        }
    }

    double r = 0.0;
    double q = 0.0;

    do {
        r = rand() / static_cast<double>(RAND_MAX);
        q = rand() / static_cast<double>(RAND_MAX) * max;

        // Guard against out-of-bounds indexing.
        std::size_t index =
            static_cast<std::size_t>(r * pd.size());

        if (index >= pd.size()) {
            index = pd.size() - 1;
        }

        if (q <= pd[index][1]) {
            break;
        }

    } while (true);

    return r * (end - begin) + begin;
}

int main()
{
    std::srand(2026);

    const double a = -1.0 / 3.0;
    const double beta = 0.9;

    const int nGrid = 1800;
    const int nEvents = 1000000;

    std::vector<std::vector<double>> distribution;

    for (int i = 0; i <= nGrid; ++i) {
        double x = -1.0 + 2.0 * i / nGrid;
        double weight = 1.0 + a * beta * x;

        distribution.push_back({x, weight});
    }

    double sumX = 0.0;
    double sumX2 = 0.0;

    for (int i = 0; i < nEvents; ++i) {
        double x = RandomFromDistribution(distribution);

        sumX += x;
        sumX2 += x*x;
    }

    double meanX = sumX / nEvents;
    double meanX2 = sumX2 / nEvents;

    double reconstructedA = 3.0 * meanX / beta;

    double varianceX = meanX2 - meanX*meanX;
    double sigmaA =
        (3.0 / beta) * std::sqrt(varianceX / nEvents);

    std::cout << std::setprecision(12);

    std::cout << "Input a         = " << a << "\n";
    std::cout << "Mean cos(theta) = " << meanX << "\n";
    std::cout << "Expected mean   = " << a * beta / 3.0 << "\n";
    std::cout << "Reconstructed a = " << reconstructedA << "\n";
    std::cout << "Statistical err = " << sigmaA << "\n";

    return 0;
}
