#include "internal.hpp"

namespace nrmsd_short_align {
namespace kernels {
namespace alignment {
namespace approximate {

void validate_finite(const CoordinateArray& values, const char* name) {
    const Scalar* data = values.data();
    for (py::ssize_t index = 0; index < values.size(); ++index) {
        if (!std::isfinite(data[index])) {
            throw std::invalid_argument(std::string(name) + " contains non-finite values");
        }
    }
}

void symmetric_eigensystem_3x3(
    const std::array<double, 9>& input,
    std::array<double, 3>& eigenvalues,
    std::array<double, 9>& eigenvectors
) {
    std::array<double, 9> matrix = input;
    eigenvectors = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    for (int sweep = 0; sweep < 16; ++sweep) {
        double largest = 0.0;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double apq = matrix[p * 3 + q];
                largest = std::max(largest, std::abs(apq));
                if (apq == 0.0) {
                    continue;
                }
                const double app = matrix[p * 3 + p];
                const double aqq = matrix[q * 3 + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double tangent = std::copysign(
                    1.0 / (std::abs(tau) + std::hypot(1.0, tau)), tau
                );
                const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent);
                const double sine = tangent * cosine;
                for (int k = 0; k < 3; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double akp = matrix[k * 3 + p];
                    const double akq = matrix[k * 3 + q];
                    matrix[k * 3 + p] = cosine * akp - sine * akq;
                    matrix[p * 3 + k] = matrix[k * 3 + p];
                    matrix[k * 3 + q] = sine * akp + cosine * akq;
                    matrix[q * 3 + k] = matrix[k * 3 + q];
                }
                matrix[p * 3 + p] = app - tangent * apq;
                matrix[q * 3 + q] = aqq + tangent * apq;
                matrix[p * 3 + q] = 0.0;
                matrix[q * 3 + p] = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double vkp = eigenvectors[k * 3 + p];
                    const double vkq = eigenvectors[k * 3 + q];
                    eigenvectors[k * 3 + p] = cosine * vkp - sine * vkq;
                    eigenvectors[k * 3 + q] = sine * vkp + cosine * vkq;
                }
            }
        }
        const double scale = std::max({
            std::abs(matrix[0]),
            std::abs(matrix[4]),
            std::abs(matrix[8]),
            1.0,
        });
        if (largest <= 32.0 * std::numeric_limits<double>::epsilon() * scale) {
            break;
        }
    }
    std::array<int, 3> order = {0, 1, 2};
    std::sort(
        order.begin(),
        order.end(),
        [&matrix](int left, int right) {
            return matrix[left * 3 + left] > matrix[right * 3 + right];
        }
    );
    const std::array<double, 9> unsorted_vectors = eigenvectors;
    for (int column = 0; column < 3; ++column) {
        eigenvalues[column] = std::max(
            matrix[order[column] * 3 + order[column]], 0.0
        );
        for (int row = 0; row < 3; ++row) {
            eigenvectors[row * 3 + column] =
                unsorted_vectors[row * 3 + order[column]];
        }
    }
    const double determinant =
        eigenvectors[0] * (eigenvectors[4] * eigenvectors[8]
            - eigenvectors[5] * eigenvectors[7])
        - eigenvectors[1] * (eigenvectors[3] * eigenvectors[8]
            - eigenvectors[5] * eigenvectors[6])
        + eigenvectors[2] * (eigenvectors[3] * eigenvectors[7]
            - eigenvectors[4] * eigenvectors[6]);
    if (determinant < 0.0) {
        for (int row = 0; row < 3; ++row) {
            eigenvectors[row * 3 + 2] *= -1.0;
        }
    }
}

}  // namespace approximate
}  // namespace alignment
}  // namespace kernels
}  // namespace nrmsd_short_align
