// 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
#pragma once

// Residual coefficient used only when producing quantized records.
enum class CoefficientMethod { Unit, Norm, LeastSquares };

namespace quantization {
inline constexpr int RotationStride = 132;
}
