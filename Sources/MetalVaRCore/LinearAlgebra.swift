import Foundation

func scaleMean(_ meanDaily: [Double], horizonDays: Int) -> [Double] {
    let factor = Double(horizonDays)
    return meanDaily.map { $0 * factor }
}

func scaleCovariance(_ covarianceDaily: [[Double]], horizonDays: Int) -> [[Double]] {
    let factor = Double(horizonDays)
    return covarianceDaily.map { row in
        row.map { $0 * factor }
    }
}

func choleskyLower(_ matrix: [[Double]]) throws -> [[Double]] {
    let n = matrix.count
    var lower = Array(repeating: Array(repeating: 0.0, count: n), count: n)

    for i in 0..<n {
        for j in 0...i {
            var sum = matrix[i][j]
            if j > 0 {
                for k in 0..<j {
                    sum -= lower[i][k] * lower[j][k]
                }
            }

            if i == j {
                if sum <= 0.0 || !sum.isFinite {
                    throw VaRError.invalidConfig("market.daily_covariance must be symmetric positive definite")
                }
                lower[i][j] = sqrt(sum)
            } else {
                let pivot = lower[j][j]
                if pivot == 0.0 {
                    throw VaRError.invalidConfig("market.daily_covariance Cholesky decomposition failed at diagonal \(j)")
                }
                lower[i][j] = sum / pivot
            }
        }
    }

    return lower
}

func flattenLowerTriangularToFloat(_ lower: [[Double]]) -> [Float] {
    let n = lower.count
    var flattened = Array(repeating: Float(0), count: n * n)

    for i in 0..<n {
        for j in 0...i {
            flattened[i * n + j] = Float(lower[i][j])
        }
    }

    return flattened
}
