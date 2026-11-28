import Foundation

/// Deterministic, fast PRNG (xoshiro256**), seeded with SplitMix64 so the same
/// seed gives the same probabilities on every device.
public struct Xoshiro256: RandomNumberGenerator, Sendable {
    private var s: (UInt64, UInt64, UInt64, UInt64)

    public init(seed: UInt64) {
        var x = seed
        func splitmix() -> UInt64 {
            x &+= 0x9E37_79B9_7F4A_7C15
            var z = x
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        s = (splitmix(), splitmix(), splitmix(), splitmix())
    }

    public mutating func next() -> UInt64 {
        let result = ((s.1 &* 5) << 7 | (s.1 &* 5) >> 57) &* 9
        let t = s.1 << 17
        s.2 ^= s.0; s.3 ^= s.1; s.1 ^= s.2; s.0 ^= s.3
        s.2 ^= t
        s.3 = (s.3 << 45) | (s.3 >> 19)
        return result
    }

    /// Uniform in the open interval (0, 1).
    @inline(__always) public mutating func unit() -> Double {
        (Double(next() >> 11) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }
}

public struct SimulationResult: Sendable {
    public let pWin: [Double]
    public let pPodium: [Double]
    public let pPoints: [Double]
    public let pDNF: [Double]
    public let expectedPosition: [Double]
    /// positionMatrix[i][j] = P(entry i classified in position j + 1)
    public let positionMatrix: [[Double]]
    public let sims: Int
}

/// Monte Carlo race simulator, the same model as racepredict/core/simulate.py:
/// finishing order ~ Plackett-Luce over theta / tau, sampled exactly with the
/// Gumbel-max trick; retirements are an independent Bernoulli layer.
public enum Simulator {
    public static func simulate(theta: [Double], pDNF: [Double], tau: Double, pointsDepth: Int = 10,
                                sims: Int = 20_000, seed: UInt64 = 7) -> SimulationResult {
        precondition(theta.count == pDNF.count && tau > 0)
        let n = theta.count
        var rng = Xoshiro256(seed: seed)
        var wins = [Int](repeating: 0, count: n), podium = wins, points = wins, dnf = wins
        var posSum = [Double](repeating: 0, count: n)
        var matrix = [[Int]](repeating: [Int](repeating: 0, count: n), count: n)
        var util = [Double](repeating: 0, count: n)
        var out = [Bool](repeating: false, count: n)
        var order = Array(0..<n)
        let invTau = 1.0 / tau
        for _ in 0..<sims {
            for i in 0..<n {
                let g = -log(-log(rng.unit()))
                out[i] = rng.unit() < min(max(pDNF[i], 0), 0.95)
                util[i] = out[i] ? -1e9 + g * 1e-3 : theta[i] * invTau + g
            }
            order.sort { util[$0] > util[$1] }
            for (rank, i) in order.enumerated() {
                let pos = rank + 1
                posSum[i] += Double(pos)
                if out[i] { dnf[i] += 1; continue }
                matrix[i][rank] += 1
                if pos == 1 { wins[i] += 1 }
                if pos <= 3 { podium[i] += 1 }
                if pos <= pointsDepth { points[i] += 1 }
            }
        }
        let s = Double(sims)
        return SimulationResult(
            pWin: wins.map { Double($0) / s }, pPodium: podium.map { Double($0) / s },
            pPoints: points.map { Double($0) / s }, pDNF: dnf.map { Double($0) / s },
            expectedPosition: posSum.map { $0 / s },
            positionMatrix: matrix.map { $0.map { Double($0) / s } }, sims: sims)
    }

    /// Exact Plackett-Luce win probability without retirements: softmax(theta / tau).
    public static func winProbabilities(theta: [Double], tau: Double) -> [Double] {
        let x = theta.map { $0 / tau }
        let m = x.max() ?? 0
        let e = x.map { exp($0 - m) }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }
}

/// Recompute a class's prediction on the phone with the user's weights and tau.
public struct PredictionRow: Sendable, Identifiable, Hashable {
    public var id: String { entry.entry }
    public let entry: Entry
    public let strength: Double
    public let pWin: Double
    public let pPodium: Double
    public let pPoints: Double
    public let pDNF: Double
    public let expectedPosition: Double
}

public enum Predictor {
    public static func strength(_ e: Entry, weights: [String: Double]) -> Double {
        e.base + weights.reduce(0) { $0 + $1.value * (e.z[$1.key] ?? 0) }
    }

    public static func predict(_ field: ClassField, calibration: Calibration, pointsDepth: Int,
                               dnfScale: Double = 1.0, sims: Int = 20_000) -> [PredictionRow] {
        let theta = field.entries.map { strength($0, weights: calibration.weights) }
        let pdnf = field.entries.map { min($0.pDNF * dnfScale, 0.9) }
        let r = Simulator.simulate(theta: theta, pDNF: pdnf, tau: calibration.tau * field.tauMultiplier,
                                   pointsDepth: pointsDepth, sims: sims)
        return field.entries.indices.map { i in
            PredictionRow(entry: field.entries[i], strength: theta[i], pWin: r.pWin[i], pPodium: r.pPodium[i],
                          pPoints: r.pPoints[i], pDNF: r.pDNF[i], expectedPosition: r.expectedPosition[i])
        }.sorted { $0.pWin > $1.pWin }
    }
}
