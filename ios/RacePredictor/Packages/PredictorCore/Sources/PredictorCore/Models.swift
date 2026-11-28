import Foundation

/// `models/index.json`: one summary line per series.
public struct ModelIndex: Codable, Sendable {
    public let models: [String: ModelSummary]
}

public struct ModelSummary: Codable, Sendable, Hashable {
    public let name: String
    public let skill: Double?
    public let top1: Double?
    public let races: Int?
    public let fitted: Bool
    public let generatedUTC: String

    enum CodingKeys: String, CodingKey {
        case name, skill, top1, races, fitted
        case generatedUTC = "generated_utc"
    }
}

/// `models/{series}.json`, written by `python -m racepredict` (racepredict/model.py: run_series).
public struct SeriesModel: Codable, Sendable {
    public let model: String
    public let name: String
    public let generatedUTC: String
    public let seasons: [Int]
    public let racesInHistory: Int
    public let weights: [String: Double]
    public let defaultWeights: [String: Double]
    public let bounds: [String: [Double]]
    public let tau: Double
    public let beforeQualifying: Calibration?
    public let sessionTau: [String: Double]
    public let sessionDNF: [String: Double]
    public let calibration: CalibrationInfo
    public let accuracy: Accuracy?
    public let accuracyBeforeQualifying: Accuracy?
    public let accuracyNote: String?
    public let pointsDepth: Int
    public let notes: String?
    public let next: NextRace

    enum CodingKeys: String, CodingKey {
        case model, name, seasons, weights, bounds, tau, calibration, accuracy, notes, next
        case generatedUTC = "generated_utc"
        case racesInHistory = "races_in_history"
        case defaultWeights = "default_weights"
        case beforeQualifying = "before_qualifying"
        case sessionTau = "session_tau"
        case sessionDNF = "session_dnf"
        case accuracyBeforeQualifying = "accuracy_before_qualifying"
        case accuracyNote = "accuracy_note"
        case pointsDepth = "points_depth"
    }

    /// The published next-race inputs were fitted without the grid (it isn't known
    /// before qualifying), so the matching weights are the before-qualifying ones.
    public var nextRaceCalibration: Calibration {
        beforeQualifying ?? Calibration(weights: weights, tau: tau, fitted: calibration.fitted)
    }

    /// Accuracy that matches what the app shows by default (before qualifying).
    public var headlineAccuracy: Accuracy? { accuracyBeforeQualifying ?? accuracy }

    /// Feature names in a stable display order.
    public var featureOrder: [String] {
        let preferred = ["grid", "form", "team", "constructor", "track", "dev"]
        return preferred.filter { weights[$0] != nil } + weights.keys.filter { !preferred.contains($0) }.sorted()
    }
}

public struct Calibration: Codable, Sendable {
    public var weights: [String: Double]
    public var tau: Double
    public var fitted: Bool

    public init(weights: [String: Double], tau: Double, fitted: Bool) {
        self.weights = weights
        self.tau = tau
        self.fitted = fitted
    }
}

public struct CalibrationInfo: Codable, Sendable {
    public let fitted: Bool
    public let reason: String
    public let samples: Int
}

public struct Accuracy: Codable, Sendable {
    public let races: Int
    public let brier: Double
    public let brierUniform: Double
    public let skill: Double
    public let logloss: Double
    public let loglossUniform: Double
    public let top1: Double
    public let top1Uniform: Double
    public let reliability: [ReliabilityBin]

    enum CodingKeys: String, CodingKey {
        case races, brier, skill, logloss, top1, reliability
        case brierUniform = "brier_uniform"
        case loglossUniform = "logloss_uniform"
        case top1Uniform = "top1_uniform"
    }
}

public struct ReliabilityBin: Codable, Sendable, Hashable {
    public let meanPred: Double
    public let obsFreq: Double
    public let count: Int

    enum CodingKeys: String, CodingKey {
        case count
        case meanPred = "mean_pred"
        case obsFreq = "obs_freq"
    }
}

public struct NextRace: Codable, Sendable {
    public let sessionType: String
    public let classes: [ClassField]

    enum CodingKeys: String, CodingKey {
        case classes
        case sessionType = "session_type"
    }
}

public struct ClassField: Codable, Sendable, Identifiable {
    public var id: String { name }
    public let name: String
    public let tauMultiplier: Double
    public let entries: [Entry]

    enum CodingKeys: String, CodingKey {
        case entries
        case name = "class"
        case tauMultiplier = "tau_multiplier"
    }
}

public struct Entry: Codable, Sendable, Identifiable, Hashable {
    public var id: String { entry }
    public let entry: String
    public let number: String
    public let name: String
    public let team: String
    public let constructor: String
    /// Elo strength in logit units (mean-centred over the series).
    public let base: Double
    /// Feature z-scores; strength = base + sum(weight * z).
    public let z: [String: Double]
    public let pDNF: Double
    public let pWin: Double
    public let pPodium: Double
    public let pPoints: Double
    public let expPosition: Double

    enum CodingKeys: String, CodingKey {
        case entry, number, name, team, constructor, base, z
        case pDNF = "p_dnf"
        case pWin = "p_win"
        case pPodium = "p_podium"
        case pPoints = "p_points"
        case expPosition = "exp_position"
    }
}
