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
    public let nextEvent: String?
    public let championship: Bool?

    enum CodingKeys: String, CodingKey {
        case name, skill, top1, races, fitted, championship
        case generatedUTC = "generated_utc"
        case nextEvent = "next_event"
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
    public let championship: Championship?
    /// Points tables for every series, per class; present even where no projection is possible.
    public let standings: Standings?

    enum CodingKeys: String, CodingKey {
        case model, name, seasons, weights, bounds, tau, calibration, accuracy, notes, next, championship, standings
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

    /// The favourite for the next race (first class), as published.
    public var favourite: Entry? { next.classes.first?.entries.max { $0.pWin < $1.pWin } }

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

extension Accuracy {
    /// Races where the model's favourite won, out of `races`.
    public var winnersCalled: Int { Int((top1 * Double(races)).rounded()) }
    /// What picking an entrant at random would have scored over the same races.
    public var winnersByChance: Double { top1Uniform * Double(races) }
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
    /// The next scheduled event, when the series publishes its schedule.
    public let event: UpcomingEvent?

    enum CodingKeys: String, CodingKey {
        case classes, event
        case sessionType = "session_type"
    }
}

public struct UpcomingEvent: Codable, Sendable, Hashable {
    public let round: Int?
    public let name: String
    /// ISO date (yyyy-MM-dd) of the main race.
    public let date: String
    public let circuit: String?
    public let country: String?
    public let sessions: [String]?

    public var day: Date? {
        let f = DateFormatter()
        f.calendar = Calendar(identifier: .gregorian)
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyy-MM-dd"
        return f.date(from: date)
    }
}

/// Season projection: points so far plus the remaining sessions, simulated.
/// Every field is optional because a failed projection is published as {"error": ...}.
public struct Championship: Codable, Sendable {
    public let season: Int?
    public let remaining: [String]?
    public let sims: Int?
    public let drivers: [ChampionshipDriver]?
    public let teams: [ChampionshipTeam]?
    public let error: String?
    /// The remaining races come from last season's count, not a published schedule.
    public let remainingEstimated: Bool?
    public let pointsNote: String?

    enum CodingKeys: String, CodingKey {
        case season, remaining, sims, drivers, teams, error
        case remainingEstimated = "remaining_estimated"
        case pointsNote = "points_note"
    }

    public var isUsable: Bool { error == nil && !(drivers ?? []).isEmpty }
    /// No sessions left, or the title can no longer change hands in any simulation.
    public var driversDecided: Bool {
        drivers?.first?.securedPosition == 1 || (drivers?.first?.pChampion ?? 0) > 0.9995
    }
    public var teamsDecided: Bool {
        teams?.first?.securedPosition == 1 || (teams?.first?.pChampion ?? 0) > 0.9995
    }
}

/// `standings` in models/{series}.json (racepredict/championship.py: table_standings).
public struct Standings: Codable, Sendable {
    public let season: Int?
    public let status: String?
    public let classes: [StandingsClass]?
    public let teamsLabel: String?
    public let racesRun: Int?
    public let afterRound: Int?
    public let lastRace: String?
    public let pointsNote: String?
    public let note: String?
    public let error: String?

    enum CodingKeys: String, CodingKey {
        case season, status, classes, note, error
        case teamsLabel = "teams_label"
        case racesRun = "races_run"
        case afterRound = "after_round"
        case lastRace = "last_race"
        case pointsNote = "points_note"
    }

    public var isFinal: Bool { status == "final" }
    public var isUsable: Bool { error == nil && (classes ?? []).contains { !$0.drivers.isEmpty } }
    public var usableClasses: [StandingsClass] { (classes ?? []).filter { !$0.drivers.isEmpty } }
}

public struct StandingsClass: Codable, Sendable, Identifiable {
    public var id: String { name ?? "" }
    public let name: String?
    public let drivers: [StandingsDriver]
    public let teams: [StandingsTeam]

    enum CodingKeys: String, CodingKey {
        case name = "class"
        case drivers, teams
    }
}

public struct StandingsDriver: Codable, Sendable, Identifiable, Hashable {
    public let id: String
    public let name: String
    public let number: String
    public let team: String
    public let points: Double
    public let wins: Int
    public let podiums: Int?
    public let starts: Int?
}

public struct StandingsTeam: Codable, Sendable, Identifiable, Hashable {
    public var id: String { team }
    public let team: String
    public let points: Double
    public let wins: Int
}

public struct ChampionshipDriver: Codable, Sendable, Identifiable, Hashable {
    public let id: String
    public let name: String
    public let number: String
    public let team: String
    public let pointsNow: Double
    public let pChampion: Double
    public let pTop3: Double
    public let pPosition: [Double]
    public let expectedPoints: Double
    /// Final place, when no result in the remaining races can change it.
    public let securedPosition: Int?

    enum CodingKeys: String, CodingKey {
        case id, name, number, team
        case pointsNow = "points_now"
        case pChampion = "p_champion"
        case pTop3 = "p_top3"
        case pPosition = "p_position"
        case expectedPoints = "expected_points"
        case securedPosition = "secured_position"
    }
}

public struct ChampionshipTeam: Codable, Sendable, Identifiable, Hashable {
    public var id: String { team }
    public let team: String
    public let pointsNow: Double
    public let pChampion: Double
    public let pPosition: [Double]
    public let expectedPoints: Double
    public let securedPosition: Int?

    enum CodingKeys: String, CodingKey {
        case team
        case pointsNow = "points_now"
        case pChampion = "p_champion"
        case pPosition = "p_position"
        case expectedPoints = "expected_points"
        case securedPosition = "secured_position"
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
