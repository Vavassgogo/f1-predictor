import SwiftUI
import PredictorCore

@main
struct RacePredictorApp: App {
    @State private var store = AppStore()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(store)
                .tint(Palette.accent)
                .task { await store.load() }
        }
    }
}

/// Everything the tabs share: the published models, which series the user
/// follows, and whether model tuning has been unlocked.
@Observable
final class AppStore {
    var summaries: [String: ModelSummary] = [:]
    var models: [String: SeriesModel] = [:]
    var error: String?
    var loading = false

    /// Series the user switched off. New series appear followed by default.
    var hidden: Set<String> {
        didSet { UserDefaults.standard.set(Array(hidden), forKey: "hiddenSeries") }
    }
    /// Model tuning is an extra; it stays locked until the user turns it on.
    var tuningUnlocked: Bool {
        didSet { UserDefaults.standard.set(tuningUnlocked, forKey: "tuningUnlocked") }
    }
    /// Races simulated per prediction on the phone. The published files use 20,000.
    var simulations: Int {
        didSet {
            UserDefaults.standard.set(simulations, forKey: "simulations")
            Task { await refreshCards() }
        }
    }
    static let publishedSimulations = 20_000
    static let simulationChoices = [5_000, 20_000, 50_000, 100_000, 250_000]
    /// Card predictions re-run on the phone when the user picked another simulation count.
    var cardRows: [String: [PredictionRow]] = [:]

    private let client = ModelClient()

    init() {
        hidden = Set(UserDefaults.standard.stringArray(forKey: "hiddenSeries") ?? [])
        tuningUnlocked = UserDefaults.standard.bool(forKey: "tuningUnlocked")
        let saved = UserDefaults.standard.integer(forKey: "simulations")
        simulations = saved > 0 ? saved : Self.publishedSimulations
    }

    /// Entries of the next race, best chance first: the published numbers, or the
    /// phone's own run when the simulation count differs from the published one.
    func ranking(_ id: String) -> [(entry: Entry, pWin: Double)] {
        if let rows = cardRows[id] { return rows.map { ($0.entry, $0.pWin) } }
        let entries = models[id]?.next.classes.first?.entries ?? []
        return entries.sorted { $0.pWin > $1.pWin }.map { ($0, $0.pWin) }
    }

    @MainActor
    func refreshCards() async {
        guard simulations != Self.publishedSimulations else { cardRows = [:]; return }
        let sims = simulations
        var out: [String: [PredictionRow]] = [:]
        for (id, m) in models {
            guard let f = m.next.classes.first else { continue }
            let cal = m.nextRaceCalibration, depth = m.pointsDepth
            out[id] = await Task.detached(priority: .utility) {
                Predictor.predict(f, calibration: cal, pointsDepth: depth, sims: sims)
            }.value
        }
        if sims == simulations { cardRows = out }
    }

    private static let order = ["f1", "f2", "f3", "f1-academy", "indycar", "formula-e", "super-formula",
                                "motogp", "moto2", "moto3", "wec", "imsa", "elms", "alms",
                                "nascar-cup", "nascar-oreilly", "nascar-truck"]

    /// Every series with a published, tested model, in a fixed order.
    var available: [String] {
        summaries.keys.sorted { a, b in
            let ia = Self.order.firstIndex(of: a) ?? Int.max, ib = Self.order.firstIndex(of: b) ?? Int.max
            return ia == ib ? a < b : ia < ib
        }
    }

    var followed: [String] { available.filter { !hidden.contains($0) } }

    func name(_ id: String) -> String { summaries[id]?.name ?? id }

    @MainActor
    func load() async {
        loading = true
        defer { loading = false }
        do {
            summaries = try await client.index().models
            error = nil
        } catch {
            self.error = "Couldn't load the predictions. Check your connection and pull to refresh."
            return
        }
        await withTaskGroup(of: (String, SeriesModel?).self) { group in
            for id in summaries.keys {
                group.addTask { [client] in (id, try? await client.model(id)) }
            }
            for await (id, m) in group {
                if let m { models[id] = m }
            }
        }
        await refreshCards()
    }
}

struct RootView: View {
    var body: some View {
        TabView {
            RacesView()
                .tabItem { Label("Races", systemImage: "flag.checkered") }
            ChampionshipView()
                .tabItem { Label("Championship", systemImage: "trophy") }
            TrackRecordView()
                .tabItem { Label("Track record", systemImage: "chart.bar") }
            SettingsView()
                .tabItem { Label("Settings", systemImage: "gearshape") }
        }
    }
}

struct AboutView: View {
    var body: some View {
        List {
            Section("How it works") {
                Text("Each series has its own model. Every competitor gets a strength from an Elo rating plus recent form, team or constructor form, track history and qualifying pace, with weights fitted to that series' own results. The race is then simulated 20,000 times (you can change the number in Settings); retirements are simulated separately.")
                Text("The championship plays the remaining races of the season the same way, thousands of times, and adds the points to the current standings. Where the rest of the schedule is unknown, or a series runs several classes, the tab shows the points table instead, per class. Series whose source publishes no points are scored with their standard points by finishing position, which leaves out bonus points and penalties.")
                Text("Everything is refitted twice a week. If you unlock model tuning in Settings, you can move the weights yourself and the app re-runs the simulation on your phone.")
            }
            Section("Data") {
                Text("Results come from Jolpica-F1, the motogp.com results API, NASCAR's results feed, Al Kamel Systems timing and Wikipedia season articles (CC BY-SA 4.0).")
                Link("Data pipeline (GitHub)", destination: URL(string: "https://github.com/Vavassgogo/motorsport-data")!)
                Link("Models (GitHub)", destination: URL(string: "https://github.com/Vavassgogo/f1-predictor")!)
            }
            Section {
                Text("An independent project. Not affiliated with, endorsed by or connected to any racing series, governing body or team. Series names are used only to identify the data.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("About")
    }
}
