import SwiftUI
import PredictorCore

@main
struct RacePredictorApp: App {
    var body: some Scene {
        WindowGroup {
            SeriesListView()
                .preferredColorScheme(.dark)
                .tint(.orange)
        }
    }
}

/// Loads `models/index.json` and lists every series with its headline accuracy.
@Observable
final class SeriesListModel {
    var summaries: [(id: String, summary: ModelSummary)] = []
    var error: String?
    var loading = false
    private let client = ModelClient()

    @MainActor
    func load() async {
        loading = true
        defer { loading = false }
        do {
            let idx = try await client.index()
            summaries = idx.models.map { ($0.key, $0.value) }.sorted { $0.summary.name < $1.summary.name }
            error = nil
        } catch {
            self.error = "Couldn't load the models. Check your connection and pull to refresh."
        }
    }
}

struct SeriesListView: View {
    @State private var model = SeriesListModel()

    var body: some View {
        NavigationStack {
            List {
                if let error = model.error {
                    Text(error).foregroundStyle(.secondary)
                }
                Section {
                    ForEach(model.summaries, id: \.id) { item in
                        NavigationLink(value: item.id) {
                            SeriesRow(summary: item.summary)
                        }
                    }
                } footer: {
                    Text("Skill compares the model's win probabilities with picking at random, on races it wasn't fitted on. 0% means no better than random.")
                }
            }
            .navigationTitle("Race Predictor")
            .navigationDestination(for: String.self) { SeriesView(seriesID: $0) }
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    NavigationLink { AboutView() } label: { Image(systemName: "info.circle") }
                }
            }
            .overlay { if model.loading && model.summaries.isEmpty { ProgressView() } }
            .task { await model.load() }
            .refreshable { await model.load() }
        }
    }
}

struct SeriesRow: View {
    let summary: ModelSummary

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(summary.name).font(.headline)
                if let races = summary.races {
                    Text("Tested on \(races) recent races").font(.caption).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if let skill = summary.skill {
                VStack(alignment: .trailing, spacing: 2) {
                    Text(skill, format: .percent.precision(.fractionLength(0)))
                        .font(.headline.monospacedDigit())
                        .foregroundStyle(skill > 0.15 ? Color.green : skill > 0.05 ? Color.orange : Color.secondary)
                    Text("skill").font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
    }
}

struct AboutView: View {
    var body: some View {
        List {
            Section("How it works") {
                Text("Each series has its own model. Every competitor gets a strength from an Elo rating plus recent form, team or constructor form, track history and qualifying pace, with weights fitted to that series' own results. The race is then simulated 20,000 times; retirements are simulated separately.")
                Text("The weights and the race randomness are refitted twice a week. You can move them yourself under Tune, and the app re-runs the simulation on your phone.")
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
