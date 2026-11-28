import SwiftUI
import PredictorCore

/// One series: the next-race prediction for each class, recomputed on the phone
/// whenever the user tunes the model.
@Observable
final class SeriesViewModel {
    let seriesID: String
    var model: SeriesModel?
    var error: String?
    var selectedClass: String = ""
    var calibration = Calibration(weights: [:], tau: 1, fitted: false)
    var rows: [PredictionRow] = []
    var computing = false
    /// Races simulated per recompute (Settings → Simulations per race).
    var sims = 20_000
    private var recomputeTask: Task<Void, Never>?

    init(seriesID: String, initial: SeriesModel? = nil) {
        self.seriesID = seriesID
        if let initial { apply(initial) }
    }

    private func apply(_ m: SeriesModel) {
        model = m
        calibration = m.nextRaceCalibration
        if selectedClass.isEmpty || !m.next.classes.contains(where: { $0.name == selectedClass }) {
            selectedClass = m.next.classes.first?.name ?? ""
        }
    }

    @MainActor
    func load() async {
        do {
            apply(try await ModelClient().model(seriesID))
            recompute()
        } catch {
            self.error = "Couldn't load this series. Pull to refresh."
        }
    }

    var field: ClassField? { model?.next.classes.first { $0.name == selectedClass } }

    var isTuned: Bool {
        guard let m = model else { return false }
        let ref = m.nextRaceCalibration
        return abs(ref.tau - calibration.tau) > 1e-6
            || ref.weights.contains { abs((calibration.weights[$0.key] ?? 0) - $0.value) > 1e-6 }
    }

    /// Re-simulate off the main thread; a newer request cancels the previous one.
    @MainActor
    func recompute() {
        guard let m = model, let f = field else { return }
        recomputeTask?.cancel()
        computing = true
        let cal = calibration
        let sims = sims
        recomputeTask = Task {
            let result = await Task.detached(priority: .userInitiated) {
                Predictor.predict(f, calibration: cal, pointsDepth: m.pointsDepth, sims: sims)
            }.value
            if Task.isCancelled { return }
            rows = result
            computing = false
        }
    }

    @MainActor
    func resetTuning() {
        guard let m = model else { return }
        calibration = m.nextRaceCalibration
        recompute()
    }
}

struct SeriesView: View {
    let seriesID: String
    @Environment(AppStore.self) private var store
    @State private var vm: SeriesViewModel
    @State private var showTune = false

    init(seriesID: String, initial: SeriesModel? = nil) {
        self.seriesID = seriesID
        _vm = State(initialValue: SeriesViewModel(seriesID: seriesID, initial: initial))
    }

    var body: some View {
        List {
            if let error = vm.error { Text(error).foregroundStyle(.secondary) }
            if let m = vm.model {
                Section {
                    if m.next.classes.count > 1 {
                        Picker("Class", selection: $vm.selectedClass) {
                            ForEach(m.next.classes) { Text($0.name).tag($0.name) }
                        }
                        .onChange(of: vm.selectedClass) { vm.recompute() }
                    }
                    HeaderRow(pointsDepth: m.pointsDepth)
                    ForEach(vm.rows) { row in EntryRow(row: row) }
                } header: {
                    HStack {
                        Text((m.next.event?.name.replacingOccurrences(of: " Of ", with: " of ") ?? "Next race") + " · before qualifying")
                        Spacer()
                        if vm.computing { ProgressView().controlSize(.mini) }
                    }
                } footer: {
                    Text(footer(m))
                }
                Section {
                    NavigationLink { AccuracyView(model: m) } label: {
                        Label("Track record of this model", systemImage: "chart.xyaxis.line")
                    }
                }
            }
        }
        .navigationTitle(vm.model?.name ?? "")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(Palette.background)
        .toolbar {
            // Tuning is an extra the user unlocks in Settings.
            if store.tuningUnlocked {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showTune = true } label: {
                        Label("Tune", systemImage: vm.isTuned ? "slider.horizontal.below.square.filled.and.square" : "slider.horizontal.3")
                    }
                    .disabled(vm.model == nil)
                }
            }
        }
        .sheet(isPresented: $showTune) { TuneView(vm: vm).presentationDetents([.medium, .large]) }
        .task {
            vm.sims = store.simulations
            if vm.model == nil { await vm.load() } else { vm.recompute() }
        }
        .onChange(of: store.simulations) {
            vm.sims = store.simulations
            vm.recompute()
        }
        .refreshable { await vm.load() }
        .overlay { if vm.model == nil && vm.error == nil { ProgressView() } }
    }

    private func footer(_ m: SeriesModel) -> String {
        var s = "The field is the one from the most recent race. \(vm.sims.formatted()) simulated races"
        if let d = m.next.event?.day { s = "Race on \(d.formatted(date: .abbreviated, time: .omitted)). " + s }
        if vm.isTuned { s += " with your tuned settings" }
        s += ". Updated \(m.generatedUTC.prefix(10))."
        return s
    }
}

struct HeaderRow: View {
    let pointsDepth: Int
    var body: some View {
        HStack {
            Text("Competitor").frame(maxWidth: .infinity, alignment: .leading)
            Text("Win").frame(width: 48, alignment: .trailing)
            Text("Podium").frame(width: 56, alignment: .trailing)
            Text("Top \(pointsDepth)").frame(width: 52, alignment: .trailing)
        }
        .font(.caption.weight(.semibold))
        .foregroundStyle(.secondary)
    }
}

struct EntryRow: View {
    let row: PredictionRow
    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 1) {
                Text(row.entry.name).font(.subheadline.weight(.semibold)).lineLimit(2)
                Text("#\(row.entry.number) · \(row.entry.team)").font(.caption2).foregroundStyle(.secondary).lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            pct(row.pWin).frame(width: 48, alignment: .trailing).fontWeight(.bold)
            pct(row.pPodium).frame(width: 56, alignment: .trailing)
            pct(row.pPoints).frame(width: 52, alignment: .trailing)
        }
        .font(.subheadline.monospacedDigit())
        .accessibilityElement(children: .combine)
    }

    private func pct(_ p: Double) -> some View {
        Text(p < 0.005 ? "<1%" : p.formatted(.percent.precision(.fractionLength(0))))
            .foregroundStyle(p >= 0.2 ? Palette.accent : .primary)
    }
}

/// Sliders for every fitted weight and the race randomness (tau), within the
/// bounds the calibration was allowed to use.
struct TuneView: View {
    @Bindable var vm: SeriesViewModel
    @Environment(\.dismiss) private var dismiss

    private static let labels = [
        "grid": "Qualifying pace", "form": "Recent form", "team": "Team form",
        "constructor": "Manufacturer / constructor", "track": "Track history", "dev": "In-season development",
    ]

    var body: some View {
        NavigationStack {
            Form {
                if let m = vm.model {
                    Section {
                        ForEach(m.featureOrder, id: \.self) { key in
                            let b = m.bounds[key] ?? [0, 1]
                            VStack(alignment: .leading) {
                                HStack {
                                    Text(Self.labels[key] ?? key.capitalized)
                                    Spacer()
                                    Text((vm.calibration.weights[key] ?? 0).formatted(.number.precision(.fractionLength(2))))
                                        .monospacedDigit().foregroundStyle(.secondary)
                                }
                                Slider(value: binding(key), in: b[0]...max(b[1], b[0] + 0.01), step: 0.05,
                                       onEditingChanged: { editing in if !editing { vm.recompute() } })
                            }
                        }
                    } header: {
                        Text("Weights")
                    } footer: {
                        Text("How much each factor adds to a competitor's strength, per standard deviation. Fitted values are the starting point.")
                    }
                    Section {
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Race randomness")
                                Spacer()
                                Text(vm.calibration.tau.formatted(.number.precision(.fractionLength(2))))
                                    .monospacedDigit().foregroundStyle(.secondary)
                            }
                            Slider(value: $vm.calibration.tau, in: 0.5...4.5, step: 0.05,
                                   onEditingChanged: { editing in if !editing { vm.recompute() } })
                        }
                    } footer: {
                        Text("Higher spreads the chances across the field; lower favours the strongest. Fitted: \(m.nextRaceCalibration.tau.formatted(.number.precision(.fractionLength(2)))).")
                    }
                    Section {
                        Button("Reset to fitted values", role: .destructive) { vm.resetTuning() }
                            .disabled(!vm.isTuned)
                    }
                }
            }
            .navigationTitle("Tune the model")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private func binding(_ key: String) -> Binding<Double> {
        Binding(get: { vm.calibration.weights[key] ?? 0 },
                set: { vm.calibration.weights[key] = $0 })
    }
}
