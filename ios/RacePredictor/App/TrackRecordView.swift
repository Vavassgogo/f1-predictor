import SwiftUI
import PredictorCore

/// How often the model's favourite actually won, on races it was not fitted on.
/// Simple shows counts; Detailed adds percentages, chance and the score.
struct TrackRecordView: View {
    @Environment(AppStore.self) private var store
    @AppStorage("trackRecordDetailed") private var detailed = false

    /// Followed series with a backtest, best record first.
    private var tested: [Tested] {
        store.followed.compactMap { id in
            guard let m = store.models[id], let a = m.headlineAccuracy, a.races > 0 else { return nil }
            return Tested(id: id, model: m, acc: a)
        }
        .sorted { $0.acc.top1 > $1.acc.top1 }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 10) {
                    Picker("View", selection: $detailed) {
                        Text("Simple").tag(false)
                        Text("Detailed").tag(true)
                    }
                    .pickerStyle(.segmented)
                    if tested.isEmpty {
                        Text(store.loading ? "Loading…" : "No tested series to show yet.")
                            .foregroundStyle(Palette.secondaryText).padding()
                    } else if detailed {
                        detailedView
                    } else {
                        simpleView
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 16)
            }
            .background(Palette.background)
            .navigationTitle("Track record")
            .refreshable { await store.load() }
        }
    }

    // MARK: Simple

    @ViewBuilder
    private var simpleView: some View {
        // The hero follows the user's own first series rather than the best score.
        if let hero = store.followed.lazy.compactMap({ id in tested.first { $0.id == id } }).first {
            Card {
                HStack(spacing: 6) {
                    SeriesLabel(id: hero.id, name: store.name(hero.id))
                    Text("· LAST \(hero.acc.races) RACES")
                        .font(.caption.weight(.semibold)).tracking(0.5).foregroundStyle(Palette.secondaryText)
                }
                Text("\(hero.acc.winnersCalled) of \(hero.acc.races)")
                    .font(.system(size: 44, weight: .bold, design: .rounded)).monospacedDigit().padding(.top, 6)
                Text("Our favourite won \(hero.acc.winnersCalled) of the last \(hero.acc.races) races.")
                    .font(.subheadline).padding(.top, 2)
                Dots(hit: hero.acc.winnersCalled, total: hero.acc.races).padding(.top, 10)
            }
        }
        SectionLabel(text: "Winners called, by series")
        Card {
            ForEach(Array(tested.enumerated()), id: \.element.id) { i, t in
                VStack(spacing: 0) {
                    if i > 0 { Divider().overlay(Palette.line) }
                    HStack(spacing: 12) {
                        Text(store.name(t.id)).font(.subheadline.weight(.semibold))
                            .foregroundStyle(SeriesColor.color(t.id))
                            .frame(width: 104, alignment: .leading).lineLimit(1).minimumScaleFactor(0.8)
                        ProportionBar(value: t.acc.top1)
                        Text("**\(t.acc.winnersCalled)** of \(t.acc.races)")
                            .font(.footnote).monospacedDigit().foregroundStyle(Palette.secondaryText)
                            .frame(width: 64, alignment: .trailing)
                    }
                    .padding(.vertical, 12)
                    .accessibilityElement(children: .combine)
                }
            }
        }
        Text("Counted on recent races the model had not seen, using the favourite before qualifying, as the Races tab shows it.")
            .font(.caption).foregroundStyle(Palette.secondaryText)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 4)
    }

    // MARK: Detailed

    @ViewBuilder
    private var detailedView: some View {
        SectionLabel(text: "Winners called")
        Card {
            HStack(spacing: 6) {
                Text("SERIES").frame(maxWidth: .infinity, alignment: .leading)
                Text("BEFORE\nQUALI").frame(width: 52, alignment: .trailing)
                Text("AFTER\nQUALI").frame(width: 52, alignment: .trailing)
                Text("CHANCE").frame(width: 52, alignment: .trailing)
                Text("SCORE").frame(width: 44, alignment: .trailing)
            }
            .font(.system(size: 10, weight: .semibold)).foregroundStyle(Palette.secondaryText)
            .multilineTextAlignment(.trailing)
            .padding(.bottom, 6)
            ForEach(tested, id: \.id) { t in
                NavigationLink { AccuracyView(model: t.model) } label: {
                    VStack(spacing: 0) {
                        Divider().overlay(Palette.line)
                        HStack(spacing: 6) {
                            Text(store.name(t.id)).font(.footnote.weight(.semibold)).lineLimit(1)
                                .foregroundStyle(SeriesColor.color(t.id))
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Text(t.model.accuracyBeforeQualifying.map { $0.top1.percentText } ?? (t.model.accuracy?.top1.percentText ?? "–"))
                                .frame(width: 52, alignment: .trailing)
                            Text(t.model.accuracyBeforeQualifying == nil ? "–" : (t.model.accuracy?.top1.percentText ?? "–"))
                                .frame(width: 52, alignment: .trailing)
                            Text(t.acc.top1Uniform.percentText).foregroundStyle(Palette.secondaryText)
                                .frame(width: 52, alignment: .trailing)
                            Text("\(Int((max(t.acc.skill, 0) * 100).rounded()))").fontWeight(.bold)
                                .frame(width: 44, alignment: .trailing)
                        }
                        .font(.footnote).monospacedDigit()
                        .padding(.vertical, 11)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        Text("Percentages: how often the favourite won. Chance: picking an entrant at random. Score: 0 is no better than chance, 100 is perfect. Series without a published grid have one column. Tap a series for its chart.")
            .font(.caption).foregroundStyle(Palette.secondaryText)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 4)
    }
}

struct Tested: Identifiable {
    let id: String
    let model: SeriesModel
    let acc: Accuracy
}

/// One dot per race; filled where the favourite won. Falls back to a bar for long runs.
struct Dots: View {
    let hit: Int
    let total: Int

    var body: some View {
        Group {
            if total <= 20 {
                HStack(spacing: 5) {
                    ForEach(0..<total, id: \.self) { i in
                        Circle().fill(i < hit ? Palette.accent : Palette.barTrack).frame(width: 14, height: 14)
                    }
                }
            } else {
                ProportionBar(value: Double(hit) / Double(max(total, 1)), height: 10)
            }
        }
        .accessibilityElement()
        .accessibilityLabel("\(hit) of \(total) races called")
    }
}
