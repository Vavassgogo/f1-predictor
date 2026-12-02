import SwiftUI
import PredictorCore

/// Home: the next race of every followed series, with the predicted winner up front.
struct RacesView: View {
    @Environment(AppStore.self) private var store

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 10) {
                    if let error = store.error {
                        Text(error).foregroundStyle(Palette.secondaryText).padding()
                    }
                    ForEach(sortedFollowed, id: \.self) { id in
                        if let m = store.models[id] {
                            NavigationLink(value: id) { RaceCard(seriesID: id, seriesName: store.name(id), model: m, ranked: store.ranking(id)) }
                                .buttonStyle(.plain)
                        }
                    }
                    if !store.loading && store.followed.isEmpty && store.error == nil {
                        Text("You aren't following any series. Pick some in Settings.")
                            .foregroundStyle(Palette.secondaryText).padding()
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 16)
            }
            .background(Palette.background)
            .navigationTitle("Races")
            .navigationDestination(for: String.self) { id in
                SeriesView(seriesID: id, initial: store.models[id])
            }
            .overlay { if store.loading && store.models.isEmpty { ProgressView() } }
            .refreshable { await store.load() }
        }
    }

    /// Soonest race first; series without a published date go last.
    private var sortedFollowed: [String] {
        store.followed.sorted { a, b in
            let da = store.models[a]?.next.event?.date ?? "9999", db = store.models[b]?.next.event?.date ?? "9999"
            return da == db ? (store.followed.firstIndex(of: a) ?? 0) < (store.followed.firstIndex(of: b) ?? 0) : da < db
        }
    }
}

struct RaceCard: View {
    let seriesID: String
    let seriesName: String
    let model: SeriesModel
    let ranked: [(entry: Entry, pWin: Double)]

    private var field: ClassField? { model.next.classes.first }

    var body: some View {
        Card {
            HStack(alignment: .firstTextBaseline) {
                SeriesLabel(id: seriesID, name: seriesName)
                Spacer()
                Text(dateText).font(.caption).foregroundStyle(Palette.secondaryText)
            }
            Text(eventText).font(.headline).padding(.top, 2)
            if let top = ranked.first {
                let fav = top.entry
                HStack(spacing: 12) {
                    NumberBadge(number: fav.number, size: 52)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(fav.name).font(.title3.weight(.bold)).lineLimit(1).minimumScaleFactor(0.8)
                        Text(fav.team).font(.caption).foregroundStyle(Palette.secondaryText).lineLimit(1)
                    }
                    Spacer(minLength: 4)
                    VStack(alignment: .trailing, spacing: 0) {
                        Text(top.pWin.percentText).font(.title2.weight(.bold)).monospacedDigit()
                        Text("to win").font(.caption2).foregroundStyle(Palette.secondaryText)
                    }
                }
                .padding(.top, 10)
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Predicted winner: number \(fav.number), \(fav.name), \(top.pWin.percentText) to win")
                HStack(spacing: 14) {
                    ForEach(ranked.dropFirst().prefix(2), id: \.entry.id) { r in
                        HStack(spacing: 6) {
                            Text("#\(r.entry.number)").font(.caption.weight(.semibold)).foregroundStyle(Palette.secondaryText)
                            Text(r.entry.name.split(separator: " ").last.map(String.init) ?? r.entry.name).font(.caption.weight(.medium)).lineLimit(1)
                            Text(r.pWin.percentText).font(.caption).monospacedDigit().foregroundStyle(Palette.secondaryText)
                        }
                    }
                    Spacer()
                    if let f = field, model.next.classes.count > 1 {
                        Text(f.name).font(.caption2).foregroundStyle(Palette.secondaryText)
                    }
                }
                .padding(.top, 10)
            }
        }
    }

    /// No race left this season: the standings say so, or the projection has nothing left to run.
    private var seasonOver: Bool {
        guard model.next.event == nil else { return false }
        if let t = model.standings, t.error == nil { return t.isFinal }
        return model.championship?.isUsable == true && (model.championship?.remaining ?? []).isEmpty
    }

    private var eventText: String {
        guard let ev = model.next.event else {
            return seasonOver ? "Season over · early look at next season" : "Next race · schedule not published"
        }
        return ev.name.replacingOccurrences(of: " Of ", with: " of ")
    }

    private var dateText: String {
        guard let day = model.next.event?.day else { return seasonOver ? "Next season" : "Date to come" }
        return day.formatted(.dateTime.weekday(.abbreviated).day().month(.abbreviated))
    }
}
