import SwiftUI
import PredictorCore

/// Who takes the title: current points plus the rest of the season, simulated.
struct ChampionshipView: View {
    @Environment(AppStore.self) private var store
    @State private var selected: String?
    @State private var teams = false

    private var withTitle: [String] {
        store.followed.filter { store.models[$0]?.championship?.isUsable == true }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 10) {
                    if withTitle.isEmpty {
                        Text(store.loading ? "Loading…" : "None of the series you follow has a championship projection yet. It needs the series' points system and its remaining schedule.")
                            .foregroundStyle(Palette.secondaryText).padding()
                    } else {
                        seriesChips
                        Picker("Table", selection: $teams) {
                            Text("Drivers").tag(false)
                            Text("Teams").tag(true)
                        }
                        .pickerStyle(.segmented)
                        if let id = current, let m = store.models[id], let c = m.championship {
                            content(c)
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 16)
            }
            .background(Palette.background)
            .navigationTitle("Championship")
            .refreshable { await store.load() }
        }
    }

    private var current: String? {
        if let s = selected, withTitle.contains(s) { return s }
        return withTitle.first
    }

    private var seriesChips: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(withTitle, id: \.self) { id in
                    let on = id == current
                    Button { selected = id } label: {
                        Text(store.name(id))
                            .font(.subheadline.weight(on ? .semibold : .medium))
                            .padding(.horizontal, 12).frame(minHeight: 34)
                            .foregroundStyle(on ? SeriesColor.color(id) : Palette.secondaryText)
                            .background(on ? SeriesColor.color(id).opacity(0.14) : Color.clear, in: Capsule())
                            .overlay(Capsule().strokeBorder(on ? SeriesColor.color(id) : Palette.line, lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(on ? .isSelected : [])
                }
            }
        }
    }

    @ViewBuilder
    private func content(_ c: Championship) -> some View {
        let decided = teams ? c.teamsDecided : c.driversDecided
        let left = c.remaining?.count ?? 0
        Card {
            if teams, let t = c.teams?.first {
                headline(decided: decided, name: t.team, number: nil, p: t.pChampion)
            } else if let d = c.drivers?.first {
                headline(decided: decided, name: d.name, number: d.number, p: d.pChampion)
            }
            Text(left == 0 ? "No races left this season." : "\(left) \(left == 1 ? "race" : "races") left, sprints included, simulated \((c.sims ?? 0).formatted()) times.")
                .font(.caption).foregroundStyle(Palette.secondaryText).padding(.top, 8)
        }
        SectionLabel(text: "Title chances")
        Card {
            if teams {
                ForEach(Array((c.teams ?? []).prefix(10).enumerated()), id: \.element.id) { i, t in
                    row(rank: i + 1, number: nil, name: t.team, sub: nil, points: t.pointsNow, p: t.pChampion, first: i == 0)
                }
            } else {
                ForEach(Array((c.drivers ?? []).prefix(10).enumerated()), id: \.element.id) { i, d in
                    row(rank: i + 1, number: d.number, name: d.name, sub: d.team, points: d.pointsNow, p: d.pChampion, first: i == 0)
                }
            }
        }
        Text("Ordered by expected final points. Chances under 1% are shown as <1%.")
            .font(.caption).foregroundStyle(Palette.secondaryText)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 4)
    }

    private func headline(decided: Bool, name: String, number: String?, p: Double) -> some View {
        HStack(spacing: 12) {
            if let number { NumberBadge(number: number, size: 52) }
            VStack(alignment: .leading, spacing: 2) {
                Text(decided ? "CHAMPION" : "FAVOURITE")
                    .font(.caption.weight(.semibold)).tracking(0.5).foregroundStyle(Palette.secondaryText)
                Text(name).font(.title3.weight(.bold)).lineLimit(1).minimumScaleFactor(0.8)
            }
            Spacer()
            if !decided {
                VStack(alignment: .trailing, spacing: 0) {
                    Text(p.percentText).font(.title2.weight(.bold)).monospacedDigit()
                    Text("title chance").font(.caption2).foregroundStyle(Palette.secondaryText)
                }
            } else {
                Image(systemName: "checkmark.seal.fill").font(.title2).foregroundStyle(Palette.positive)
                    .accessibilityLabel("Title decided")
            }
        }
    }

    private func row(rank: Int, number: String?, name: String, sub: String?, points: Double, p: Double, first: Bool) -> some View {
        VStack(spacing: 0) {
            if !first { Divider().overlay(Palette.line) }
            HStack(spacing: 10) {
                Text("\(rank)").font(.subheadline.weight(.semibold)).monospacedDigit()
                    .foregroundStyle(Palette.secondaryText).frame(width: 20, alignment: .leading)
                if let number { NumberBadge(number: number, size: 32) }
                VStack(alignment: .leading, spacing: 1) {
                    Text(name).font(.subheadline.weight(.semibold)).lineLimit(1)
                    Text("\(Int(points.rounded())) pts" + (sub.map { " · \($0)" } ?? ""))
                        .font(.caption).foregroundStyle(Palette.secondaryText).lineLimit(1)
                }
                Spacer(minLength: 6)
                VStack(alignment: .trailing, spacing: 4) {
                    Text(p.percentText).font(.subheadline.weight(.bold)).monospacedDigit()
                    ProportionBar(value: p, height: 4).frame(width: 56)
                }
            }
            .padding(.vertical, 8)
            .accessibilityElement(children: .combine)
        }
    }
}
