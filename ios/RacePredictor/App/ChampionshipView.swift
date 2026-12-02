import SwiftUI
import PredictorCore

/// Who takes the title: current points plus the rest of the season, simulated where the
/// remaining races are known, and the points table for every series.
struct ChampionshipView: View {
    @Environment(AppStore.self) private var store
    @State private var selected: String?
    @State private var teams = false
    @State private var carClass: String?
    @State private var showAll = false

    private var withTitle: [String] {
        store.followed.filter {
            store.models[$0]?.championship?.isUsable == true || store.models[$0]?.standings?.isUsable == true
        }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 10) {
                    if withTitle.isEmpty {
                        Text(store.loading ? "Loading…" : "None of the series you follow has published results for this season yet.")
                            .foregroundStyle(Palette.secondaryText).padding()
                    } else {
                        seriesChips
                        Picker("Table", selection: $teams) {
                            Text("Drivers").tag(false)
                            Text(teamsLabel).tag(true)
                        }
                        .pickerStyle(.segmented)
                        if let id = current, let m = store.models[id] {
                            if let c = m.championship, c.isUsable {
                                content(c, m.standings)
                            } else if let t = m.standings, t.isUsable {
                                table(t, series: id)
                            }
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

    private var teamsLabel: String {
        current.flatMap { store.models[$0]?.standings?.teamsLabel } ?? "Teams"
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
                    Button { selected = id; carClass = nil; showAll = false } label: {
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
    private func content(_ c: Championship, _ t: Standings?) -> some View {
        let left = c.remaining?.count ?? 0
        let estimated = c.remainingEstimated == true
        // Reconstructed points (no bonus points or penalties) can't crown a champion.
        let decided = (teams ? c.teamsDecided : c.driversDecided) && c.pointsNote == nil
        Card {
            if teams, let t = c.teams?.first {
                headline(decided: decided, name: t.team, number: nil, p: t.pChampion)
            } else if let d = c.drivers?.first {
                headline(decided: decided, name: d.name, number: d.number, p: d.pChampion)
            }
            Text(left == 0 ? "No races left this season." : estimated
                 ? "About \(left) \(left == 1 ? "race" : "races") left (last season's count; no schedule published), simulated \((c.sims ?? 0).formatted()) times."
                 : "\(left) \(left == 1 ? "race" : "races") left, sprints included, simulated \((c.sims ?? 0).formatted()) times.")
                .font(.caption).foregroundStyle(Palette.secondaryText).padding(.top, 8)
        }
        SectionLabel(text: "Title chances")
        Card {
            if teams {
                ForEach(Array((c.teams ?? []).prefix(10).enumerated()), id: \.element.id) { i, t in
                    row(rank: t.securedPosition ?? i + 1, number: nil, name: t.team, sub: nil, points: t.pointsNow, p: t.pChampion,
                        secured: t.securedPosition != nil, first: i == 0)
                }
            } else {
                ForEach(Array((c.drivers ?? []).prefix(10).enumerated()), id: \.element.id) { i, d in
                    row(rank: d.securedPosition ?? i + 1, number: d.number, name: d.name, sub: d.team, points: d.pointsNow,
                        p: d.pChampion, secured: d.securedPosition != nil, first: i == 0)
                }
            }
        }
        let anyLocked = teams ? (c.teams ?? []).contains { $0.securedPosition != nil }
                              : (c.drivers ?? []).contains { $0.securedPosition != nil }
        footnote(["Ordered by expected final points. Chances under 1% are shown as <1%.",
                  anyLocked ? "Secured: no result in the races left can change that place." : nil,
                  c.pointsNote ?? t?.pointsNote, t?.note])
    }

    private func footnote(_ lines: [String?]) -> some View {
        Text(lines.compactMap { $0 }.joined(separator: " "))
            .font(.caption).foregroundStyle(Palette.secondaryText)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 4)
    }

    // MARK: standings (every series)

    @ViewBuilder
    private func table(_ t: Standings, series: String) -> some View {
        let classes = t.usableClasses
        let cls = classes.first { $0.name == carClass } ?? classes[0]
        if classes.count > 1 {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(classes) { c in
                        let on = c.id == cls.id
                        Button { carClass = c.name; showAll = false } label: {
                            Text(c.name ?? "Overall")
                                .font(.caption.weight(on ? .semibold : .medium))
                                .padding(.horizontal, 10).frame(minHeight: 30)
                                .foregroundStyle(on ? Color.primary : Palette.secondaryText)
                                .background(on ? Palette.raised : Color.clear, in: Capsule())
                                .overlay(Capsule().strokeBorder(on ? Palette.outline : Palette.line, lineWidth: 1))
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(on ? .isSelected : [])
                    }
                }
            }
        }
        // "Champion" only when the season is over and the points are the official ones.
        let official = t.isFinal && t.pointsNote == nil
        Card {
            if teams, let first = cls.teams.first {
                standingsHeadline(official: official, name: first.team, number: nil, points: first.points)
            } else if let first = cls.drivers.first {
                standingsHeadline(official: official, name: first.name, number: first.number.isEmpty ? nil : first.number,
                                  points: first.points)
            }
            Text(statusLine(t))
                .font(.caption).foregroundStyle(Palette.secondaryText).padding(.top, 8)
        }
        SectionLabel(text: teams ? t.teamsLabel ?? "Teams" : "Drivers")
        Card {
            if teams {
                if cls.teams.isEmpty {
                    Text("The source lists no teams for this class.").font(.subheadline)
                        .foregroundStyle(Palette.secondaryText).padding(.vertical, 8)
                }
                ForEach(Array(cls.teams.prefix(showAll ? 200 : 15).enumerated()), id: \.element.id) { i, r in
                    pointsRow(rank: i + 1, number: nil, name: r.team, sub: r.wins > 0 ? "\(r.wins) \(r.wins == 1 ? "win" : "wins")" : nil,
                              points: r.points, first: i == 0)
                }
            } else {
                ForEach(Array(cls.drivers.prefix(showAll ? 200 : 15).enumerated()), id: \.element.id) { i, r in
                    let wins = r.wins > 0 ? "\(r.wins) \(r.wins == 1 ? "win" : "wins")" : nil
                    pointsRow(rank: i + 1, number: r.number.isEmpty ? nil : r.number, name: r.name,
                              sub: [r.team.isEmpty ? nil : r.team, wins].compactMap { $0 }.joined(separator: " · "),
                              points: r.points, first: i == 0)
                }
            }
            let total = teams ? cls.teams.count : cls.drivers.count
            if total > 15 {
                Divider().overlay(Palette.line)
                Button(showAll ? "Show fewer" : "Show all \(total)") { showAll.toggle() }
                    .font(.subheadline.weight(.medium)).padding(.vertical, 10)
            }
        }
        footnote([t.isFinal ? nil : "No title chances: the rest of this season's schedule isn't published.",
                  t.pointsNote, t.note])
    }

    private func statusLine(_ t: Standings) -> String {
        let races = t.racesRun.map { "\($0) \($0 == 1 ? "race" : "races")" }
        if t.isFinal { return ["Final standings", races].compactMap { $0 }.joined(separator: " · ") }
        let after = t.afterRound.map { "Standings after round \($0)" } ?? "Standings so far"
        return [after, races].compactMap { $0 }.joined(separator: " · ")
    }

    private func standingsHeadline(official: Bool, name: String, number: String?, points: Double) -> some View {
        HStack(spacing: 12) {
            if let number { NumberBadge(number: number, size: 52) }
            VStack(alignment: .leading, spacing: 2) {
                Text(official ? "CHAMPION" : "LEADER")
                    .font(.caption.weight(.semibold)).tracking(0.5).foregroundStyle(Palette.secondaryText)
                Text(name).font(.title3.weight(.bold)).lineLimit(1).minimumScaleFactor(0.8)
            }
            Spacer()
            if official {
                Image(systemName: "checkmark.seal.fill").font(.title2).foregroundStyle(Palette.positive)
                    .accessibilityLabel("Title decided")
            } else {
                VStack(alignment: .trailing, spacing: 0) {
                    Text("\(Int(points.rounded()))").font(.title2.weight(.bold)).monospacedDigit()
                    Text("points").font(.caption2).foregroundStyle(Palette.secondaryText)
                }
            }
        }
    }

    private func pointsRow(rank: Int, number: String?, name: String, sub: String?, points: Double, first: Bool) -> some View {
        VStack(spacing: 0) {
            if !first { Divider().overlay(Palette.line) }
            HStack(spacing: 10) {
                Text("\(rank)").font(.subheadline.weight(.semibold)).monospacedDigit()
                    .foregroundStyle(Palette.secondaryText).frame(width: 24, alignment: .leading)
                if let number { NumberBadge(number: number, size: 32) }
                VStack(alignment: .leading, spacing: 1) {
                    Text(name).font(.subheadline.weight(.semibold)).lineLimit(1)
                    if let sub, !sub.isEmpty {
                        Text(sub).font(.caption).foregroundStyle(Palette.secondaryText).lineLimit(1)
                    }
                }
                Spacer(minLength: 6)
                Text(points == points.rounded() ? "\(Int(points))" : String(format: "%.1f", points))
                    .font(.subheadline.weight(.bold)).monospacedDigit()
                Text("pts").font(.caption).foregroundStyle(Palette.secondaryText)
            }
            .padding(.vertical, 8)
            .accessibilityElement(children: .combine)
        }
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

    private func row(rank: Int, number: String?, name: String, sub: String?, points: Double, p: Double,
                     secured: Bool = false, first: Bool) -> some View {
        VStack(spacing: 0) {
            if !first { Divider().overlay(Palette.line) }
            HStack(spacing: 10) {
                Text("\(rank)").font(.subheadline.weight(.semibold)).monospacedDigit()
                    .foregroundStyle(Palette.secondaryText).frame(width: 20, alignment: .leading)
                if let number { NumberBadge(number: number, size: 32) }
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text(name).font(.subheadline.weight(.semibold)).lineLimit(1)
                        if secured { SecuredTag(position: rank) }
                    }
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

/// "P2 secured": the place can no longer change, whatever happens in the races left.
struct SecuredTag: View {
    let position: Int
    var body: some View {
        HStack(spacing: 3) {
            Image(systemName: "lock.fill").font(.system(size: 9, weight: .bold))
            Text(position == 1 ? "Champion" : "P\(position) secured").font(.caption2.weight(.semibold))
        }
        .padding(.horizontal, 6).padding(.vertical, 2)
        .foregroundStyle(Palette.positive)
        .background(Palette.positive.opacity(0.14), in: Capsule())
        .fixedSize()
        .accessibilityElement(children: .combine)
        .accessibilityLabel(position == 1 ? "Champion, title secured" : "Position \(position) secured")
    }
}
