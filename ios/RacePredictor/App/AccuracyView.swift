import Charts
import SwiftUI
import PredictorCore

/// Out-of-sample accuracy: fitted on earlier races, scored on the latest third.
struct AccuracyView: View {
    let model: SeriesModel
    @State private var afterQualifying = false

    private var accuracy: Accuracy? {
        afterQualifying ? model.accuracy : (model.accuracyBeforeQualifying ?? model.accuracy)
    }

    var body: some View {
        List {
            if model.accuracyBeforeQualifying != nil {
                Picker("When", selection: $afterQualifying) {
                    Text("Before qualifying").tag(false)
                    Text("After qualifying").tag(true)
                }
                .pickerStyle(.segmented)
            }
            if let a = accuracy {
                Section {
                    LabeledContent("Winners called", value: "\(a.winnersCalled) of \(a.races)")
                    metric("Favourite won", value: a.top1, versus: a.top1Uniform, note: "how often the model's favourite won")
                    LabeledContent("Score", value: "\(Int((max(a.skill, 0) * 100).rounded())) / 100")
                } footer: {
                    Text("Score compares the win chances with picking at random: 0 is no better than chance, 100 is perfect. Tested on recent races the model was not fitted on.")
                }
                Section {
                    Chart {
                        ForEach(a.reliability, id: \.self) { bin in
                            PointMark(x: .value("Predicted", bin.meanPred), y: .value("Happened", bin.obsFreq))
                                .symbolSize(min(Double(bin.count) * 2, 300))
                                .foregroundStyle(Palette.accent)
                        }
                        // perfect-calibration diagonal
                        LineMark(x: .value("Predicted", 0.0), y: .value("Happened", 0.0))
                            .foregroundStyle(.secondary)
                        LineMark(x: .value("Predicted", 1.0), y: .value("Happened", 1.0))
                            .foregroundStyle(.secondary)
                    }
                    .chartXScale(domain: 0...1)
                    .chartYScale(domain: 0...1)
                    .chartXAxisLabel("Predicted win chance")
                    .chartYAxisLabel("How often it happened")
                    .frame(height: 260)
                } header: {
                    Text("Are the percentages honest?")
                } footer: {
                    Text("Each dot groups predictions of a similar size. On the diagonal, a 30% chance came true about 30% of the time. Bigger dots hold more predictions.")
                }
            } else {
                Text("Not enough races yet to test this model.").foregroundStyle(.secondary)
            }
            Section("Model") {
                LabeledContent("Seasons", value: model.seasons.map(String.init).joined(separator: ", "))
                LabeledContent("Races in history", value: "\(model.racesInHistory)")
                Text(model.calibration.reason).font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle(model.name)
    }

    private func metric(_ title: String, value: Double, versus: Double, note: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(value, format: .percent.precision(.fractionLength(0))).monospacedDigit().bold()
                if versus > 0 {
                    Text("vs \(versus.formatted(.percent.precision(.fractionLength(0)))) by chance")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Text(note).font(.caption).foregroundStyle(.secondary)
        }
    }
}
