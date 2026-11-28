import SwiftUI
import PredictorCore

struct SettingsView: View {
    @Environment(AppStore.self) private var store

    var body: some View {
        @Bindable var store = store
        NavigationStack {
            Form {
                Section {
                    ForEach(store.available, id: \.self) { id in
                        Toggle(isOn: Binding(
                            get: { !store.hidden.contains(id) },
                            set: { on in if on { store.hidden.remove(id) } else { store.hidden.insert(id) } })) {
                            Label {
                                Text(store.name(id))
                            } icon: {
                                Circle().fill(SeriesColor.color(id)).frame(width: 10, height: 10)
                            }
                        }
                        .tint(SeriesColor.color(id))
                    }
                } header: {
                    Text("Series you follow")
                } footer: {
                    Text("Only series with enough data for a tested model are listed. Others appear here once they qualify. Series you switch off disappear from Races, Championship and Track record.")
                }
                Section {
                    Picker("Simulations per race", selection: $store.simulations) {
                        ForEach(AppStore.simulationChoices, id: \.self) { n in
                            Text(n.formatted()).tag(n)
                        }
                    }
                    Toggle(isOn: $store.tuningUnlocked) {
                        Label("Model tuning", systemImage: store.tuningUnlocked ? "lock.open" : "lock")
                    }
                } header: {
                    Text("Advanced")
                } footer: {
                    Text("Simulations: more runs give steadier percentages but take longer on the phone; 20,000 matches the published predictions. The championship is simulated on the server, 20,000 seasons.\n\nModel tuning adds a Tune button to each race: move the weights and the race randomness yourself, and the app re-runs the races on your phone. Your changes never affect the published predictions.")
                }
                Section {
                    NavigationLink("About and data sources") { AboutView() }
                }
            }
            .navigationTitle("Settings")
        }
    }
}
