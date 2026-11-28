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
                        Toggle(store.name(id), isOn: Binding(
                            get: { !store.hidden.contains(id) },
                            set: { on in if on { store.hidden.remove(id) } else { store.hidden.insert(id) } }))
                    }
                } header: {
                    Text("Series you follow")
                } footer: {
                    Text("Only series with enough data for a tested model are listed. Others appear here once they qualify. Series you switch off disappear from Races, Championship and Track record.")
                }
                Section {
                    Toggle(isOn: $store.tuningUnlocked) {
                        Label("Model tuning", systemImage: store.tuningUnlocked ? "lock.open" : "lock")
                    }
                } header: {
                    Text("Advanced")
                } footer: {
                    Text("Adds a Tune button to each race: move the weights and the race randomness yourself, and the app re-runs 20,000 races on your phone. Your changes never affect the published predictions.")
                }
                Section {
                    NavigationLink("About and data sources") { AboutView() }
                }
            }
            .navigationTitle("Settings")
        }
    }
}
