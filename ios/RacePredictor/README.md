# Race Predictor (iOS)

SwiftUI app, iOS 17+. The logic lives in `Packages/PredictorCore` (a Swift package that
also builds and tests on Linux); `App/` holds the screens.

## Screens

- **Races**: the next race of every followed series, with the predicted winner (number, name, win chance) on the card.
- **Championship**: drivers' and teams' title chances, from the current points plus the remaining races simulated.
- **Track record**: how often the favourite won on races the model had not seen. *Simple* shows counts, *Detailed* adds percentages, chance and a 0–100 score, plus a calibration chart per series.
- **Settings**: follow or hide series (only series with a tested model are listed), and unlock model tuning, which is off by default.

The interface follows the iPhone's appearance: dark by default, light when the phone is set to Light.
The app icon is `Design/icons/predictor_dark.svg`; the light variants are spares.

## Build on a Mac

```bash
brew install xcodegen      # once
cd ios/RacePredictor
xcodegen                   # writes RacePredictor.xcodeproj from project.yml
open RacePredictor.xcodeproj
```

In Xcode: select the **RacePredictor** target → *Signing & Capabilities* → pick your team
(the Apple Developer account you use for Sim View). Then run on your iPhone or a simulator.

The generated `.xcodeproj` isn't committed; `project.yml` is the source of truth.
GitHub Actions (`.github/workflows/ios.yml`) runs the package tests and a
Simulator build on every push that touches `ios/`.

## Testing the core on any machine

```bash
swift test --package-path Packages/PredictorCore
```

## Publishing

Share it through TestFlight with a public link (no App Store listing needed).
Keep series names and logos out of the app name and icon: they are trademarks.
