# Race Predictor (iOS)

SwiftUI app, iOS 17+. The logic lives in `Packages/PredictorCore` (a Swift package that
also builds and tests on Linux); `App/` holds the screens.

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
