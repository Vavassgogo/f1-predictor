// swift-tools-version:5.9
// Platform-independent core of the Race Predictor app: model JSON, simulator,
// on-device recalculation. Builds and tests on Linux as well as Apple platforms.
import PackageDescription

let package = Package(
    name: "PredictorCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "PredictorCore", targets: ["PredictorCore"])],
    targets: [
        .target(name: "PredictorCore"),
        .testTarget(name: "PredictorCoreTests", dependencies: ["PredictorCore"],
                    resources: [.copy("Fixtures")]),
    ]
)
