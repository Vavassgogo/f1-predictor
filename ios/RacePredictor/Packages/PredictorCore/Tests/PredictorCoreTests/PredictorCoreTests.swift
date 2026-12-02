import Foundation
import XCTest
@testable import PredictorCore

final class PredictorCoreTests: XCTestCase {
    func fixture(_ name: String) throws -> SeriesModel {
        let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
        return try JSONDecoder().decode(SeriesModel.self, from: Data(contentsOf: url))
    }

    func testDecodesPublishedModels() throws {
        let m = try fixture("motogp")
        XCTAssertEqual(m.model, "motogp")
        XCTAssertFalse(m.next.classes.isEmpty)
        XCTAssertEqual(Set(m.weights.keys), Set(m.bounds.keys))
        let imsa = try fixture("imsa")
        XCTAssertGreaterThan(imsa.next.classes.count, 1)       // multi-class
    }

    func testDecodesChampionshipAndNextEvent() throws {
        let m = try fixture("motogp")
        let c = try XCTUnwrap(m.championship)
        XCTAssertTrue(c.isUsable)
        let drivers = try XCTUnwrap(c.drivers)
        XCTAssertEqual(drivers.map(\.pChampion).reduce(0, +), 1, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(c.teams).map(\.pChampion).reduce(0, +), 1, accuracy: 1e-6)
        let ev = try XCTUnwrap(m.next.event)
        XCTAssertNotNil(ev.day)
        XCTAssertNotNil(m.favourite)
        let a = try XCTUnwrap(m.accuracy)
        XCTAssertEqual(a.winnersCalled, Int((a.top1 * Double(a.races)).rounded()))
        // Older files without a championship still decode.
        XCTAssertNil(try fixture("imsa").championship)
    }

    func testStandingsPerClass() throws {
        let imsa = try fixture("imsa")
        XCTAssertNil(imsa.championship)                 // several classes: no single title projection
        let t = try XCTUnwrap(imsa.standings)
        XCTAssertTrue(t.isUsable)
        XCTAssertGreaterThan(t.usableClasses.count, 1)
        XCTAssertEqual(t.teamsLabel, "Cars")
        for c in t.usableClasses {
            XCTAssertEqual(c.drivers.map(\.points), c.drivers.map(\.points).sorted(by: >))
        }
        // Files from before standings existed still decode.
        XCTAssertNil(try fixture("motogp").standings)
    }

    func testFailedProjectionDecodes() throws {
        let c = try JSONDecoder().decode(Championship.self, from: Data(#"{"error":"no points"}"#.utf8))
        XCTAssertFalse(c.isUsable)
    }

    func testSimulatorMatchesExactWinProbabilities() {
        let theta = [1.0, 0.5, 0.0, -0.5, -1.0]
        let exact = Simulator.winProbabilities(theta: theta, tau: 1.2)
        let mc = Simulator.simulate(theta: theta, pDNF: [0, 0, 0, 0, 0], tau: 1.2, sims: 60_000).pWin
        for (a, b) in zip(exact, mc) { XCTAssertEqual(a, b, accuracy: 0.01) }
    }

    func testRetiredCarsAreNeverClassified() {
        let r = Simulator.simulate(theta: [6, 0], pDNF: [0.5, 0], tau: 1, sims: 20_000)
        XCTAssertEqual(r.pWin[0], 0.5, accuracy: 0.02)
        XCTAssertEqual(r.pWin.reduce(0, +), 1, accuracy: 1e-9)
        XCTAssertEqual(r.pDNF[0], 0.5, accuracy: 0.02)
    }

    func testSameSeedSameResult() {
        let a = Simulator.simulate(theta: [0.3, 0.1, -0.2], pDNF: [0.1, 0.1, 0.1], tau: 1, sims: 5_000, seed: 42)
        let b = Simulator.simulate(theta: [0.3, 0.1, -0.2], pDNF: [0.1, 0.1, 0.1], tau: 1, sims: 5_000, seed: 42)
        XCTAssertEqual(a.pWin, b.pWin)
    }

    /// The phone must reproduce what Python published, from the same inputs.
    func testOnDevicePredictionMatchesPublished() throws {
        let m = try fixture("motogp")
        let field = try XCTUnwrap(m.next.classes.first)
        let rows = Predictor.predict(field, calibration: m.nextRaceCalibration, pointsDepth: m.pointsDepth,
                                     sims: 60_000)
        for row in rows {
            XCTAssertEqual(row.pWin, row.entry.pWin, accuracy: 0.015, row.entry.name)
            XCTAssertEqual(row.pPodium, row.entry.pPodium, accuracy: 0.02, row.entry.name)
        }
    }

    func testRaisingTauFlattensTheField() throws {
        let m = try fixture("motogp")
        let field = try XCTUnwrap(m.next.classes.first)
        var cal = m.nextRaceCalibration
        let sharp = Predictor.predict(field, calibration: cal, pointsDepth: 15, sims: 20_000)
        cal.tau *= 3
        let flat = Predictor.predict(field, calibration: cal, pointsDepth: 15, sims: 20_000)
        XCTAssertLessThan(flat.map(\.pWin).max()!, sharp.map(\.pWin).max()!)
    }
}
