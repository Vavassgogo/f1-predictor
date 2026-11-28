import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Reads the published models (f1-predictor's GitHub Pages site).
public struct ModelClient: Sendable {
    public static let defaultBase = URL(string: "https://vavassgogo.github.io/f1-predictor/models/")!
    public let base: URL
    public init(base: URL = ModelClient.defaultBase) { self.base = base }

    public func index() async throws -> ModelIndex {
        try await get("index.json")
    }

    public func model(_ series: String) async throws -> SeriesModel {
        try await get("\(series).json")
    }

    private func get<T: Decodable>(_ path: String) async throws -> T {
        let url = base.appendingPathComponent(path)
        var req = URLRequest(url: url)
        req.cachePolicy = .reloadRevalidatingCacheData
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(T.self, from: data)
    }
}
