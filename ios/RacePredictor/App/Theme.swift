import SwiftUI
import UIKit

/// Colours for both appearances. Dark is the reference design; light follows the
/// iPhone's Light setting.
enum Palette {
    static let background = Color(light: 0xF2F2F7, dark: 0x0B0B0D)
    static let card = Color(light: 0xFFFFFF, dark: 0x16161A)
    static let raised = Color(light: 0xEEEEF2, dark: 0x1F1F24)
    static let line = Color(light: 0xE5E5EA, dark: 0x26262C)
    static let outline = Color(light: 0xD1D1D6, dark: 0x3A3A42)
    static let secondaryText = Color(light: 0x6C6C70, dark: 0xA1A1AA)
    static let accent = Color(light: 0xA8541F, dark: 0xE9A273)
    static let bar = Color(light: 0xD08A55, dark: 0xB8703F)
    static let barTrack = Color(light: 0xE5E5EA, dark: 0x2A2A31)
    static let positive = Color(light: 0x1E7A47, dark: 0x8FD3AE)
}

extension Color {
    init(light: UInt32, dark: UInt32) {
        self.init(UIColor { traits in
            UIColor(hex: traits.userInterfaceStyle == .dark ? dark : light)
        })
    }
}

extension UIColor {
    convenience init(hex: UInt32) {
        self.init(red: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                  blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
    }
}

/// Race number in a quiet rounded square, as on the design boards.
struct NumberBadge: View {
    let number: String
    var size: CGFloat = 44

    var body: some View {
        Text(number)
            .font(.system(size: number.count <= 2 ? size * 0.45 : size * 0.36, weight: .bold, design: .rounded))
            .monospacedDigit()
            .minimumScaleFactor(0.6)
            .frame(width: size, height: size)
            .background(Palette.raised, in: RoundedRectangle(cornerRadius: size * 0.27))
            .overlay(RoundedRectangle(cornerRadius: size * 0.27).strokeBorder(Palette.outline, lineWidth: 1))
            .accessibilityLabel("Number \(number)")
    }
}

/// Thin horizontal proportion bar.
struct ProportionBar: View {
    let value: Double
    var height: CGFloat = 6

    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Palette.barTrack)
                Capsule().fill(Palette.bar).frame(width: max(g.size.width * min(max(value, 0), 1), value > 0 ? height : 0))
            }
        }
        .frame(height: height)
        .accessibilityHidden(true)
    }
}

/// A card section on the grouped background.
struct Card<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 0) { content }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 18))
    }
}

struct SectionLabel: View {
    let text: String
    var body: some View {
        Text(text.uppercased())
            .font(.caption.weight(.semibold))
            .tracking(0.6)
            .foregroundStyle(Palette.secondaryText)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 4)
            .padding(.top, 10)
    }
}

extension Double {
    /// "<1%" below half a percent, whole percent otherwise.
    var percentText: String {
        self < 0.005 ? "<1%" : formatted(.percent.precision(.fractionLength(0)))
    }
}

/// One colour per series so they can be told apart at a glance. Not the series'
/// logos: a hue close to each one's own branding, kept distinct from the others.
/// Dark mode uses it as is; light mode uses a deeper shade for contrast on white.
enum SeriesColor {
    static let hex: [String: UInt32] = [
        "f1": 0xE10600, "f2": 0x00A3E0, "f3": 0x9B59D0, "f1-academy": 0xE8418C,
        "formula-e": 0x12B5B0, "indycar": 0x5B6CFF, "super-formula": 0xC9A227,
        "motogp": 0xD4145A, "moto2": 0x2F6FE4, "moto3": 0xF57C00, "motoe": 0x2DB84D,
        "wec": 0x3B5BDB, "imsa": 0xE0533D, "imsa-mpc": 0xB5652F, "elms": 0x0E9F8E, "alms": 0xE58E26,
        "nascar-cup": 0xF2C230, "nascar-oreilly": 0x43A047, "nascar-truck": 0x8E5CD9,
        "f4-spain": 0xFF8F00, "eurocup-3": 0x00897B,
        "supercars": 0xE53935, "btcc": 0x3F7FD9, "dtm": 0x1E88E5, "gtwc-europe": 0xF4511E,
    ]

    static func color(_ id: String) -> Color {
        let h = hex[id] ?? fallback(id)
        return Color(light: darker(h), dark: h)
    }

    private static func darker(_ h: UInt32) -> UInt32 {
        let f = 0.78
        let r = UInt32(Double((h >> 16) & 0xFF) * f), g = UInt32(Double((h >> 8) & 0xFF) * f), b = UInt32(Double(h & 0xFF) * f)
        return (r << 16) | (g << 8) | b
    }

    /// Stable colour for a series added later without an entry above.
    private static func fallback(_ id: String) -> UInt32 {
        var x: UInt32 = 2166136261
        for b in id.utf8 { x = (x ^ UInt32(b)) &* 16777619 }
        let c = UIColor(hue: CGFloat(x % 360) / 360, saturation: 0.7, brightness: 0.9, alpha: 1)
        var r: CGFloat = 0, g: CGFloat = 0, bl: CGFloat = 0, a: CGFloat = 0
        c.getRed(&r, green: &g, blue: &bl, alpha: &a)
        return (UInt32(r * 255) << 16) | (UInt32(g * 255) << 8) | UInt32(bl * 255)
    }
}

/// Series name in its colour, small caps style, for card headers and rows.
struct SeriesLabel: View {
    let id: String
    let name: String
    var body: some View {
        HStack(spacing: 6) {
            Capsule().fill(SeriesColor.color(id)).frame(width: 4, height: 12)
            Text(name.uppercased())
                .font(.caption.weight(.bold)).tracking(0.5)
                .foregroundStyle(SeriesColor.color(id))
        }
        .accessibilityElement(children: .combine)
    }
}
