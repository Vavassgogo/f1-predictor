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
