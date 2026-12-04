/*
  Copyright 2026 Warren Moore

  Licensed under the Apache License, Version 2.0 (the "License");
  you may not use this file except in compliance with the License.
  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing, software
  distributed under the License is distributed on an "AS IS" BASIS,
  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  See the License for the specific language governing permissions and
  limitations under the License.
*/

import Cocoa

class DotView: NSView {
    var value: Float = 0.0 {
        didSet {
            setNeedsDisplay(bounds)
        }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
    }

    @MainActor
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var isFlipped: Bool {
        return true
    }

    override func draw(_ dirtyRect: NSRect) {
        let size = min(bounds.width, bounds.height)
        let center = NSPoint(x: bounds.midX, y: bounds.midY)
        let dotBounds = CGRect(x: center.x - size * 0.5,
                               y: center.y - size * 0.5,
                               width: size,
                               height: size)
            .insetBy(dx: 1, dy: 1)

        if let context = NSGraphicsContext.current?.cgContext {
            context.setFillColor(red: CGFloat(value), green: CGFloat(value), blue: CGFloat(value), alpha: 1.0)
            context.addEllipse(in: dotBounds)
            context.fillPath()
            context.setStrokeColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.5)
            context.addEllipse(in: dotBounds)
            context.strokePath()
        }
    }
}

class DigitProbabilitiesView: NSView {
    var probabilities = [Float](repeating: 0.0, count: 10) {
        didSet {
            precondition(probabilities.count == 10)
            for d in 0...9 {
                probabilityViews[d].value = probabilities[d]
            }
        }
    }

    private var probabilityViews = [DotView]()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        self.wantsLayer = true

        let backgroundLayer = CALayer()
        backgroundLayer.backgroundColor = NSColor.tertiarySystemFill.cgColor
        backgroundLayer.frame = self.bounds.insetBy(dx: 4, dy: 4)
        backgroundLayer.cornerRadius = 8
        backgroundLayer.borderColor = NSColor.systemGray.cgColor
        backgroundLayer.borderWidth = 2
        if let layer {
            layer.addSublayer(backgroundLayer)
        }

        let minX: CGFloat = 16
        var minY: CGFloat = 18
        let margin: CGFloat = 10
        for d in 0...9 {
            let label = NSTextField(labelWithString: "\(d)")
            label.setFrameOrigin(NSPoint(x: minX, y: minY))
            let dot = DotView(frame: NSRect(x: minX + 26, y: minY, width: 16, height: 16))
            addSubview(label)
            addSubview(dot)
            probabilityViews.append(dot)

            dot.value = Float.random(in: 0..<1)

            minY += 32 + margin
        }
    }

    @MainActor
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var isFlipped: Bool {
        return true
    }
}
