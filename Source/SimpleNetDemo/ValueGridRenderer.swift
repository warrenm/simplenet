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
import CoreGraphics

struct ValueGridRenderer {
    enum CellShape {
        case rectangle
        case circle
    }

    static func makeGridImage(values: [Float], valueRange: ClosedRange<Float>, columns: Int, rows: Int,
                              imageWidth: Int, imageHeight: Int, cellShape: CellShape) -> CGImage
    {
        precondition(values.count == rows * columns)

        let color = NSColor(named: "AccentColor")!

        let cellWidth = CGFloat(imageWidth) / CGFloat(columns)
        let cellHeight = CGFloat(imageHeight) / CGFloat(rows)
        let gap = min(cellWidth, cellHeight) * 0.15

        let space = CGColorSpace(name: CGColorSpace.sRGB)
        let context = CGContext(data: nil,
                                width: imageWidth,
                                height: imageHeight,
                                bitsPerComponent: 8,
                                bytesPerRow: imageWidth * 4,
                                space: space,
                                bitmapInfo: CGBitmapInfo(alpha: .premultipliedLast, byteOrder: .orderDefault))!
        context.setFillColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
        context.fill([CGRect(x: 0, y: 0, width: CGFloat(imageWidth), height: CGFloat(imageHeight))])

        for r in 0..<rows {
            for c in 0..<columns {
                let value = CGFloat(remap(value: values[r * columns + c], from:valueRange, to: 0...1))
                let bounds = CGRect(x: cellWidth * CGFloat(c),
                                    y: cellHeight * CGFloat(rows - 1 - r),
                                    width: cellWidth,
                                    height: cellHeight).insetBy(dx: gap * 0.5, dy: gap * 0.5)
                context.setStrokeColor(color.withAlphaComponent(0.15).cgColor)
                context.setFillColor(color.withAlphaComponent(value).cgColor)
                switch cellShape {
                case .rectangle:
                    context.addRect(bounds)
                    context.fillPath()
                    context.addRect(bounds)
                    context.strokePath()
                case .circle:
                    context.addEllipse(in: bounds)
                    context.fillPath()
                    context.addEllipse(in: bounds)
                    context.strokePath()
                }
            }
        }
        return context.makeImage()!
    }
}
