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
import SimpleNet

protocol DigitCanvasViewDelegate {
    func digitCanvasView(_ view: DigitCanvasView, canvasDidChange: [UInt8], columns: Int, rows: Int)
}

class DigitCanvasView: NSView {
    let gridColumns = 28
    let gridRows = 28
    let canvasSize = 512

    private let canvasData: UnsafeMutableRawPointer
    private var canvasContext: CGContext
    private var previousPoint: CGPoint?

    var delegate: DigitCanvasViewDelegate?

    override init(frame frameRect: NSRect) {
        canvasData = .allocate(byteCount: canvasSize * canvasSize, alignment: 4)
        let colorSpace = NSColorSpace.deviceGray.cgColorSpace!
        canvasContext = CGContext(data: canvasData,
                                  width: canvasSize, height: canvasSize,
                                  bitsPerComponent: 8, bytesPerRow: canvasSize,
                                  space: colorSpace, bitmapInfo: CGBitmapInfo(alpha: .none))!

        super.init(frame: frameRect)
        self.wantsLayer = true

        clearCanvas(nil)
    }

    @MainActor required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        canvasData.deallocate()
    }

    override var isFlipped: Bool { return true }

    @objc
    func clearCanvas(_ sender: Any?) {
        // UInt8 is plain old data, so reinitializing the backing buffer to all zeros is a safe operation
        canvasData.initializeMemory(as: UInt8.self, repeating: 0, count: canvasSize * canvasSize)
        setNeedsDisplay(bounds)
        delegate?.digitCanvasView(self, canvasDidChange: getGridValues(), columns: gridColumns, rows: gridRows)
    }

    func loadExample(values: [UInt8], shape: TensorShape) {
        precondition(shape == [1, 28, 28, 1])

        let inputWidth = shape[1], inputHeight = shape[2]
        let colorSpace = NSColorSpace.deviceGray.cgColorSpace!
        let imageData = UnsafeMutableRawPointer.allocate(byteCount: inputWidth * inputHeight, alignment: 4)
        values.withUnsafeBytes {
            imageData.copyMemory(from: $0.baseAddress!, byteCount: inputWidth * inputHeight)
        }
        defer { imageData.deallocate() }

        let digitCanvas = CGContext(data: imageData,
                                    width: inputWidth, height: inputHeight,
                                    bitsPerComponent: 8, bytesPerRow: inputWidth,
                                    space: colorSpace,
                                    bitmapInfo: CGBitmapInfo(alpha: .none))!
        let digitImage = digitCanvas.makeImage()!
        let upscaleCanvas = CGContext(data: canvasData,
                                      width: canvasSize, height: canvasSize,
                                      bitsPerComponent: 8, bytesPerRow: canvasSize,
                                      space: colorSpace,
                                      bitmapInfo: CGBitmapInfo(alpha: .none))!
        _ = upscaleCanvas.draw(digitImage, in: CGRect(x: 0, y: 0, width: canvasSize, height: canvasSize), options: nil)
        setNeedsDisplay(bounds)
        delegate?.digitCanvasView(self, canvasDidChange: getGridValues(), columns: gridColumns, rows: gridRows)
    }

    override func mouseDown(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        handlePaintEvent(at: location)
        previousPoint = location
    }

    override func mouseDragged(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        handlePaintEvent(at: location)
        previousPoint = location
    }

    override func mouseUp(with event: NSEvent) {
        previousPoint = nil
        delegate?.digitCanvasView(self, canvasDidChange: getGridValues(), columns: gridColumns, rows: gridRows)
    }

    func canvasPoint(_ point: CGPoint) -> CGPoint {
        // Remap a point in this view to a point in the canvas
        CGPoint(x: (point.x - bounds.minX) / bounds.width * CGFloat(canvasSize),
                y: (1 - ((point.y - bounds.minY) / bounds.height)) * CGFloat(canvasSize))
    }

    private func handlePaintEvent(at location: CGPoint) {
        let p0 = canvasPoint(previousPoint ?? location)
        let p1 = canvasPoint(location)

        canvasContext.setLineCap(.round)
        canvasContext.setLineJoin(.round)
        canvasContext.setStrokeColor(gray: 1.0, alpha: 1.0)
        canvasContext.setFillColor(gray: 1.0, alpha: 1.0)
        canvasContext.setLineWidth(25)

        canvasContext.strokeLineSegments(between: [p0, p1])

        setNeedsDisplay(self.bounds)
    }

    private func getGridValues() -> [UInt8] {
        guard let canvasImage = canvasContext.makeImage() else {
            fatalError("Could not produce image from digit view canvas context")
        }
        let colorSpace = NSColorSpace.deviceGray.cgColorSpace!
        let downsampledImage = UnsafeMutableRawBufferPointer.allocate(byteCount: gridColumns * gridRows, alignment: 4)
        defer { downsampledImage.deallocate() }
        let downsampledContext = CGContext(data: downsampledImage.baseAddress!,
                                           width: gridColumns, height: gridRows,
                                           bitsPerComponent: 8, bytesPerRow: gridColumns,
                                           space: colorSpace,
                                           bitmapInfo: CGBitmapInfo(alpha: .none))!
        downsampledContext.draw(canvasImage, in: CGRectMake(0, 0, CGFloat(gridColumns), CGFloat(gridRows)))
        _ = downsampledContext.makeImage()!
        return [UInt8](downsampledImage)
    }

    override func draw(_ dirtyRect: NSRect) {
        let imageValues = getGridValues().map { Float($0) / 255.0 }
        let gridImage = ValueGridRenderer.makeGridImage(values: imageValues, valueRange: 0...1,
                                                        columns: gridColumns, rows: gridRows,
                                                        imageWidth: 512, imageHeight: 512, cellShape: .circle)
        let nsImage = NSImage(cgImage: gridImage, size: bounds.size)
        nsImage.draw(in: bounds, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
    }
}
