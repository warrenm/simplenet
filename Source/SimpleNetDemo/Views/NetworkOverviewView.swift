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
import SimpleNet

protocol NetworkOverviewViewDelegate {
    func networkOverviewView(_ view: NetworkOverviewView, selectedLayerDidChange index: Int?)
}

struct NetworkLayerDescriptor {
    var name: String
    var shape: TensorShape
    var selectable: Bool
}

class NetworkLayerView: NSView {
    var isSelected: Bool = false {
        didSet {
            selectionOverlayView.isHidden = !isSelected
        }
    }

    var isSelectable: Bool = true

    private var label: NSTextField!
    private var imageView: NSImageView!
    private var chevronView: NSImageView?
    private var selectionOverlayView: NSView!

    init(descriptor layer: NetworkLayerDescriptor, showChevron: Bool = true) {
        super.init(frame: NSRect(x: 0, y: 0, width: 75, height: 120))
        self.wantsLayer = true

        if layer.selectable {
            let backgroundLayer = CALayer()
            backgroundLayer.backgroundColor = NSColor.secondarySystemFill.cgColor
            backgroundLayer.frame = self.bounds.insetBy(dx: 2, dy: 2)
            backgroundLayer.frame = NSRect(origin: backgroundLayer.frame.origin,
                                           size: .init(width: backgroundLayer.frame.width - 6, height: backgroundLayer.frame.height))
            backgroundLayer.cornerRadius = 6
            self.layer?.addSublayer(backgroundLayer)
        }

        let color = NSColor(named: "AccentColor")!

        self.constrainSize(toFixedSize: NSSize(width: 75, height: 120))

        label = NSTextField(labelWithString: layer.name)
        label.font = NSFont.systemFont(ofSize: 11.0)
        label.textColor = NSColor.labelColor
        imageView = NSImageView(frame: NSRect(origin: .zero, size: NSSize(width: 56, height: 56)))
        imageView.image = makeCuboidImage(for: layer.shape)
        let chevron = NSImage(systemSymbolName: "chevron.right", accessibilityDescription: nil)!
        chevronView = NSImageView(image: chevron)
        selectionOverlayView = NSView(frame: bounds.insetBy(dx: 4, dy: 4))
        selectionOverlayView.setFrameSize(NSSize(width: selectionOverlayView.bounds.width - 6,
                                                 height: selectionOverlayView.bounds.height))
        selectionOverlayView.wantsLayer = true
        if let selectionLayer = selectionOverlayView.layer {
            selectionLayer.isOpaque = false
            selectionLayer.backgroundColor = .clear
            selectionLayer.borderColor = color.cgColor
            selectionLayer.borderWidth = 2
            selectionLayer.cornerRadius = 4
        }
        selectionOverlayView.isHidden = true

        self.addSubview(label)
        label.translatesAutoresizingMaskIntoConstraints = false
        addConstraints([
            NSLayoutConstraint(item: label!, attribute: .centerX, relatedBy: .equal,
                                         toItem: self, attribute: .centerX, multiplier: 1.0, constant: -4.0),
            NSLayoutConstraint(item: label!, attribute: .bottom, relatedBy: .equal,
                                         toItem: self, attribute: .bottom, multiplier: 1.0, constant: -8.0),
        ])
        self.addSubview(imageView)
        imageView.center(offset: .init(dx: -4, dy: 0))
        if showChevron, let chevronView {
            self.addSubview(chevronView)
            chevronView.alignToTrailing().alignToVerticalCenter()
        }
        self.addSubview(selectionOverlayView)
    }
    
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func makeCuboidImage(for shape: TensorShape) -> NSImage {
        precondition(shape.count == 4 && shape.allSatisfy { $0 > 0 })

        // NHWC: use the same compressed scales for every layer. A 28x28 face
        // is 32 points across; each doubling of channel count adds depth.
        let faceWidth = 32 * sqrt(CGFloat(shape[2]) / 28)
        let faceHeight = 32 * sqrt(CGFloat(shape[1]) / 28)
        let depth = 1 + 3 * log2(CGFloat(shape[3]))
        let depthX = depth * 0.8
        let depthY = depth * 0.6

        return NSImage(size: NSSize(width: 56, height: 56), flipped: true) { bounds in
            guard let context = NSGraphicsContext.current?.cgContext else { return false }

            // Only shrink unusually large tensors; fitting every icon to fill
            // its bounds would obscure the size differences between layers.
            let available = bounds.insetBy(dx: 4, dy: 4)
            let scale = min(1, min(available.width / (faceWidth + depthX),
                                   available.height / (faceHeight + depthY)))
            let width = faceWidth * scale
            let height = faceHeight * scale
            let dx = depthX * scale
            let dy = depthY * scale
            let x = bounds.midX - (width + dx) / 2
            let y = bounds.midY - (height + dy) / 2 + dy

            let topLeft = CGPoint(x: x, y: y)
            let topRight = CGPoint(x: x + width, y: y)
            let bottomRight = CGPoint(x: x + width, y: y + height)
            let bottomLeft = CGPoint(x: x, y: y + height)
            let backTopLeft = CGPoint(x: x + dx, y: y - dy)
            let backTopRight = CGPoint(x: x + width + dx, y: y - dy)
            let backBottomRight = CGPoint(x: x + width + dx, y: y + height - dy)

            let color = NSColor.labelColor
            func fillFace(_ points: [CGPoint], alpha: CGFloat) {
                context.beginPath()
                context.addLines(between: points)
                context.closePath()
                context.setFillColor(color.withAlphaComponent(alpha).cgColor)
                context.fillPath()
            }

            if depth > 1 {
                fillFace([topLeft, backTopLeft, backTopRight, topRight], alpha: 0.30)
                fillFace([topRight, backTopRight, backBottomRight, bottomRight], alpha: 0.10)
            }
            fillFace([topLeft, topRight, bottomRight, bottomLeft], alpha: 0.18)

            // Outline each visible edge once, keeping shared edges equally thin.
            context.beginPath()
            context.addLines(between: [topLeft, topRight, bottomRight, bottomLeft])
            context.closePath()
            if depth > 1 {
                context.move(to: topLeft)
                context.addLines(between: [topLeft, backTopLeft, backTopRight, backBottomRight, bottomRight])
                context.move(to: topRight)
                context.addLine(to: backTopRight)
            }
            context.setStrokeColor(color.withAlphaComponent(0.75).cgColor)
            context.setLineWidth(1)
            context.setLineJoin(.round)
            context.strokePath()
            return true
        }
    }
}

class NetworkOverviewView: NSView {
    let layers: [NetworkLayerDescriptor]
    let fixedHeight = 120.0

    var delegate: NetworkOverviewViewDelegate?

    private var selectedSubview: NetworkLayerView?

    init(layers: [NetworkLayerDescriptor]) {
        self.layers = layers

        var deferredSubviews = [NetworkLayerView]()
        var leading = 0.0
        for (index, layer) in layers.enumerated() {
            let layerView = NetworkLayerView(descriptor: layer, showChevron: index < (layers.count - 1))
            layerView.setFrameOrigin(NSPoint(x: leading, y: layerView.frame.origin.y))
            layerView.isSelectable = layer.selectable
            deferredSubviews.append(layerView)
            leading = layerView.frame.maxX
        }
        let frame = CGRectMake(0, 0, deferredSubviews.last!.frame.maxX, fixedHeight)

        super.init(frame: frame)

        deferredSubviews.forEach { layerView in
            if layerView.isSelectable {
                let clickGesture = NSClickGestureRecognizer(target: self,
                                                             action: #selector(layerViewWasClicked(_:)))
                layerView.addGestureRecognizer(clickGesture)
            }
            self.addSubview(layerView)
        }
    }

    @MainActor
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var isFlipped: Bool {
        return true
    }

    func selectLayer(at index: Int) {
        if let layerToSelect = subviews[index + 1] as? NetworkLayerView {
            selectSubview(layerToSelect)
        }
    }

    @objc
    func layerViewWasClicked(_ sender: NSGestureRecognizer?) {
        if let clickedView = sender?.view as? NetworkLayerView {
            selectSubview(clickedView)
        }
    }

    private func selectSubview(_ view: NetworkLayerView) {
        if selectedSubview == view { return }
        if let selectedSubview {
            selectedSubview.isSelected = false
        }
        view.isSelected = true
        selectedSubview = view

        if let viewIndex = subviews.firstIndex(of: view) {
            delegate?.networkOverviewView(self, selectedLayerDidChange: viewIndex - 1)
        } else {
            delegate?.networkOverviewView(self, selectedLayerDidChange: nil)
        }
    }
}
