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

import Foundation
import SceneKit
import SimpleNet

class ActivationSceneView : SCNView {
    var data: TensorData? {
        didSet {
            buildScene()
        }
    }

    private let sceneRoot: SCNNode
    private var planeNodes: [SCNNode] = []
    private let layerPlaneHitCategory = (1 << 1)
    private var selectedPlaneIndex: Int?
    private var planeSeparation = 0.25

    private var channelLabel: NSTextField!
    private var shapeLabel: NSTextField!
    private var separationSlider: NSSlider!

    override init(frame: NSRect, options: [String : Any]? = nil) {
        let scene = SCNScene()
        sceneRoot = scene.rootNode

        super.init(frame: frame, options: options)

        self.scene = scene
        self.backgroundColor = NSColor.black
        self.allowsCameraControl = true
        self.cameraControlConfiguration.allowsTranslation = true

        let trackingArea = NSTrackingArea(rect: .zero,
                                          options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect],
                                          owner: self,
                                          userInfo: nil)
        addTrackingArea(trackingArea)

        makeToolbars()

        separationSlider.doubleValue = planeSeparation
    }
    
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func setLayerName(_ name: String?, shape: TensorShape?) {
        channelLabel.stringValue = name ?? "No layer selected"
        if let shape {
            shapeLabel.stringValue = "\(shape[1])×\(shape[2])×\(shape[3])"
        } else {
            shapeLabel.stringValue = ""
        }
    }

    private func makeToolbars() {
        let bottomToolbar = NSView(frame: NSRect(x: 0, y: 0,
                                                 width: bounds.width, height: 44.0))
        bottomToolbar.wantsLayer = true
        if let layer = bottomToolbar.layer {
            layer.backgroundColor = NSColor.secondarySystemFill.cgColor
        }
        let topToolbar = NSView(frame: NSRect(x: 0, y: bounds.height - 44.0,
                                              width: bounds.width, height: 44.0))
        topToolbar.wantsLayer = true
        if let layer = topToolbar.layer {
            layer.backgroundColor = NSColor.secondarySystemFill.cgColor
        }

        topToolbar.translatesAutoresizingMaskIntoConstraints = false
        bottomToolbar.translatesAutoresizingMaskIntoConstraints = false
        addSubview(topToolbar)
        addSubview(bottomToolbar)

        addConstraints([
            topToolbar.heightAnchor.constraint(equalToConstant: 44),
            bottomToolbar.heightAnchor.constraint(equalToConstant: 44),
            NSLayoutConstraint(item: topToolbar, attribute: .top, relatedBy: .equal,
                               toItem: self, attribute: .top, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: topToolbar, attribute: .leading, relatedBy: .equal,
                               toItem: self, attribute: .leading, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: topToolbar, attribute: .trailing, relatedBy: .equal,
                               toItem: self, attribute: .trailing, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: bottomToolbar, attribute: .bottom, relatedBy: .equal,
                               toItem: self, attribute: .bottom, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: bottomToolbar, attribute: .leading, relatedBy: .equal,
                               toItem: self, attribute: .leading, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: bottomToolbar, attribute: .trailing, relatedBy: .equal,
                               toItem: self, attribute: .trailing, multiplier: 1.0, constant: 0),
        ])

        separationSlider = NSSlider(value: 0.5, minValue: 0, maxValue: 1,
                                    target: self, action: #selector(separationSliderValueDidChange(_:)))
        separationSlider.translatesAutoresizingMaskIntoConstraints = false
        bottomToolbar.addSubview(separationSlider)
        bottomToolbar.addConstraint(.init(item: separationSlider!, attribute: .width, relatedBy: .equal,
                                          toItem: bottomToolbar, attribute: .width, multiplier: 0.8, constant: 0.0))
        bottomToolbar.addConstraint(.init(item: separationSlider!, attribute: .centerX, relatedBy: .equal,
                                          toItem: bottomToolbar, attribute: .centerX, multiplier: 1.0, constant: 0.0))
        bottomToolbar.addConstraint(.init(item: separationSlider!, attribute: .centerY, relatedBy: .equal,
                                          toItem: bottomToolbar, attribute: .centerY, multiplier: 1.0, constant: 0.0))

        channelLabel = NSTextField(labelWithString: "<layer name>")
        channelLabel.font = NSFont.labelFont(ofSize: 14.0)
        channelLabel.textColor = NSColor.lightGray
        shapeLabel = NSTextField(labelWithString: "<layer shape>")
        shapeLabel.font = NSFont.labelFont(ofSize: 12.0)
        shapeLabel.textColor = NSColor.gray

        channelLabel.translatesAutoresizingMaskIntoConstraints = false
        shapeLabel.translatesAutoresizingMaskIntoConstraints = false

        topToolbar.addSubview(channelLabel)
        topToolbar.addSubview(shapeLabel)

        topToolbar.addConstraints([
            NSLayoutConstraint(item: channelLabel!, attribute: .centerY, relatedBy: .equal,
                               toItem: topToolbar, attribute: .centerY, multiplier: 1.0, constant: 0),
            NSLayoutConstraint(item: channelLabel!, attribute: .firstBaseline, relatedBy: .equal,
                               toItem: shapeLabel, attribute: .firstBaseline, multiplier: 1.0, constant: 0)
        ])

        topToolbar.addConstraints([
            channelLabel.leadingAnchor.constraint(equalToSystemSpacingAfter: topToolbar.leadingAnchor, multiplier: 1.0),
            shapeLabel.leadingAnchor.constraint(equalToSystemSpacingAfter: channelLabel.trailingAnchor, multiplier: 1.0)
        ])
    }

    private func buildScene() {
        while !sceneRoot.childNodes.isEmpty {
            sceneRoot.childNodes[0].removeFromParentNode()
        }
        planeNodes.removeAll()
        selectedPlaneIndex = nil

        guard let data else { return }

        let slices = data.shape[1], rows = data.shape[2], columns = data.shape[3]
        let tensorValues = try! data.floatValues()
        let minValue = tensorValues.min()!
        let maxValue = tensorValues.max()!
        for slice in 0..<slices {
            let valuesPerImage = columns * rows
            let activationsForSlice = (0..<valuesPerImage).map { pixel in
                tensorValues[valuesPerImage * slice + pixel]
            }
            let image = ValueGridRenderer.makeGridImage(values: Array(activationsForSlice),
                                                        valueRange: minValue...maxValue,
                                                        columns: columns, rows: rows,
                                                        imageWidth: 256, imageHeight: 256, cellShape: .rectangle)

            let planeGeom = SCNPlane(width: 1.0, height: 1.0)
            let planeMaterial = {
                let scnMaterial = SCNMaterial()
                scnMaterial.diffuse.contents = NSColor.black
                scnMaterial.emission.contents = image
                scnMaterial.blendMode = .add
                scnMaterial.isDoubleSided = true
                return scnMaterial
            }()
            planeGeom.firstMaterial = planeMaterial
            let planeNode = SCNNode(geometry: planeGeom)
            planeNode.categoryBitMask = layerPlaneHitCategory
            planeNode.name = "channel-\(slice)"

            sceneRoot.addChildNode(planeNode)
            planeNodes.append(planeNode)

            distributePlanes()
        }
    }

    private func distributePlanes() {
        let effectiveSeparation = max(0.01, planeSeparation * 0.25)

        let slices = CGFloat(planeNodes.count)

        let zSpan = effectiveSeparation * (slices - 1)
        let zMin = -zSpan * 0.5, zMax = zSpan * 0.5

        for (slice, planeNode) in planeNodes.enumerated() {
            let z = remap(value: CGFloat(slice), from: 0...(slices-1), to: zMin...zMax)
            planeNode.position = SCNVector3(x: 0, y: 0, z: z)
        }
    }

    override func mouseMoved(with event: NSEvent) {
        super.mouseMoved(with: event)

        guard event.buttonMask.isEmpty else { return } // No select when dragging

        let point = convert(event.locationInWindow, from: nil)
        let hitTest = hitTest(point, options: [
            SCNHitTestOption.categoryBitMask : layerPlaneHitCategory,
            .searchMode : SCNHitTestSearchMode.closest.rawValue,
            .backFaceCulling : false
        ])

        if let closestHit = hitTest.first {
            let hoveredNode = closestHit.node
            didHoverNode(hoveredNode)
        } else {
            selectedPlaneIndex = nil
            updatePlaneSelection()
        }
    }

    private func didHoverNode(_ node: SCNNode) {
        if let name = node.name, let hyphen = name.firstIndex(of: "-") {
            if let index = Int(name[name.index(hyphen, offsetBy: 1)..<name.endIndex]) {
                selectedPlaneIndex = index
                updatePlaneSelection()
            }
        }
    }

    private func updatePlaneSelection() {
        for (index, plane) in planeNodes.enumerated() {
            if let selectedPlaneIndex {
                plane.opacity = (index == selectedPlaneIndex) ? 1.0 : 0.3
            } else {
                plane.opacity = 1.0
            }
        }
    }

    @objc
    func separationSliderValueDidChange(_ sender: Any?) {
        if let slider = sender as? NSSlider {
            planeSeparation = slider.doubleValue
            distributePlanes()
        }
    }
}
