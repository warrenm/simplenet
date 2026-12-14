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
import MetalPerformanceShadersGraph

enum RuntimeError: Error {
    case fileNotFound
}

class RootViewController: NSViewController, DigitCanvasViewDelegate, NetworkOverviewViewDelegate {
    let mtlDevice: MTLDevice
    let mpsDevice: MPSGraphDevice
    var runner: ModelRunner!

    private var inputValues = [Float](repeating: 0.0, count: 784)
    private let inputShape: TensorShape = [1, 1, 28, 28]
    private var selectedLayerIndex: Int?

    private var alert: NSAlert?
    private var networkView: NetworkOverviewView!
    private var digitCanvasView: DigitCanvasView!
    private var activationSceneView: ActivationSceneView!
    private var digitProbabilityView: DigitProbabilitiesView!

    required init?(coder: NSCoder) {
        mtlDevice = MTLCreateSystemDefaultDevice()!
        mpsDevice = MPSGraphDevice(mtlDevice: mtlDevice)

        super.init(coder: coder)
    }

    override func viewDidLoad() {
        do {
            guard let modelURL = Bundle.main.url(forResource: "simplenet-slim-mnist", withExtension: "safetensors") else {
                throw RuntimeError.fileNotFound
            }
            self.runner = try ModelRunner(device: mpsDevice, configuration: .init(), inputShape: inputShape, modelURL: modelURL)
        } catch {
            self.alert = NSAlert(error: error)
            return
        }

        let verticalStack = NSStackView(frame: self.view.bounds)

        let networkScrollView = NSScrollView(frame: CGRectMake(0, 0, self.view.bounds.width, 140.0))
        networkScrollView.translatesAutoresizingMaskIntoConstraints = false
        networkScrollView.hasVerticalScroller = false
        networkScrollView.hasHorizontalScroller = true
        networkScrollView.autohidesScrollers = true
        networkScrollView.borderType = .noBorder
        networkScrollView.addConstraint(NSLayoutConstraint(item: networkScrollView, attribute: .height, relatedBy: .equal,
                                                           toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 140.0))

        let inputLayer = NetworkLayerDescriptor(name: "Input", shape: inputShape, selectable: false)
        let networkLayers = [inputLayer] + runner.layers.map { layer in
            NetworkLayerDescriptor(name: layer.name,
                                   shape: layer.activationShape,
                                   selectable: true)
        }
        networkView = NetworkOverviewView(layers: networkLayers)
        networkView.delegate = self

        networkScrollView.documentView = networkView

        let inferenceStackView = NSStackView(frame: .zero)

        let digitEntryStack = NSStackView(frame: .zero)

        let digitEntryTitle = NSTextField(labelWithString: "Draw or select a digit")
        digitEntryTitle.alignment = .left

        let canvasContainer = NSView(frame: NSRect(x: 0, y: 0, width: 272, height: 256))
        digitCanvasView = DigitCanvasView(frame: CGRectMake(8, 0, 256, 256))
        digitCanvasView.constrainSize(toFixedSize: NSSize(width: 256, height: 256))
        digitCanvasView.delegate = self
        if let canvasLayer = digitCanvasView.layer {
            canvasLayer.cornerRadius = 8.0
        }
        canvasContainer.constrainSize(toFixedSize: NSSize(width: 272, height: 256))
        canvasContainer.addSubview(digitCanvasView)

        let digitPresetView = NSGridView()

        let clearImage = NSImage(systemSymbolName: "xmark", accessibilityDescription: "Clear")!
            .withSymbolConfiguration(.init(pointSize: 18, weight: .bold, scale: .medium))!
        let clearButton = NSButton(image: clearImage, target: digitCanvasView, action: #selector(digitCanvasView.clearCanvas(_:)))
        clearButton.bezelStyle = .circular
        clearButton.constrainSize(toFixedSize: NSSize(width: 65, height: 65))

        let gridCellSize: CGFloat = 72.0
        let digitRow0Views: [DigitButton] = [
            DigitButton(digit: 0, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 1, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 2, target: self, action: #selector(loadExemplar(_:)))
        ]
        let digitRow1Views: [DigitButton] = [
            DigitButton(digit: 3, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 4, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 5, target: self, action: #selector(loadExemplar(_:)))
        ]
        let digitRow2Views: [DigitButton] = [
            DigitButton(digit: 6, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 7, target: self, action: #selector(loadExemplar(_:))),
            DigitButton(digit: 8, target: self, action: #selector(loadExemplar(_:)))
        ]
        let digitRow3Views: [NSView] = [
            DigitButton(digit: 9, target: self, action: #selector(loadExemplar(_:))),
            NSView(frame: .zero),
            clearButton
        ]
        digitPresetView.addRow(with: digitRow0Views)
        digitPresetView.row(at: 0).height = gridCellSize
        digitPresetView.addRow(with: digitRow1Views)
        digitPresetView.row(at: 1).height = gridCellSize
        digitPresetView.addRow(with: digitRow2Views)
        digitPresetView.row(at: 2).height = gridCellSize
        digitPresetView.addRow(with: digitRow3Views)
        digitPresetView.row(at: 3).height = gridCellSize

        digitPresetView.column(at: 0).width = gridCellSize
        digitPresetView.column(at: 1).width = gridCellSize
        digitPresetView.column(at: 2).width = gridCellSize

        digitEntryStack.orientation = .vertical
        digitEntryStack.addView(canvasContainer, in: .top)
        digitEntryStack.addView(digitEntryTitle, in: .top)
        digitEntryStack.addView(digitPresetView, in: .top)

        activationSceneView = ActivationSceneView(frame: NSRect(origin: .zero, size: .init(width: 400, height: 400)), options: nil)
        activationSceneView.translatesAutoresizingMaskIntoConstraints = false
        activationSceneView.setContentHuggingPriority(.defaultLow, for: .horizontal)
        activationSceneView.setContentHuggingPriority(.defaultLow, for: .vertical)
        activationSceneView.addConstraints([
            NSLayoutConstraint(item: activationSceneView!, attribute: .width, relatedBy: .greaterThanOrEqual,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 400),
            NSLayoutConstraint(item: activationSceneView!, attribute: .height, relatedBy: .greaterThanOrEqual,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 400),
        ])

        digitProbabilityView = DigitProbabilitiesView(frame: NSRect(origin: .zero, size: CGSize(width: 75, height: 440)))
        digitProbabilityView.translatesAutoresizingMaskIntoConstraints = false
        digitProbabilityView.addConstraints([
            NSLayoutConstraint(item: digitProbabilityView!, attribute: .width, relatedBy: .equal,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 75),
            NSLayoutConstraint(item: digitProbabilityView!, attribute: .height, relatedBy: .greaterThanOrEqual,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 440)
        ])

        inferenceStackView.orientation = .horizontal
        inferenceStackView.alignment = .top
        inferenceStackView.distribution = .fill
        inferenceStackView.spacing = 0.0
        inferenceStackView.addArrangedSubview(digitEntryStack)
        inferenceStackView.addArrangedSubview(activationSceneView)
        inferenceStackView.addArrangedSubview(digitProbabilityView)
        activationSceneView.heightAnchor.constraint(equalTo: inferenceStackView.heightAnchor).isActive = true

        inferenceStackView.translatesAutoresizingMaskIntoConstraints = false
        inferenceStackView.addConstraint(NSLayoutConstraint(item: inferenceStackView, attribute: .height, relatedBy: .greaterThanOrEqual,
                                                            toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: 400))

        verticalStack.orientation = .vertical
        verticalStack.alignment = .leading
        verticalStack.distribution = .fill
        verticalStack.addView(networkScrollView, in: .top)
        verticalStack.addView(inferenceStackView, in: .top)
        inferenceStackView.widthAnchor.constraint(equalTo: verticalStack.widthAnchor).isActive = true
        self.view.addSubview(verticalStack)
        self.view.addConstraints(NSLayoutConstraint.constraints(withVisualFormat: "|[vs]|", metrics: nil, views: ["vs" : verticalStack]))
        self.view.addConstraints(NSLayoutConstraint.constraints(withVisualFormat: "V:|[vs]|", metrics: nil, views: ["vs" : verticalStack]))
        verticalStack.translatesAutoresizingMaskIntoConstraints = false

        super.viewDidLoad()

        digitCanvasView.loadExample(values: mnistExemplars[3], shape: inputShape)
        networkView.selectLayer(at: 0)
    }

    override func viewDidAppear() {
        super.viewDidAppear()

        if let alert {
            alert.runModal()
            self.alert = nil
        }
    }

    @objc
    func loadExemplar(_ sender: NSView?) {
        if let digit = sender?.tag, digit >= 0, digit <= 9 {
            digitCanvasView.loadExample(values: mnistExemplars[digit], shape: inputShape)
        }
    }

    func digitCanvasView(_ view: DigitCanvasView, canvasDidChange values: [UInt8], columns: Int, rows: Int) {
        inputValues = values.map { (Float($0) / 255.0 - trainingSetMean) / trainingSetStd }
        runInference()
    }

    func networkOverviewView(_ view: NetworkOverviewView, selectedLayerDidChange index: Int?) {
        selectedLayerIndex = index
        runInference()
    }

    func runInference() {
        let input = MPSGraphTensorData(device: mpsDevice, data: inputValues.data, shape: inputShape.numbers, dataType: .float32)
        //let startTime = CACurrentMediaTime()
        let result = runner.inferDigitProbabilities(InferenceQuery(input: input, activationLayerIndex: selectedLayerIndex))
        //print("Inference took \((CACurrentMediaTime() - startTime) * 1000)ms")
        digitProbabilityView.probabilities = result.probabilities[0]
        activationSceneView.data = result.activations

        if let selectedLayerIndex {
            activationSceneView.setLayerName(runner.net.layers[selectedLayerIndex].name, shape: result.activations?.shape)
        } else {
            activationSceneView.setLayerName(nil, shape: nil)
        }
    }
}
