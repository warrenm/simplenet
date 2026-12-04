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

import MetalPerformanceShadersGraph

public struct InferenceQuery {
    public let input: MPSGraphTensorData
    public let activationLayerIndex: Int?

    public init(input: MPSGraphTensorData, activationLayerIndex: Int?) {
        self.input = input
        self.activationLayerIndex = activationLayerIndex
    }
}

public struct InferenceResult {
    public let probabilities: [[Float]]
    public let activations: PackedFloatTensor?
}

public class ModelRunner {
    public enum ModelError : Error {
        case variableNameMismatch
        case tensorMismatch(_ variableName: String)
    }

    public let graph: MPSGraph
    public let commandQueue: MTLCommandQueue
    public let net: SimpleNet

    private let inference: NetworkOutput
    private let probabilities: MPSGraphTensor
    private let inputPlaceholder: MPSGraphTensor

    public init(device: MPSGraphDevice, inputShape: TensorShape, modelURL: URL) throws {
        commandQueue = device.metalDevice!.makeCommandQueue()!
        graph = MPSGraph()
        net = SimpleNet(graph: graph)

        inputPlaceholder = graph.placeholder(shape: inputShape.numbers, dataType: .float32, name: "images")

        inference = net.forward(inputPlaceholder, mode: .inference)
        probabilities = graph.softMax(with: inference.tensor, axis: 1, name: nil)

        try loadModel(modelURL)
    }

    private func loadModel(_ url: URL) throws {
        let restoredCheckpoint = try Safetensors(graph: graph, commandQueue: commandQueue).read(url: url)
        let restoredVariables = restoredCheckpoint.0

        let variables = net.checkpointVariables

        let expectedVariableNames = Set<String>(variables.map(\.name))
        let loadedVariableNames = Set<String>(restoredVariables.map(\.name))

        if expectedVariableNames.intersection(loadedVariableNames) != expectedVariableNames {
            throw ModelError.variableNameMismatch
        }

        let restoredByName = Dictionary(
            uniqueKeysWithValues: restoredVariables.map {
                ($0.name, $0.tensor)
            }
        )

        let restoreOperations = try variables.map { variable in
            guard let source = restoredByName[variable.name] else {
                throw ModelError.variableNameMismatch
            }

            let destination = variable.tensor
            guard source.shape == destination.shape, source.dataType == destination.dataType else {
                throw ModelError.tensorMismatch(variable.name)
            }

            return graph.assign(destination, tensor: source, name: nil)
        }

        _ = graph.run(with: commandQueue, feeds: [:], targetTensors: [], targetOperations: restoreOperations)
    }

    public func inferDigitProbabilities(_ query: InferenceQuery) -> InferenceResult {
        let images = query.input
        precondition(images.shape == inputPlaceholder.shape, "Inference batches must match the model runner's input shape")

        let exampleCount = images.shape[0].intValue
        var targets = [probabilities]
        if let activationLayerIndex = query.activationLayerIndex {
            targets.append(net.layers[activationLayerIndex].activation)
        }
        let results = graph.run(with: commandQueue, feeds: [inputPlaceholder: images], targetTensors: targets, targetOperations: nil)
        let values = readResult(probabilities, from: results, name: "probabilities", expectedShape: [exampleCount, net.classCount])
        let probabilities = (0..<exampleCount).map { example in
            let startIndex = example * net.classCount
            return Array(values[startIndex..<(startIndex + net.classCount)])
        }

        var activations: PackedFloatTensor?
        if targets.count == 2 {
            let activationShape = TensorShape(net.layers[query.activationLayerIndex!].activation.shape!)
            let activationValues = readResult(targets[1], from: results, name: "activations",
                                              expectedShape: activationShape)
            activations = .init(values: activationValues, shape: activationShape)
        }

        return .init(probabilities: probabilities, activations: activations)
    }
}
