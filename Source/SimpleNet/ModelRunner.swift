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

public struct InferenceConfiguration {
    public enum Precision {
        case float16
        case float32

        var dataType: MPSDataType {
            return self == .float16 ? .float16 : .float32
        }
    }

    public var precision: Precision
    public var foldBatchNormalization: Bool
    public var optimizationLevel: MPSGraphOptimization

    public init(precision: Precision = .float16,
                foldBatchNormalization: Bool = true,
                optimizationLevel: MPSGraphOptimization = .level1)
    {
        self.precision = precision
        self.foldBatchNormalization = foldBatchNormalization
        self.optimizationLevel = optimizationLevel
    }
}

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
    public let activations: TensorData?
}

public struct LayerInfo {
    public let name: String
    public let activationShape: TensorShape
}

extension MPSGraph {
    func castIfNeeded(_ tensor: MPSGraphTensor, to dataType: MPSDataType) -> MPSGraphTensor {
        if tensor.dataType == dataType { return tensor }
        return cast(tensor, to: dataType, name: nil)
    }
}

public class ModelRunner {
    public let configuration: InferenceConfiguration
    public let device: MPSGraphDevice
    public let graph: MPSGraph
    public let commandQueue: MTLCommandQueue
    public let net: SimpleNet
    public let layers: [LayerInfo]

    private let input: MPSGraphTensor
    private let probabilities: MPSGraphTensor
    private let activationTargets: [MPSGraphTensor]

    private enum InferenceTarget: Hashable {
        case probabilities
        case probabilitiesAndActivation(Int)
    }
    private var executables: [InferenceTarget: MPSGraphExecutable] = [:]

    public init(device: MPSGraphDevice, configuration: InferenceConfiguration, inputShape: TensorShape, modelURL: URL) throws {
        self.device = device
        self.configuration = configuration
        commandQueue = device.metalDevice!.makeCommandQueue()!
        net = SimpleNet()
        let graph = MPSGraph()
        let archive = try Safetensors.read(from: modelURL)
        var parameters = try net.parameters(from: archive)
        if configuration.foldBatchNormalization {
            parameters = try parameters.foldingBatchNormalization()
        }
        parameters = try parameters.converted(to: configuration.precision.dataType)
        let constants = parameters.constants(in: graph)
        input = graph.placeholder(shape: inputShape.numbers, dataType: .float32, name: "images")
        let features = graph.castIfNeeded(input, to: configuration.precision.dataType)
        let output = net.forward(features, parameters: constants, mode: .inference, in: graph)
        let scores = graph.softMax(with: output.logits, axis: 1, name: "probabilities")
        probabilities = graph.castIfNeeded(scores, to: .float32)

        layers = zip(net.layers, output.activations).map { layer, activation in
            LayerInfo(name: layer.name, activationShape: TensorShape(activation.shape!))
        }

        activationTargets = output.activations.map { graph.castIfNeeded($0, to: .float32) }

        self.graph = graph
    }

    private func targetTensors(for target: InferenceTarget) -> [MPSGraphTensor] {
        switch target {
        case .probabilities:
            return [probabilities]

        case .probabilitiesAndActivation(let index):
            return [probabilities, activationTargets[index]]
        }
    }

    public func inferDigitProbabilities(_ query: InferenceQuery) -> InferenceResult {
        let images = query.input
        precondition(images.shape == input.shape, "Inference batches must match the model runner's input shape")

        let inferenceTarget: InferenceTarget = query.activationLayerIndex.map { .probabilitiesAndActivation($0) } ?? .probabilities
        let targets = targetTensors(for: inferenceTarget)

        let executable = executable(for: inferenceTarget)
        let execDescriptor = MPSGraphExecutableExecutionDescriptor()
        execDescriptor.waitUntilCompleted = true
        let outputs = executable.run(with: commandQueue, inputs: [images], results: nil, executionDescriptor: execDescriptor)

        // Executable outputs are an array; convert them to a dictionary so we can look up tensor data by name
        let results = Dictionary(uniqueKeysWithValues: zip(executable.targetTensors!, outputs))

        let exampleCount = images.shape[0].intValue
        let values = readResult(probabilities, from: results, name: "probabilities", expectedShape: [exampleCount, net.classCount])
        let probabilities = (0..<exampleCount).map { example in
            let startIndex = example * net.classCount
            return Array(values[startIndex..<(startIndex + net.classCount)])
        }

        var activations: TensorData?
        if targets.count == 2 {
            let activationShape = TensorShape(activationTargets[query.activationLayerIndex!].shape!)
            let activationValues = readResult(targets[1], from: results, name: "activations", expectedShape: activationShape)
            activations = .init(activationValues, shape: activationShape)
        }

        return .init(probabilities: probabilities, activations: activations)
    }

    private func executable(for target: InferenceTarget) -> MPSGraphExecutable {
        if let exe = executables[target] { return exe }

        let descriptor = MPSGraphCompilationDescriptor()
        descriptor.optimizationLevel = configuration.optimizationLevel

        let inputType = MPSGraphShapedType(shape: input.shape, dataType: input.dataType)

        let exe = graph.compile(with: device,
                                feeds: [input : inputType],
                                targetTensors: targetTensors(for: target),
                                targetOperations: nil,
                                compilationDescriptor: descriptor)

        executables[target] = exe
        return exe
    }
}

extension ModelRunner {
    public enum PackageError: Error {
        case invalidPackageExtension
        case destinationExists(URL)
        case serializationFailed(URL)
    }

    public func exportPackage(to url: URL) throws {
        guard url.pathExtension == "mpsgraphpackage" else {
            throw PackageError.invalidPackageExtension
        }
        let fileManager = FileManager.default
        guard !fileManager.fileExists(atPath: url.path) else {
            throw PackageError.destinationExists(url)
        }
        try fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let executable = executable(for: .probabilities)
        let descriptor = MPSGraphExecutableSerializationDescriptor()
        descriptor.append = false
        executable.serialize(package: url, descriptor: descriptor)
        guard fileManager.fileExists(atPath: url.path) else {
            throw PackageError.serializationFailed(url)
        }
    }
}
