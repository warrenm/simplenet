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
import MetalPerformanceShadersGraph

// Calculated values of mean and standard deviation of the MNIST training set.
// Learning a different training set would entail calculating these values for that set.
public let trainingSetMean: Float = 0.1306604763
public let trainingSetStd: Float  = 0.3081078039

public enum NetworkMode {
    case training
    case inference
}

public struct NetworkOutput {
    public let logits: MPSGraphTensor
    public let activations: [MPSGraphTensor]
    public let statisticsUpdates: [MPSGraphOperation]
}

public typealias ModelParameters = SimpleNetParameters<TensorData>
public typealias GraphParameters = SimpleNetParameters<MPSGraphTensor>

public struct SimpleNet {
    public let inputChannels: Int
    public let classCount = 10 // mNIST-specific: 10 digits to recognize
    public let layers: [ConvolutionLayer]
    private let featureCount = 64

    public init(inputChannels: Int = 1) {
        self.inputChannels = inputChannels

        layers = [
            .init(name:"conv1",
                  inputChannels: inputChannels,
                  outputChannels: 64),
            .init(name:"conv1_0",
                  inputChannels: 64,
                  outputChannels: 32),
            .init(name:"conv2",
                  inputChannels: 32,
                  outputChannels: 32,
                  initialization: .gaussian(stdDev: 0.01)),
            .init(name:"conv2_1",
                  inputChannels: 32,
                  outputChannels: 32,
                  initialization: .gaussian(stdDev: 0.01),
                  pooling: .max2x2),
            .init(name:"conv2_2",
                  inputChannels: 32,
                  outputChannels: 32,
                  initialization: .gaussian(stdDev: 0.01)),
            .init(name:"conv3",
                  inputChannels: 32,
                  outputChannels: 32),
            .init(name:"conv4",
                  inputChannels: 32,
                  outputChannels: 64,
                  pooling: .max2x2),
            .init(name:"conv4_1",
                  inputChannels: 64,
                  outputChannels: 64),
            .init(name:"conv4_2",
                  inputChannels: 64,
                  outputChannels: 64,
                  pooling: .max2x2),
            .init(name:"conv4_0",
                  inputChannels: 64,
                  outputChannels: 128),
            .init(name:"cccp4",
                  inputChannels: 128,
                  outputChannels: 256,
                  kernelSize: 1,
                  kernelPadding: 0,
                  batchNormalization: false),
            .init(name:"cccp5",
                  inputChannels: 256,
                  outputChannels: 64,
                  kernelSize: 1,
                  kernelPadding: 0,
                  batchNormalization: false,
                  pooling: .max2x2),
            .init(name:"cccp6",
                  inputChannels: 64,
                  outputChannels: featureCount,
                  batchNormalization: false,
                  pooling: .max2x2)
        ]
    }
}

extension SimpleNet {
    public enum ParameterKey: String {
        case classifierWeights
        case classifierBias
    }

    public func parameterName(_ key: ParameterKey) -> String {
        key.rawValue
    }

    public var parameterDescriptors: [ParameterDescriptor] {
        var result = layers.flatMap(\.parameterDescriptors)
        result.append(.init(name: parameterName(.classifierWeights), shape: [featureCount, classCount], dataType: .float32))
        result.append(.init(name: parameterName(.classifierBias), shape: [classCount], dataType: .float32))
        return result
    }
}

extension SimpleNet {
    public func initialParameters() -> ModelParameters {
        let limit = sqrt(3.0 / Float(featureCount))
        let weightValues = (0..<(featureCount * classCount)).map { _ in
            Float.random(in: -limit...limit)
        }
        let weights = TensorData(weightValues, shape: [featureCount, classCount])

        let biasValues = [Float](repeating: 0.0, count: classCount)
        let bias = TensorData(biasValues, shape: [classCount])

        return ModelParameters(convolutions: layers.map(\.initialParameters),
                               classifier: .init(weights: weights, bias: bias))
    }

    public func parameters(from archive: TensorArchive) throws -> ModelParameters {
        guard let weights = archive.tensors[parameterName(.classifierWeights)] else { throw ArchiveError.missingTensor(parameterName(.classifierWeights))}
        guard let bias = archive.tensors[parameterName(.classifierBias)] else { throw ArchiveError.missingTensor(parameterName(.classifierBias))}

        let convolutions = try layers.map({ layer in
            try layer.parameters(from: archive)
        })

        return .init(convolutions: convolutions,
                     classifier: .init(weights: weights, bias: bias))
    }

    public func forward(_ input: MPSGraphTensor, parameters: GraphParameters, mode: NetworkMode, in graph: MPSGraph) -> NetworkOutput {
        precondition(input.shape?[1].intValue == inputChannels)

        var activations = [MPSGraphTensor]()
        var operations = [MPSGraphOperation]()
        var tensor = input
        for (layer, layerParams) in zip(self.layers, parameters.convolutions) {
            let output = layer.forward(tensor, parameters: layerParams, mode: mode, in: graph)
            operations += output.statisticsUpdates
            tensor = output.tensor
            activations.append(output.activation)
        }

        let reshaped = graph.reshape(tensor, shape: [tensor.shape![0], 64], name: nil)
        let classified = graph.matrixMultiplication(primary: reshaped, secondary: parameters.classifier.weights, name: nil)
        let final = graph.addition(classified, parameters.classifier.bias, name: nil)
        return .init(logits: final, activations: activations, statisticsUpdates: operations)
    }
}

extension SimpleNet {
    public func trainableParameters(for parameters: GraphParameters) -> [TrainableParameter] {
        precondition(layers.count == parameters.convolutions.count)
        var result = zip(layers, parameters.convolutions).flatMap { layer, params in
            layer.trainableParameters(for: params)
        }
        result.append(.init(variable: .init(name: parameterName(.classifierWeights), tensor: parameters.classifier.weights),
                            learningRateMultiplier: 1.0, decayMultiplier: 0.0))
        result.append(.init(variable: .init(name: parameterName(.classifierBias), tensor: parameters.classifier.bias),
                            learningRateMultiplier: 2.0, decayMultiplier: 0.0))
        return result
    }

    public func statisticsVariables(for parameters: GraphParameters) -> [NamedVariable] {
        precondition(layers.count == parameters.convolutions.count)
        return zip(layers, parameters.convolutions).flatMap { layer, layerParams in
            layer.statisticsVariables(for: layerParams)
        }
    }
}

extension SimpleNet {
    public func modelArchive(from checkpoint: TensorArchive) throws -> TensorArchive {
        try checkpoint.selecting(parameterDescriptors)
    }
}
