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
    public let tensor: MPSGraphTensor
    public let statisticsUpdates: [MPSGraphOperation]
}

public struct PackedFloatTensor {
    public var values: [Float]
    public let shape: TensorShape
}

public class SimpleNet {
    public let graph: MPSGraph
    public let inputChannels: Int
    public let classCount = 10 // mNIST-specific: 10 digits to recognize
    public let trainableParameters: [TrainableParameter]
    private let featureCount = 64
    public let layers: [ConvolutionLayer]
    private let poolAfter: Set<String>
    private let classifierWeights: MPSGraphTensor
    private let classifierBias: MPSGraphTensor

    public init(graph: MPSGraph, inputChannels: Int = 1) {
        self.graph = graph
        self.inputChannels = inputChannels

        let layerDescs: [ConvolutionLayerDescriptor] = [
            .init(name:"conv1",   inputChannels: inputChannels, outputChannels: 64),
            .init(name:"conv1_0", inputChannels: 64,  outputChannels: 32),
            .init(name:"conv2",   inputChannels: 32,  outputChannels: 32, initialization: .gaussian(stdDev: 0.01)),
            .init(name:"conv2_1", inputChannels: 32,  outputChannels: 32, initialization: .gaussian(stdDev: 0.01)),
            .init(name:"conv2_2", inputChannels: 32,  outputChannels: 32, initialization: .gaussian(stdDev: 0.01)),
            .init(name:"conv3",   inputChannels: 32,  outputChannels: 32),
            .init(name:"conv4",   inputChannels: 32,  outputChannels: 64),
            .init(name:"conv4_1", inputChannels: 64,  outputChannels: 64),
            .init(name:"conv4_2", inputChannels: 64,  outputChannels: 64),
            .init(name:"conv4_0", inputChannels: 64,  outputChannels: 128),
            .init(name:"cccp4",   inputChannels: 128, outputChannels: 256, kernelSize: 1, kernelPadding: 0, batchNormalization: false),
            .init(name:"cccp5",   inputChannels: 256, outputChannels: 64, kernelSize: 1, kernelPadding: 0, batchNormalization: false),
            .init(name:"cccp6",   inputChannels: 64,  outputChannels: featureCount, batchNormalization: false)
        ]
        poolAfter = [
            "conv2_1", "conv4", "conv4_2", "cccp5", "cccp6"
        ]

        layers = layerDescs.map { desc in
            ConvolutionLayer(graph: graph, descriptor: desc)
        }

        // Xavier initialization of classifier weights
        let limit = sqrt(3.0 / Float(featureCount))
        let weightValues = (0..<(featureCount * classCount)).map { _ in
            Float.random(in: -limit...limit)
        }
        classifierWeights = graph.variable(with: weightValues.data, shape: [featureCount, classCount].shape, dataType: .float32, name: nil)

        let biasValues = [Float](repeating: 0.0, count: classCount)
        self.classifierBias = graph.variable(with: biasValues.data, shape: [classCount].shape, dataType: .float32, name: nil)

        var trainables = layers.flatMap(\.trainableParameters)
        trainables.append(.init(variable: NamedVariable(name: "classifierWeights", tensor: classifierWeights),
                                learningRateMultiplier: 1.0, decayMultiplier: 0.0))
        trainables.append(.init(variable: NamedVariable(name: "classifierBias", tensor: classifierBias),
                                learningRateMultiplier: 2.0, decayMultiplier: 0.0))
        self.trainableParameters = trainables
    }

    public var checkpointVariables: [NamedVariable] {
        var variables = layers.flatMap { layer in
            layer.checkpointVariables
        }
        variables += [
            .init(name: "classifierWeights", tensor: classifierWeights),
            .init(name: "classifierBias", tensor: classifierBias),
        ]
        return variables
    }

    private func makeMaxPooling(graph: MPSGraph, source: MPSGraphTensor, name: String?) -> MPSGraphTensor {
        let descriptor = MPSGraphPooling2DOpDescriptor(kernelWidth: 2, kernelHeight: 2,
                                                       strideInX: 2, strideInY: 2,
                                                       dilationRateInX: 1, dilationRateInY: 1,
                                                       paddingLeft: 0, paddingRight: 0,
                                                       paddingTop: 0, paddingBottom: 0,
                                                       paddingStyle: .explicit,
                                                       dataLayout: .NHWC)!
        descriptor.ceilMode = true // Round output dimensions up to match Caffe
        return graph.maxPooling2D(withSourceTensor: source, descriptor: descriptor, name: name)
    }

    public func forward(_ input: MPSGraphTensor, mode: NetworkMode) -> NetworkOutput {
        precondition(input.shape?.last?.intValue == inputChannels)

        var operations = [MPSGraphOperation]()
        var tensor = input
        for block in layers {
            let output = block.forward(tensor, mode: mode)
            operations += output.statisticsUpdates
            tensor = output.tensor
            if poolAfter.contains(block.name) {
                tensor = makeMaxPooling(graph: graph, source: tensor, name: "\(block.name).max_pool")
            }
        }

        let reshaped = graph.reshape(tensor, shape: [tensor.shape![0], 64], name: nil)
        let classified = graph.matrixMultiplication(primary: reshaped, secondary: classifierWeights, name: nil)
        let final = graph.addition(classified, classifierBias, name: nil)
        return .init(tensor: final, statisticsUpdates: operations)
    }
}
