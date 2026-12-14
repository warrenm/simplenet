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

public enum WeightInitialization {
    case xavier
    case gaussian(stdDev: Float)
}

public enum Pooling {
    case none
    case max2x2
}

public struct ConvolutionLayer {
    public var name: String
    public var inputChannels: Int
    public var outputChannels: Int
    public var kernelSize: Int = 3
    public var kernelPadding: Int = 1
    public var initialization: WeightInitialization = .xavier
    public var batchNormalization: Bool = true
    public var pooling: Pooling = .none

    private let decayFactor = 0.95
}

public struct LayerOutput {
    let tensor: MPSGraphTensor
    let activation: MPSGraphTensor
    let statisticsUpdates: [MPSGraphOperation]

    public init(tensor: MPSGraphTensor, activation: MPSGraphTensor, statisticsUpdates: [MPSGraphOperation]) {
        self.tensor = tensor
        self.activation = activation
        self.statisticsUpdates = statisticsUpdates
    }
}

extension ConvolutionLayer {
    public enum ParameterKey: String {
        case weights
        case bias
        case gamma
        case beta
        case meanAccumulator = "meanAcc"
        case varianceAccumulator = "varAcc"
        case statisticsWeight = "statsWeight"
    }

    public func parameterName(_ key: ParameterKey) -> String {
        "\(name).\(key.rawValue)"
    }

    public var parameterDescriptors: [ParameterDescriptor] {
        func specification(_ key: ParameterKey, _ shape: TensorShape) -> ParameterDescriptor {
            .init(name: parameterName(key), shape: shape, dataType: .float32)
        }

        let kernelShape: TensorShape = [ kernelSize, kernelSize, inputChannels, outputChannels ]
        let channelShape: TensorShape = [ 1, outputChannels, 1, 1 ]
        var result = [
            specification(.weights, kernelShape),
            specification(.bias, channelShape)
        ]
        if batchNormalization {
            result += [
                specification(.gamma, channelShape),
                specification(.beta, channelShape),
                specification(.meanAccumulator, channelShape),
                specification(.varianceAccumulator, channelShape),
                specification(.statisticsWeight, [1, 1, 1, 1])
            ]
        }
        return result
    }
}

extension ConvolutionLayer {
    var initialParameters: ConvolutionParameters<TensorData> {
        var kernelWeights: [Float] = []
        switch initialization {
        case .xavier:
            let fanIn = kernelSize * kernelSize * inputChannels
            let limit = sqrt(3.0 / Float(fanIn))
            let weightCount = fanIn * outputChannels
            kernelWeights = (0..<weightCount).map { _ in
                Float.random(in: -limit...limit)
            }
        case .gaussian(let stdDev):
            let fanIn = kernelSize * kernelSize * inputChannels
            let weightCount = fanIn * outputChannels
            kernelWeights = (0..<weightCount).map { _ in
                let u1 = 1.0 - Double.random(in: 0.0..<1.0)
                let u2 = Double.random(in: 0.0..<1.0)

                let standardNormal =
                sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)

                return stdDev * Float(standardNormal)
            }
        }

        let kernelShape = TensorShape([kernelSize, kernelSize, inputChannels, outputChannels])
        let weights = TensorData(kernelWeights, shape: kernelShape)

        let biasShape = TensorShape([ 1, outputChannels, 1, 1 ])
        let biasValues = [Float](repeating: 0.0, count: outputChannels)
        let bias = TensorData(biasValues, shape: biasShape)

        let normalization: BatchNormalizationParameters<TensorData>? = {
            if batchNormalization {
                let parameterShape = TensorShape([1, outputChannels, 1, 1])
                let gammaValues = [Float](repeating: 1.0, count: outputChannels)
                let gamma = TensorData(gammaValues, shape: parameterShape)
                let betaValues = [Float](repeating: 0.0, count: outputChannels)
                let beta = TensorData(betaValues, shape: parameterShape)
                let initialStatsValues = [Float](repeating: 0.0, count: outputChannels)
                let statsShape = TensorShape([1, outputChannels, 1, 1])
                let meanAccumulator = TensorData(initialStatsValues, shape: statsShape)
                let varianceAccumulator = TensorData(initialStatsValues, shape: statsShape)
                let statisticsWeight = TensorData([Float](repeating: 0, count: 1), shape: [1, 1, 1, 1])
                return .init(gamma: gamma, beta: beta,
                             meanAccumulator: meanAccumulator, varianceAccumulator: varianceAccumulator,
                             statisticsWeight: statisticsWeight)
            } else {
                return nil
            }
        }()

        return .init(weights: weights, bias: bias, normalization: normalization)
    }

    func parameters(from archive: TensorArchive) throws -> ConvolutionParameters<TensorData> {
        guard let weights = archive.tensors[parameterName(.weights)] else { throw ArchiveError.missingTensor(parameterName(.weights))}
        guard let bias = archive.tensors[parameterName(.bias)] else { throw ArchiveError.missingTensor(parameterName(.bias))}

        let normalization: BatchNormalizationParameters<TensorData>? = try {
            if batchNormalization {
                guard let gamma = archive.tensors[parameterName(.gamma)] else { throw ArchiveError.missingTensor(parameterName(.gamma))}
                guard let beta = archive.tensors[parameterName(.beta)] else { throw ArchiveError.missingTensor(parameterName(.beta))}
                guard let meanAccumulator = archive.tensors[parameterName(.meanAccumulator)] else { throw ArchiveError.missingTensor(parameterName(.meanAccumulator))}
                guard let varianceAccumulator = archive.tensors[parameterName(.varianceAccumulator)] else { throw ArchiveError.missingTensor(parameterName(.varianceAccumulator))}
                guard let statisticsWeight = archive.tensors[parameterName(.statisticsWeight)] else { throw ArchiveError.missingTensor(parameterName(.statisticsWeight))}
                return .init(gamma: gamma, beta: beta,
                             meanAccumulator: meanAccumulator, varianceAccumulator: varianceAccumulator,
                             statisticsWeight: statisticsWeight)
            } else {
                return nil
            }
        }()

        return .init(weights: weights, bias: bias, normalization: normalization)
    }

    public func forward(_ input: MPSGraphTensor, parameters: ConvolutionParameters<MPSGraphTensor>,
                        mode: NetworkMode, in graph: MPSGraph) -> LayerOutput
    {
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1,
            dilationRateInX: 1, dilationRateInY: 1,
            groups: 1,
            paddingLeft: kernelPadding, paddingRight: kernelPadding,
            paddingTop: kernelPadding, paddingBottom: kernelPadding,
            paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .HWIO
        )!

        let convolution = graph.convolution2D(input, weights: parameters.weights, descriptor: descriptor, name: "\(name).conv")
        let biased = graph.addition(convolution, parameters.bias, name: "\(name).bias")

        var output = biased
        var updates: [MPSGraphOperation] = []
        if let normalization = parameters.normalization {
            let result = normalize(biased, parameters: normalization, mode: mode, in: graph)
            output = result.tensor
            updates = result.statisticsUpdates
        }

        let activation = graph.reLU(with: output, name: "\(name).relu")

        let result = pooling == .max2x2
            ? makeMaxPooling(graph: graph,source: activation, name: "\(name).max_pool")
            : activation

        return LayerOutput(tensor: result, activation: activation, statisticsUpdates: updates)
    }

    private func normalize(_ input: MPSGraphTensor, parameters: BatchNormalizationParameters<MPSGraphTensor>,
                           mode: NetworkMode, in graph: MPSGraph) -> LayerOutput
    {
        guard let shape = input.shape?.map({ $0.intValue }) else {
            preconditionFailure("\(name): expected a statically shaped NCHW input")
        }
        precondition(shape.count == 4 && shape.allSatisfy { $0 > 0 },
                     "\(name): expected a positive, statically shaped NCHW input")
        precondition(shape[1] == outputChannels,
                     "\(name): output channel count does not match configuration")

        let mean: MPSGraphTensor
        let variance: MPSGraphTensor
        let updates: [MPSGraphOperation]
        switch mode {
        case .training:
            let axes: [NSNumber] = [0, 2, 3]
            mean = graph.mean(of: input, axes: axes, name: "\(name).mean")
            variance = graph.variance(of: input, mean: mean, axes: axes, name: "\(name).variance")
            let sampleCount = shape[0] * shape[2] * shape[3]
            let correction = sampleCount > 1 ? Double(sampleCount) / Double(sampleCount - 1) : 1
            updates = makeStatisticsUpdates(parameters: parameters, mean: mean, variance: variance, correction: correction, in: graph)
        case .inference:
            mean = graph.divisionNoNaN(parameters.meanAccumulator, parameters.statisticsWeight, name: "\(name).mean")
            variance = graph.divisionNoNaN(parameters.varianceAccumulator, parameters.statisticsWeight, name: "\(name).variance")
            updates = []
        }

        let normalized = graph.normalize(input,
                                         mean: mean, variance: variance,
                                         gamma: parameters.gamma, beta: parameters.beta,
                                         epsilon: BatchNormalization.epsilon,
                                         name: "\(name).normalize")
        return LayerOutput(tensor: normalized, activation: normalized, statisticsUpdates: updates)
    }

    private func makeMaxPooling(graph: MPSGraph, source: MPSGraphTensor, name: String?) -> MPSGraphTensor {
        let descriptor = MPSGraphPooling2DOpDescriptor(kernelWidth: 2, kernelHeight: 2,
                                                       strideInX: 2, strideInY: 2,
                                                       dilationRateInX: 1, dilationRateInY: 1,
                                                       paddingLeft: 0, paddingRight: 0,
                                                       paddingTop: 0, paddingBottom: 0,
                                                       paddingStyle: .explicit,
                                                       dataLayout: .NCHW)!
        descriptor.ceilMode = true // Round output dimensions up to match Caffe
        return graph.maxPooling2D(withSourceTensor: source, descriptor: descriptor, name: name)
    }

    private func makeStatisticsUpdates(parameters: BatchNormalizationParameters<MPSGraphTensor>,
                                       mean: MPSGraphTensor, variance: MPSGraphTensor,
                                       correction: Double, in graph: MPSGraph) -> [MPSGraphOperation] {

        // nextMeanAccumulator = 0.95 × meanAccumulator + batchMean
        let decayTensor = graph.constant(decayFactor, dataType: .float32)
        let decayedMean = graph.multiplication(parameters.meanAccumulator, decayTensor, name: nil)
        let nextMean = graph.addition(decayedMean, mean, name: nil)
        let updateMean = graph.assign(parameters.meanAccumulator, tensor: nextMean, name: "\(name).updateMean")

        // nextVarianceAccumulator = 0.95 × varianceAccumulator + correction × batchVariance
        let correctionTensor = graph.constant(correction, dataType: .float32)
        let decayedVariance = graph.multiplication(parameters.varianceAccumulator, decayTensor, name: nil)
        let correctedVariance = graph.multiplication(variance, correctionTensor, name: nil)
        let nextVariance = graph.addition(decayedVariance, correctedVariance, name: nil)
        let updateVariance = graph.assign(parameters.varianceAccumulator, tensor: nextVariance, name: "\(name).updateVariance")

        //nextStatisticsWeight = 0.95 × statisticsWeight + 1
        let unity = graph.constant(1.0, dataType: .float32)
        let decayedWeight = graph.multiplication(parameters.statisticsWeight, decayTensor, name: nil)
        let nextStatsWeight = graph.addition(decayedWeight, unity, name: nil)
        let updateStatisticsWeight = graph.assign(parameters.statisticsWeight, tensor: nextStatsWeight, name: "\(name).updateStatsWeight")

        return [updateMean, updateVariance, updateStatisticsWeight]
    }
}

extension ConvolutionLayer {
    public func trainableParameters(for parameters: ConvolutionParameters<MPSGraphTensor>) -> [TrainableParameter] {
        func parameter(_ name: String, _ tensor: MPSGraphTensor, learningRate: Double = 1, decay: Double = 1) -> TrainableParameter {
            .init(variable: .init(name: name, tensor: tensor), learningRateMultiplier: learningRate, decayMultiplier: decay)
        }

        var result = [
            parameter(parameterName(.weights), parameters.weights),
            parameter(parameterName(.bias), parameters.bias, learningRate: batchNormalization ? 1 : 2, decay: batchNormalization ? 1 : 0),
        ]

        if let normalization = parameters.normalization {
            result.append(parameter(parameterName(.gamma), normalization.gamma))
            result.append(parameter(parameterName(.beta), normalization.beta))
        }

        return result
    }

    public func statisticsVariables(for parameters: ConvolutionParameters<MPSGraphTensor>) -> [NamedVariable] {
        guard let normalization = parameters.normalization else { return [] }

        return [
            .init(name: parameterName(.meanAccumulator), tensor: normalization.meanAccumulator),
            .init(name: parameterName(.varianceAccumulator), tensor: normalization.varianceAccumulator),
            .init(name: parameterName(.statisticsWeight), tensor: normalization.statisticsWeight)
        ]
    }
}
