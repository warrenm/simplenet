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

public enum WeightInitializationMode {
    case xavier
    case gaussian(stdDev: Float)
}

public struct ConvolutionLayerDescriptor {
    public var name: String
    public var inputChannels: Int
    public var outputChannels: Int
    public var kernelSize: Int = 3
    public var kernelPadding: Int = 1
    public var initialization: WeightInitializationMode = .xavier
    public var batchNormalization: Bool = true
}

public struct NamedVariable {
    public let name: String
    public let tensor: MPSGraphTensor
}

public struct TrainableParameter {
    public let variable: NamedVariable
    public let learningRateMultiplier: Double
    public let decayMultiplier: Double
}

public class ConvolutionLayer {
    public let graph: MPSGraph
    public let name: String
    public let inputChannels: Int
    public let outputChannels: Int
    public let kernelPadding: Int
    public let enableBatchNormalization: Bool

    public let weights: MPSGraphTensor
    public let bias: MPSGraphTensor
    public let gamma: MPSGraphTensor
    public let beta: MPSGraphTensor
    public var activation: MPSGraphTensor!
    public let trainableParameters: [TrainableParameter]

    public let decayFactor = 0.95
    private let normalizationEpsilon: Float = 1e-5
    private let meanAccumulator: MPSGraphTensor
    private let varianceAccumulator: MPSGraphTensor
    private let statisticsWeight: MPSGraphTensor

    public init(graph: MPSGraph, descriptor: ConvolutionLayerDescriptor) {
        precondition(descriptor.inputChannels > 0 && descriptor.outputChannels > 0)
        self.graph = graph
        self.name = descriptor.name
        self.inputChannels = descriptor.inputChannels
        self.outputChannels = descriptor.outputChannels
        let kernelWidth = descriptor.kernelSize
        let kernelHeight = descriptor.kernelSize
        self.kernelPadding = descriptor.kernelPadding
        self.enableBatchNormalization = descriptor.batchNormalization

        var kernelWeights: [Float] = []
        switch descriptor.initialization {
        case .xavier:
            let fanIn = kernelWidth * kernelHeight * inputChannels
            let limit = sqrt(3.0 / Float(fanIn))
            let weightCount = fanIn * outputChannels
            kernelWeights = (0..<weightCount).map { _ in
                Float.random(in: -limit...limit)
            }
        case .gaussian(let stdDev):
            let fanIn = kernelWidth * kernelHeight * inputChannels
            let weightCount = fanIn * outputChannels
            kernelWeights = (0..<weightCount).map { _ in
                let u1 = 1.0 - Double.random(in: 0.0..<1.0)
                let u2 = Double.random(in: 0.0..<1.0)

                let standardNormal =
                sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)

                return stdDev * Float(standardNormal)
            }
        }

        let kernelShape = [kernelHeight, kernelWidth, inputChannels, outputChannels].shape
        let kernelData = Data(bytes: kernelWeights, count: MemoryLayout<Float>.stride * kernelWeights.count)
        self.weights = graph.variable(with: kernelData, shape: kernelShape, dataType: .float32, name: "\(name).weights")

        let biasShape = [ 1, 1, 1, outputChannels ].shape
        var biasValues = [Float](repeating: 0.0, count: outputChannels)
        let biasData = Data(bytes: &biasValues, count: MemoryLayout<Float>.stride * outputChannels)
        self.bias = graph.variable(with: biasData, shape: biasShape, dataType: .float32, name: "\(name).bias")

        let parameterShape = [1, 1, 1, outputChannels].shape
        let gammaValues = [Float](repeating: 1.0, count: outputChannels)
        self.gamma = graph.variable(with: gammaValues.data, shape: parameterShape, dataType: .float32, name: "\(name).gamma")

        let betaValues = [Float](repeating: 0.0, count: outputChannels)
        self.beta = graph.variable(with: betaValues.data, shape: parameterShape, dataType: .float32, name: "\(name).beta")

        let initialStatsValues = [Float](repeating: 0.0, count: outputChannels)
        let statsShape = [1, 1, 1, outputChannels].shape
        self.meanAccumulator = graph.variable(with: initialStatsValues.data, shape: statsShape, dataType: .float32, name: "\(name).meanAcc")
        self.varianceAccumulator = graph.variable(with: initialStatsValues.data, shape: statsShape, dataType: .float32, name: "\(name).varAcc")

        self.statisticsWeight = graph.variable(with: Data(repeating: 0, count: 4), shape: [1, 1, 1, 1], dataType: .float32, name: "\(name).statsWeight")

        var parameters: [TrainableParameter] = [
            .init(variable: NamedVariable(name: "\(name).weights", tensor: weights), learningRateMultiplier: 1.0, decayMultiplier: 1.0),
            .init(variable: NamedVariable(name: "\(name).bias", tensor: bias),
                  learningRateMultiplier: enableBatchNormalization ? 1.0 : 2.0,
                  decayMultiplier: enableBatchNormalization ? 1.0 : 0.0),
        ]
        if enableBatchNormalization {
            parameters.append(contentsOf: [
                .init(variable: NamedVariable(name: "\(name).gamma", tensor: gamma), learningRateMultiplier: 1.0, decayMultiplier: 1.0),
                .init(variable: NamedVariable(name: "\(name).beta", tensor: beta), learningRateMultiplier: 1.0, decayMultiplier: 1.0),
            ])
        }
        trainableParameters = parameters
    }

    public var checkpointVariables: [NamedVariable] {
        var variables = trainableParameters.map {
            $0.variable
        }

        if enableBatchNormalization {
            variables += [
                .init(name: "\(name).meanAcc", tensor: meanAccumulator),
                .init(name: "\(name).varAcc", tensor: varianceAccumulator),
                .init(name: "\(name).statsWeight", tensor: statisticsWeight)
            ]
        }

        return variables
    }

    public func forward(_ input: MPSGraphTensor, mode: NetworkMode) -> NetworkOutput {
        guard let shape = input.shape?.map({ $0.intValue }) else {
            preconditionFailure("\(name): expected a statically shaped NHWC input")
        }
        precondition(shape.count == 4 && shape.allSatisfy { $0 > 0 },
                     "\(name): expected a positive, statically shaped NHWC input")
        precondition(shape[3] == inputChannels,
                     "\(name): input channel count does not match configuration")

        let pathName = "\(name).\(mode)"
        let descriptor = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1,
            dilationRateInX: 1, dilationRateInY: 1,
            groups: 1,
            paddingLeft: kernelPadding, paddingRight: kernelPadding,
            paddingTop: kernelPadding, paddingBottom: kernelPadding,
            paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .HWIO
        )!
        let convolution = graph.convolution2D(input, weights: weights, descriptor: descriptor, name: "\(pathName).conv")
        let biased = graph.addition(convolution, bias, name: "\(pathName).bias")

        let mean: MPSGraphTensor
        let variance: MPSGraphTensor
        let updates: [MPSGraphOperation]
        switch mode {
        case .training:
            let axes: [NSNumber] = [0, 1, 2] // N, H, W; preserve C.
            mean = graph.mean(of: biased, axes: axes, name: "\(pathName).mean")
            variance = graph.variance(of: biased, mean: mean, axes: axes, name: "\(pathName).variance")

            let sampleCount = shape[0] * shape[1] * shape[2]
            let correction = sampleCount > 1 ? Double(sampleCount) / Double(sampleCount - 1) : 1
            updates = makeStatisticsUpdates(mean: mean, variance: variance, correction: correction)

        case .inference:
            mean = graph.divisionNoNaN(meanAccumulator, statisticsWeight, name: "\(pathName).mean")
            variance = graph.divisionNoNaN(varianceAccumulator, statisticsWeight, name: "\(pathName).variance")
            updates = []
        }

        let normalized = graph.normalize(biased, mean: mean, variance: variance,
                                          gamma: gamma, beta: beta,
                                          epsilon: normalizationEpsilon, name: "\(pathName).normalize")
        activation = graph.reLU(with: enableBatchNormalization ? normalized : biased, name: "\(pathName).reLU")
        return NetworkOutput(tensor: activation, statisticsUpdates: enableBatchNormalization ? updates : [])
    }

    private func makeStatisticsUpdates(mean: MPSGraphTensor, variance: MPSGraphTensor,
                                       correction: Double) -> [MPSGraphOperation] {

        // nextMeanAccumulator = 0.95 × meanAccumulator + batchMean
        let decayTensor = graph.constant(decayFactor, dataType: .float32)
        let decayedMean = graph.multiplication(meanAccumulator, decayTensor, name: nil)
        let nextMean = graph.addition(decayedMean, mean, name: nil)
        let updateMean = graph.assign(meanAccumulator, tensor: nextMean, name: "\(name).updateMean")

        // nextVarianceAccumulator = 0.95 × varianceAccumulator + correction × batchVariance
        let correctionTensor = graph.constant(correction, dataType: .float32)
        let decayedVariance = graph.multiplication(varianceAccumulator, decayTensor, name: nil)
        let correctedVariance = graph.multiplication(variance, correctionTensor, name: nil)
        let nextVariance = graph.addition(decayedVariance, correctedVariance, name: nil)
        let updateVariance = graph.assign(varianceAccumulator, tensor: nextVariance, name: "\(name).updateVariance")

        //nextStatisticsWeight = 0.95 × statisticsWeight + 1
        let unity = graph.constant(1.0, dataType: .float32)
        let decayedWeight = graph.multiplication(statisticsWeight, decayTensor, name: nil)
        let nextStatsWeight = graph.addition(decayedWeight, unity, name: nil)
        let updateStatisticsWeight = graph.assign(statisticsWeight, tensor: nextStatsWeight, name: "\(name).updateStatsWeight")

        return [updateMean, updateVariance, updateStatisticsWeight]
    }
}
