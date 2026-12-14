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

public enum ModelError: Error {
    case invalidParameter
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

public struct OptimizableParameter {
    public let parameter: TrainableParameter
    public let history: NamedVariable
}

public struct ParameterDescriptor {
    public let name: String
    public let shape: TensorShape
    public let dataType: MPSDataType
}

public enum BatchNormalization {
    public static let epsilon: Float = 1e-5
}

public struct BatchNormalizationParameters<T> {
    public let gamma: T
    public let beta: T
    public let meanAccumulator: T
    public let varianceAccumulator: T
    public let statisticsWeight: T

    public func map<U>(_ transform: (T) throws -> U) rethrows -> BatchNormalizationParameters<U> {
        .init(gamma: try transform(gamma),
              beta: try transform(beta),
              meanAccumulator: try transform(meanAccumulator),
              varianceAccumulator: try transform(varianceAccumulator),
              statisticsWeight: try transform(statisticsWeight))
    }
}

public struct ConvolutionParameters<T> {
    public let weights: T
    public let bias: T
    public let normalization: BatchNormalizationParameters<T>?

    public func map<U>(_ transform: (T) throws -> U) rethrows -> ConvolutionParameters<U> {
        .init(weights: try transform(weights),
              bias: try transform(bias),
              normalization: try normalization?.map(transform))
    }
}

extension ConvolutionParameters where T == TensorData {
    public func foldingBatchNormalization(epsilon normalizationEpsilon: Float) throws -> Self {
        guard let normalization else { return self }

        let weight = try normalization.statisticsWeight.floatValues()[0]
        guard weight.isFinite && weight >= 0 else {
            throw ModelError.invalidParameter
        }

        let outputChannels = weights.shape[3]

        let means = try normalization.meanAccumulator.floatValues()
        let variances = try normalization.varianceAccumulator.floatValues()
        let gamma = try normalization.gamma.floatValues()
        let beta = try normalization.beta.floatValues()
        var bias = try bias.floatValues()
        var weights = try weights.floatValues()

        for c in 0..<outputChannels {
            // Match divisionNoNaN for a checkpoint with no accumulated statistics.
            let mean = weight == 0 ? 0 : means[c] / weight
            let variance = weight == 0 ? 0 : variances[c] / weight
            guard mean.isFinite && variance.isFinite && variance >= 0 else {
                throw ModelError.invalidParameter
            }
            let scale = gamma[c] / sqrt(variance + normalizationEpsilon)
            bias[c] = (bias[c] - mean) * scale + beta[c]
            for i in stride(from: c, to: weights.count, by: outputChannels) {
                weights[i] *= scale
            }
        }

        return Self(weights: TensorData(weights, shape: self.weights.shape),
                    bias: TensorData(bias, shape: self.bias.shape),
                    normalization: nil)
    }
}

public struct ClassifierParameters<T> {
    public let weights: T
    public let bias: T

    public func map<U>(_ transform: (T) throws -> U) rethrows -> ClassifierParameters<U> {
        .init(weights: try transform(weights), bias: try transform(bias))
    }
}

public struct SimpleNetParameters<T> {
    public let convolutions: [ConvolutionParameters<T>]
    public let classifier: ClassifierParameters<T>
}

extension SimpleNetParameters {
    public func map<U>(_ transform: (T) throws -> U) rethrows -> SimpleNetParameters<U> {
        try .init(convolutions: convolutions.map { try $0.map(transform) },
                  classifier: classifier.map(transform))
    }
}

extension SimpleNetParameters where T == TensorData {
    public func foldingBatchNormalization(epsilon: Float = BatchNormalization.epsilon) throws -> Self {
        return try .init(convolutions: convolutions.map { try $0.foldingBatchNormalization(epsilon: epsilon) },
                         classifier: classifier)
    }
}

extension SimpleNetParameters where T == TensorData {
    func converted(to dataType: MPSDataType) throws -> SimpleNetParameters<TensorData> {
        try map { try $0.converted(to: dataType) }
    }

    func constants(in graph: MPSGraph) -> SimpleNetParameters<MPSGraphTensor> {
        map { tensor in
            graph.constant(tensor.data, shape: tensor.shape.numbers, dataType: tensor.dataType)
        }
    }

    func variables(in graph: MPSGraph) -> SimpleNetParameters<MPSGraphTensor> {
        map { tensor in
            graph.variable(with: tensor.data, shape: tensor.shape.numbers, dataType: tensor.dataType, name: nil)
        }
    }
}
