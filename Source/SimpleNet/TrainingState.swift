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

public enum SnapshotError: Error {
    case duplicateOrReservedName(String)
    case unsupportedType(String)
    case missingResult(String)
}

public struct TrainingState {
    public let parameters: GraphParameters
    public let optimizableParameters: [OptimizableParameter]
    public let statisticsVariables: [NamedVariable]

    public var trainableParameters: [TrainableParameter] {
        optimizableParameters.map(\.parameter)
    }

    public var checkpointVariables: [NamedVariable] {
        trainableParameters.map(\.variable)
            + statisticsVariables
            + optimizableParameters.map(\.history)
    }
}

extension TrainingState {
    public init(net: SimpleNet, modelParameters: ModelParameters, checkpoint: TensorArchive?, graph: MPSGraph) throws {
        let variables = modelParameters.variables(in: graph)
        let trainables = net.trainableParameters(for: variables)
        let statistics = net.statisticsVariables(for: variables)
        let optimizableParameters = try trainables.map { parameter in
            let name = "\(parameter.variable.name).history"
            let tensor = parameter.variable.tensor
            let shape = TensorShape(tensor.shape!)
            let initialHistory: TensorData
            if let checkpoint {
                guard let saved = checkpoint.tensors[name] else {
                    throw ArchiveError.missingTensor(name)
                }
                guard saved.shape == shape else { throw ArchiveError.shapeMismatch(name) }
                guard saved.dataType == .float32 else { throw ArchiveError.typeMismatch(name) }
                initialHistory = saved
            } else {
                let count = shape.reduce(1, *)
                initialHistory = TensorData([Float](repeating: 0, count: count), shape: shape)
            }
            let history = graph.variable(with: initialHistory.data, shape: shape.numbers, dataType: .float32, name: name)
            return OptimizableParameter(parameter: parameter, history: .init(name: name, tensor: history))
        }

        self.parameters = variables
        self.optimizableParameters = optimizableParameters
        self.statisticsVariables = statistics
    }

    public func snapshot(from graph: MPSGraph, commandQueue: MTLCommandQueue, metadata: [String: String]) throws -> TensorArchive {
        let variables = checkpointVariables

        var usedNames = Set<String>()
        for variable in variables {
            guard usedNames.insert(variable.name).inserted else {
                throw SnapshotError.duplicateOrReservedName(variable.name)
            }
            guard variable.tensor.dataType == .float32 else {
                throw SnapshotError.unsupportedType(variable.name)
            }
        }

        let results: [MPSGraphTensor: MPSGraphTensorData]
        if variables.isEmpty {
            results = [:]
        } else {
            results = graph.run(with: commandQueue,
                                feeds: [:],
                                targetTensors: variables.map(\.tensor),
                                targetOperations: nil
            )
        }

        let tensors = try variables.map { variable in
            guard let result = results[variable.tensor] else {
                throw SnapshotError.missingResult(variable.name)
            }

            let shape = result.shape.map(\.intValue)
            var values = [Float](repeating: 0, count: shape.reduce(1, *))

            if !values.isEmpty {
                values.withUnsafeMutableBufferPointer {
                    result.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil)
                }
            }

            return TensorData(values, shape: .init(shape))
        }

        return TensorArchive(tensors: .init(uniqueKeysWithValues: zip(variables.map(\.name), tensors)), metadata: metadata)
    }
}
