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

public enum CheckpointError : Error {
    case variableNameMismatch
    case duplicateOrReservedName(String)
    case tensorMismatch(_ variableName: String)
    case unsupportedType(String)
    case missingResult(String)
}

public struct NesterovUpdatable {
    public let parameter: TrainableParameter
    public let history: NamedVariable

    public let nextParameter: MPSGraphTensor
    public let nextHistory: MPSGraphTensor

    public init(graph: MPSGraph,
         optimizable: OptimizableParameter,
         gradient: MPSGraphTensor,
         learningRate baseLearningRate: MPSGraphTensor,
         momentum: Double = 0.9,
         weightDecay baseWeightDecay: Double = 0.005)
    {
        self.parameter = optimizable.parameter
        self.history = optimizable.history

        let parameterTensor = self.parameter.variable.tensor
        let momentumTensor = graph.constant(momentum, dataType: .float32)
        let momentumPlusOne = graph.constant(momentum + 1, dataType: .float32)

        // localRate = learningRate × learningRateMultiplier
        // localDecay = weightDecay × decayMultiplier
        let learningRateFactor = graph.constant(parameter.learningRateMultiplier, dataType: .float32)
        let learningRate = graph.multiplication(learningRateFactor, baseLearningRate, name: nil)
        let weightDecay = graph.constant(parameter.decayMultiplier * baseWeightDecay, dataType: .float32)

        // regularizedGradient = gradient + localDecay × parameter
        let decayed = graph.multiplication(parameterTensor, weightDecay, name: nil)
        let regularizedGradient = graph.addition(gradient, decayed, name: nil)

        // nextHistory = momentum × history + localRate × regularizedG
        let momentumByHistory = graph.multiplication(momentumTensor, history.tensor, name: nil)
        let rateByGradient = graph.multiplication(learningRate, regularizedGradient, name: nil)
        nextHistory = graph.addition(momentumByHistory, rateByGradient, name: nil)

        // update = (1 + momentum) × nextHistory − momentum × history
        let nextHistoryTerm = graph.multiplication(nextHistory, momentumPlusOne, name: nil)
        let historyTerm = graph.multiplication(history.tensor, momentumTensor, name: nil)
        let update = graph.subtraction(nextHistoryTerm, historyTerm, name: nil)

        // nextParameter = parameter − update
        nextParameter = graph.subtraction(parameterTensor, update, name: nil)
    }
}

fileprivate struct VariableUpdate {
    let variable: NamedVariable
    let proposedValue: MPSGraphTensor
    let replacement: MPSGraphTensor
    let assignment: MPSGraphOperation

    init(graph: MPSGraph, variable: NamedVariable, proposedValue: MPSGraphTensor) {
        precondition(variable.tensor.shape == proposedValue.shape)

        self.variable = variable
        self.proposedValue = proposedValue
        self.replacement = graph.placeholder(shape: variable.tensor.shape, dataType: .float32, name: "\(variable.name).replacement")
        self.assignment = graph.assign(variable.tensor, tensor: replacement, name: "\(variable.name).commit")
    }
}

public struct BatchEvaluation {
    public let meanLoss: Float
    public let correctCount: Int
    public let exampleCount: Int
}

public class ModelTrainer {
    private let commandQueue: MTLCommandQueue
    private let graph: MPSGraph
    private let net: SimpleNet
    private let inputPlaceholder: MPSGraphTensor
    private let labelsPlaceholder: MPSGraphTensor
    private let learningRatePlaceholder: MPSGraphTensor
    private let state: TrainingState
    private let statisticsUpdates: [MPSGraphOperation]
    private let updates: [VariableUpdate]
    private var currentLearningRate: Double = 0.1
    private let learningRate: MPSGraphTensorData
    private let learningRateBuffer: MTLBuffer
    public private(set) var currentLoss: Float = log(10)
    private let loss: MPSGraphTensor
    private let evaluationLogits: MPSGraphTensor
    private let evaluationLoss: MPSGraphTensor
    public private(set) var stepCount = 0

    public init(device: MPSGraphDevice, inputShape: TensorShape, checkpointURL: URL? = nil) throws {
        let momentum = 0.9
        let weightDecay = 0.005

        commandQueue = device.metalDevice!.makeCommandQueue()!
        let graph = MPSGraph()
        net = SimpleNet()

        learningRateBuffer = device.metalDevice!.makeBuffer(length: MemoryLayout<Float>.size)!
        learningRate = MPSGraphTensorData(learningRateBuffer, shape: [1], dataType: .float32)
        inputPlaceholder = graph.placeholder(shape: inputShape.numbers, dataType: .float32, name: "images")
        labelsPlaceholder = graph.placeholder(shape: [inputShape[0]].shape, dataType: .int32, name: "labels")
        let learningRatePlaceholder = graph.placeholder(shape: [1], dataType: .float32, name: "learningRate")

        let checkpoint: TensorArchive?
        let modelParameters: ModelParameters
        if let checkpointURL {
            let archive = try Safetensors.read(from: checkpointURL)
            modelParameters = try net.parameters(from: archive)
            guard let stepString = archive.metadata["stepCount"], let restoredStep = Int(stepString) else {
                throw ArchiveError.missingMetadata("stepCount")
            }
            self.stepCount = restoredStep
            print("Restored from step count \(stepCount)")
            checkpoint = archive
        } else {
            modelParameters = net.initialParameters()
            checkpoint = nil
        }

        let state = try TrainingState(net: net, modelParameters: modelParameters, checkpoint: checkpoint, graph: graph)
        let training = net.forward(inputPlaceholder, parameters: state.parameters, mode: .training, in: graph)
        statisticsUpdates = training.statisticsUpdates

        // Build an inference network for evaluation that shares the learned parameters of the training network
        let evaluation = net.forward(inputPlaceholder, parameters: state.parameters, mode: .inference, in: graph)
        precondition(evaluation.statisticsUpdates.isEmpty)
        evaluationLogits = evaluation.logits

        let oneHotLabels = graph.oneHot(withIndicesTensor: labelsPlaceholder, depth: net.classCount, axis: 1, dataType: .float32, name: nil)
        loss = graph.softMaxCrossEntropy(training.logits, labels: oneHotLabels, axis: 1, reuctionType: .mean, name: "loss")
        let gradients = graph.gradients(of: loss, with: state.trainableParameters.map(\.variable.tensor), name: "loss.gradients")

        evaluationLoss = graph.softMaxCrossEntropy(evaluation.logits, labels: oneHotLabels, axis: 1, reuctionType: .mean, name: "evaluation.loss")

        self.graph = graph
        self.state = state
        self.learningRatePlaceholder = learningRatePlaceholder

        let updatables = state.optimizableParameters.map { entry in
            let tensor = entry.parameter.variable.tensor
            let gradient = gradients[tensor]!
            return NesterovUpdatable(graph: graph, optimizable: entry, gradient: gradient,
                                     learningRate: learningRatePlaceholder, momentum: momentum, weightDecay: weightDecay)
        }

        updates = updatables.flatMap({ updatable in [
            .init(graph: graph, variable: updatable.parameter.variable, proposedValue: updatable.nextParameter),
            .init(graph: graph, variable: updatable.history, proposedValue: updatable.nextHistory),
        ]})
    }

    private func learningRate(for step: Int) -> Double {
        if step < 32_000 {
            return 0.01
        } else if step < 48_000 {
            return 0.001
        } else if step < 54_000 {
            return 0.0001
        } else if step < 74_000 {
            return 0.00001
        } else {
            return 0.000001
        }
    }

    public func trainStep(images: MPSGraphTensorData, labels: MPSGraphTensorData)
    {
        let targetRate = learningRate(for: stepCount)
        if currentLearningRate != targetRate {
            currentLearningRate = targetRate
            learningRateBuffer.contents().storeBytes(of: Float(currentLearningRate), as: Float.self)
            //print("Updated learning rate to \(currentLearningRate)")
        }

        let trainingFeeds = [
            inputPlaceholder: images,
            labelsPlaceholder : labels,
            learningRatePlaceholder : learningRate
        ]
        let updateTargets = updates.map(\.proposedValue)
        let updateResults = graph.run(with: commandQueue,
                                      feeds: trainingFeeds,
                                      targetTensors: [loss] + updateTargets,
                                      targetOperations: statisticsUpdates)

        currentLoss = readResult(loss, from: updateResults, name: "loss", expectedShape: [1, 1])[0]

        var commitFeeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
        for update in updates {
            guard let value = updateResults[update.proposedValue] else {
                fatalError("Missing proposed value: \(update.variable.name)")
            }
            commitFeeds[update.replacement] = value
        }
        let assignments = updates.map(\.assignment)
        _ = graph.run(with: commandQueue, feeds: commitFeeds, targetTensors: [], targetOperations: assignments)

        stepCount += 1
    }

    public func saveTrainingCheckpoint(to url: URL, metadata: [String : String] = [:]) throws {
        var metadata = metadata
        metadata["stepCount"] = String(stepCount)
        metadata["modelVersion"] = "\(TensorArchive.versionNumber)"
        let archive = try state.snapshot(from: graph, commandQueue: commandQueue, metadata: metadata)
        try Safetensors.write(archive, to: url)
    }

    public func evaluateBatch(images: MPSGraphTensorData, labels: MPSGraphTensorData) -> BatchEvaluation {
        precondition(images.shape == inputPlaceholder.shape && labels.shape == labelsPlaceholder.shape,
                     "Evaluation batches must match the trainer's input and label shapes")

        let exampleCount = images.shape[0].intValue
        let results = graph.run(with: commandQueue,
                                feeds: [inputPlaceholder: images, labelsPlaceholder: labels],
                                targetTensors: [evaluationLogits, evaluationLoss],
                                targetOperations: nil)
        let logits = readResult(evaluationLogits, from: results, name: "evaluation logits",
                                expectedShape: [exampleCount, net.classCount])
        let meanLoss = readResult(evaluationLoss, from: results, name: "evaluation loss",
                                  expectedShape: [1, 1])[0]
        var expected = [Int32](repeating: 0, count: exampleCount)
        expected.withUnsafeMutableBufferPointer {
            labels.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil)
        }

        var correctCount = 0
        for example in 0..<exampleCount {
            let rowStart = example * net.classCount
            var prediction = 0
            for digit in 1..<net.classCount {
                if logits[rowStart + digit] > logits[rowStart + prediction] {
                    prediction = digit
                }
            }
            if Int32(prediction) == expected[example] {
                correctCount += 1
            }
        }

        return BatchEvaluation(meanLoss: meanLoss, correctCount: correctCount, exampleCount: exampleCount)
    }
}
