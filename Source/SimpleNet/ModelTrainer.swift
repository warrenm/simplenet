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

public struct NesterovUpdatable {
    public let parameter: TrainableParameter
    public let history: NamedVariable

    public let nextParameter: MPSGraphTensor
    public let nextHistory: MPSGraphTensor

    public init(graph: MPSGraph,
         parameter trainableParameter: TrainableParameter,
         gradient: MPSGraphTensor,
         learningRate baseLearningRate: MPSGraphTensor,
         momentum: Double = 0.9,
         weightDecay baseWeightDecay: Double = 0.005)
    {
        let momentumTensor = graph.constant(momentum, dataType: .float32)
        let momentumPlusOne = graph.constant(momentum + 1, dataType: .float32)

        self.parameter = trainableParameter
        let parameterTensor = self.parameter.variable.tensor

        // localRate = learningRate × learningRateMultiplier
        // localDecay = weightDecay × decayMultiplier
        let learningRateFactor = graph.constant(trainableParameter.learningRateMultiplier, dataType: .float32)
        let learningRate = graph.multiplication(learningRateFactor, baseLearningRate, name: nil)
        let weightDecay = graph.constant(trainableParameter.decayMultiplier * baseWeightDecay, dataType: .float32)

        // regularizedGradient = gradient + localDecay × parameter
        let decayed = graph.multiplication(parameterTensor, weightDecay, name: nil)
        let regularizedGradient = graph.addition(gradient, decayed, name: nil)

        let elementCount = parameterTensor.shape!.map { $0.intValue }.reduce(1, *)
        let historyValues = [Float](repeating: 0.0, count: elementCount)
        let historyTensor = graph.variable(with: historyValues.data,
                                           shape: parameterTensor.shape!,
                                           dataType: .float32,
                                           name: nil)
        self.history = .init(name: "\(parameter.variable.name).history", tensor: historyTensor)

        // nextHistory = momentum × history + localRate × regularizedG
        let momentumByHistory = graph.multiplication(momentumTensor, self.history.tensor, name: nil)
        let rateByGradient = graph.multiplication(learningRate, regularizedGradient, name: nil)
        nextHistory = graph.addition(momentumByHistory, rateByGradient, name: nil)

        // update = (1 + momentum) × nextHistory − momentum × history
        let nextHistoryTerm = graph.multiplication(nextHistory, momentumPlusOne, name: nil)
        let historyTerm = graph.multiplication(self.history.tensor, momentumTensor, name: nil)
        let update = graph.subtraction(nextHistoryTerm, historyTerm, name: nil)

        // nextParameter = parameter − update
        nextParameter = graph.subtraction(parameterTensor, update, name: nil)
    }
}

public struct VariableUpdate {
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
    public enum CheckpointError : Error {
        case variableNameMismatch
        case tensorMismatch(_ variableName: String)
    }

    private let graph: MPSGraph
    private let commandQueue: MTLCommandQueue

    private let net: SimpleNet
    private let features: NetworkOutput
    private let inputPlaceholder: MPSGraphTensor
    private let labelsPlaceholder: MPSGraphTensor
    private let learningRatePlaceholder: MPSGraphTensor

    private var currentLearningRate: Double = 0.1
    private let learningRate: MPSGraphTensorData
    private let learningRateBuffer: MTLBuffer

    private let parameters: [NesterovUpdatable]
    private let updates: [VariableUpdate]

    public private(set) var currentLoss: Float = log(10)
    private let loss: MPSGraphTensor
    private let evaluationLogits: MPSGraphTensor
    private let evaluationLoss: MPSGraphTensor

    public private(set) var stepCount = 0

    public init(device: MPSGraphDevice, inputShape: TensorShape, checkpointURL: URL? = nil) throws {
        let momentum = 0.9
        let weightDecay = 0.005

        let commandQueue = device.metalDevice!.makeCommandQueue()!

        self.learningRateBuffer = device.metalDevice!.makeBuffer(length: MemoryLayout<Float>.size)!
        self.learningRate = MPSGraphTensorData(learningRateBuffer, shape: [1], dataType: .float32)

        let graph = MPSGraph()
        let net = SimpleNet(graph: graph)

        inputPlaceholder = graph.placeholder(shape: inputShape.numbers, dataType: .float32, name: "images")
        labelsPlaceholder = graph.placeholder(shape: [inputShape[0]].shape, dataType: .int32, name: "labels")

        let learningRatePlaceholder = graph.placeholder(shape: [1], dataType: .float32, name: "learningRate")

        features = net.forward(inputPlaceholder, mode: .training)

        let oneHotLabels = graph.oneHot(withIndicesTensor: labelsPlaceholder, depth: net.classCount, axis: 1, dataType: .float32, name: nil)
        loss = graph.softMaxCrossEntropy(features.tensor, labels: oneHotLabels, axis: 1, reuctionType: .mean, name: "loss")
        let gradients = graph.gradients(of: loss, with: net.trainableParameters.map { $0.variable.tensor }, name: "loss.gradients")

        // Build an inference network for evaluation that shares the learned parameters of the training network
        let inference = net.forward(inputPlaceholder, mode: .inference)
        precondition(inference.statisticsUpdates.isEmpty)
        evaluationLogits = inference.tensor
        evaluationLoss = graph.softMaxCrossEntropy(inference.tensor, labels: oneHotLabels,
                                                   axis: 1, reuctionType: .mean, name: "evaluation.loss")

        parameters = net.trainableParameters.map { parameter in
            let gradient = gradients[parameter.variable.tensor]!
            return NesterovUpdatable(graph: graph, parameter: parameter, gradient: gradient,
                                     learningRate: learningRatePlaceholder,
                                     momentum: momentum, weightDecay: weightDecay)
        }

        self.updates = parameters.flatMap { updatable in [
            VariableUpdate(graph: graph, variable: updatable.parameter.variable, proposedValue: updatable.nextParameter),
            VariableUpdate(graph: graph, variable: updatable.history, proposedValue: updatable.nextHistory)
        ]}

        self.commandQueue = commandQueue
        self.graph = graph
        self.net = net
        self.learningRatePlaceholder = learningRatePlaceholder

        if let url = checkpointURL {
            try restoreFromCheckpoint(from: url)
            print("Restored from step \(stepCount)")
        }
    }

    private func restoreFromCheckpoint(from url: URL) throws {
        let restoredCheckpoint = try Safetensors(graph: graph, commandQueue: commandQueue).read(url: url)
        let restoredVariables = restoredCheckpoint.0

        let meta = restoredCheckpoint.1
        var restoredStepCount = 0
        if let stepString = meta["stepCount"], let lastCompletedStep = Int(stepString) {
            restoredStepCount = lastCompletedStep
        }

        let variables = net.checkpointVariables + parameters.map(\.history)

        let expectedVariableNames = Set<String>(variables.map(\.name))
        let loadedVariableNames = Set<String>(restoredVariables.map(\.name))

        if loadedVariableNames != expectedVariableNames {
            throw CheckpointError.variableNameMismatch
        }

        let restoredByName = Dictionary(
            uniqueKeysWithValues: restoredVariables.map {
                ($0.name, $0.tensor)
            }
        )

        let restoreOperations = try variables.map { variable in
            guard let source = restoredByName[variable.name] else {
                throw CheckpointError.variableNameMismatch
            }

            let destination = variable.tensor
            guard source.shape == destination.shape, source.dataType == destination.dataType else {
                throw CheckpointError.tensorMismatch(variable.name)
            }

            return graph.assign(destination, tensor: source, name: nil)
        }

        _ = graph.run(with: commandQueue, feeds: [:], targetTensors: [], targetOperations: restoreOperations)

        stepCount = restoredStepCount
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
                                      targetOperations: features.statisticsUpdates)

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
        let variables = net.checkpointVariables + parameters.map(\.history)
        let writer = Safetensors(graph: graph, commandQueue: commandQueue)
        try writer.save(variables, to: url, metadata: metadata)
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
