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
import Metal
import MetalPerformanceShadersGraph
import SimpleNet

struct RunParameters {
    var trainingImageSetURL: URL
    var trainingLabelSetURL: URL
    var testImageSetURL: URL
    var testLabelSetURL: URL
    var restoreCheckpointURL: URL?
    var checkpointDirectory: URL
    var stepCount: Int
}

class Driver {
    let modelName = "SimpleNet-slim-MNIST"
    let batchSize = 100
    let inputChannels = 1
    let checkpointFileName = "simplenet-slim-mnist-fp32-checkpoint.safetensors"

    func run(_ params: RunParameters) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            fatalError("Unable to create default Metal device")
        }
        let mpsDevice = MPSGraphDevice(mtlDevice: device)

        let trainingImageLoader = try IDXLoader(url: params.trainingImageSetURL)
        precondition(trainingImageLoader.shape.count == 3 &&
                     trainingImageLoader.dataType == .ubyte)
        let trainingImageCount = trainingImageLoader.shape[0]
        let imageWidth = trainingImageLoader.shape[2]
        let imageHeight = trainingImageLoader.shape[1]

        let trainingLabelLoader = try IDXLoader(url: params.trainingLabelSetURL)
        precondition(trainingLabelLoader.shape.count == 1 &&
                     trainingLabelLoader.dataType == .ubyte &&
                     trainingImageLoader.shape[0] == trainingLabelLoader.shape[0])

        let testImageLoader = try IDXLoader(url: params.testImageSetURL)
        let testImageCount = testImageLoader.shape[0]
        let testLabelLoader = try IDXLoader(url: params.testLabelSetURL)

        let trainer = try ModelTrainer(device: mpsDevice,
                                       inputShape: [batchSize, inputChannels, imageHeight, imageWidth],
                                       checkpointURL: params.restoreCheckpointURL)
        let bytesPerImage = imageHeight * imageWidth * inputChannels

        let imageBuffer = device.makeBuffer(length: MemoryLayout<Float>.stride * batchSize * inputChannels * imageWidth * imageHeight)!
        // Note that we use NCHW tensor dimension order everywhere: this is the point where
        // we move from the tacit N×1×H×W of the IDX single-channel image format to explicit NCHW
        let inputShape = [batchSize, inputChannels, imageHeight, imageWidth].map { NSNumber(value: $0) }
        let imageTensor = MPSGraphTensorData(imageBuffer, shape: inputShape, dataType: .float32)

        let labelBuffer = device.makeBuffer(length: MemoryLayout<Int32>.stride * batchSize)!
        let labelShape = [NSNumber(value: batchSize)]
        let labelTensor = MPSGraphTensorData(labelBuffer, shape: labelShape, dataType: .int32)

        let batchesPerEpoch = trainingImageCount / batchSize

        while trainer.stepCount < params.stepCount  {
            try autoreleasepool {
                var totalBatchLoss = 0.0
                for b in 0..<batchesPerEpoch {
                    let firstIndex = b * batchSize
                    let imageBytes = try trainingImageLoader.load(range: (bytesPerImage * firstIndex)..<(bytesPerImage * (firstIndex + batchSize)))
                    let imageData = imageBytes.map { (Float($0) / 255.0 - trainingSetMean) / trainingSetStd }
                    imageData.withUnsafeBytes {
                        imageBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: imageData.count * MemoryLayout<Float>.stride)
                    }

                    let labelData = try trainingLabelLoader.load(range: firstIndex..<(firstIndex + batchSize)).map { Int32($0) }
                    labelData.withUnsafeBytes {
                        labelBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: labelData.count * MemoryLayout<Int32>.stride)
                    }

                    autoreleasepool {
                        trainer.trainStep(images: imageTensor, labels: labelTensor)
                        totalBatchLoss += Double(trainer.currentLoss)
                    }
                }
                let meanTrainingLoss = totalBatchLoss / Double(batchesPerEpoch)
                let epochCount = trainer.stepCount / batchesPerEpoch
                print("After epoch \(epochCount): mean training loss \(meanTrainingLoss)")

                var correctCount = 0
                var exampleCount = 0
                var totalEvaluationLoss = 0.0

                for b in 0..<(testImageCount / batchSize) {
                    let firstIndex = b * batchSize
                    let endIndex = firstIndex + batchSize

                    let imageBytes = try testImageLoader.load(range: (bytesPerImage * firstIndex)..<(bytesPerImage * endIndex))
                    let imageData = imageBytes.map { (Float($0) / 255.0 - trainingSetMean) / trainingSetStd }
                    imageData.withUnsafeBytes {
                        imageBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: imageData.count * MemoryLayout<Float>.stride)
                    }

                    let labelData = try testLabelLoader.load(range: firstIndex..<endIndex).map { Int32($0) }
                    labelData.withUnsafeBytes {
                        labelBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: labelData.count * MemoryLayout<Int32>.stride)
                    }

                    let result = trainer.evaluateBatch(images: imageTensor, labels: labelTensor)

                    correctCount += result.correctCount
                    exampleCount += result.exampleCount
                    totalEvaluationLoss += Double(result.meanLoss) * Double(result.exampleCount)
                }

                let meanEvaluationLoss = totalEvaluationLoss / Double(exampleCount)
                let accuracy = Double(correctCount) / Double(exampleCount)

                print("After epoch \(epochCount): \(correctCount) correct of \(exampleCount) (accuracy = \(accuracy)); loss = \(meanEvaluationLoss)")

                let checkpointURL = params.checkpointDirectory.appending(component: checkpointFileName)
                let checkpointMeta = [
                    "model": modelName,
                ]
                try trainer.saveTrainingCheckpoint(to: checkpointURL, metadata: checkpointMeta)
            }
        }
    }

    func export(input: URL, output: URL) throws {
        let net = SimpleNet()
        let networkModel = try Safetensors.read(from: input)

        // We don't support upgrading across model versions during export, so validate version in depth
        let requiredVersion = TensorArchive.versionNumber
        if let versionString = networkModel.metadata["modelVersion"], let archiveVersion = Int(versionString) {
            guard archiveVersion == requiredVersion else {
                throw ArchiveError.unsupportedVersion(expected: requiredVersion, got: archiveVersion)
            }
        } else {
            throw ArchiveError.unsupportedVersion(expected: requiredVersion, got: nil)
        }

        let modelArchive = try net.modelArchive(from: networkModel)
        try Safetensors.write(modelArchive, to: output)
    }
}

extension TensorArchive {
    func selecting(_ specifications: [ParameterDescriptor]) throws -> TensorArchive {
        var selected: [String: TensorData] = [:]
        for spec in specifications {
            guard let tensor = tensors[spec.name] else {
                throw ArchiveError.missingTensor(spec.name)
            }
            guard tensor.shape == spec.shape else {
                throw ArchiveError.shapeMismatch(spec.name)
            }
            guard tensor.dataType == spec.dataType else {
                throw ArchiveError.typeMismatch(spec.name)
            }
            selected[spec.name] = tensor
        }
        return TensorArchive(tensors: selected, metadata: metadata)
    }
}

extension SimpleNet {
    public func modelArchive(from checkpoint: TensorArchive) throws -> TensorArchive {
        try checkpoint.selecting(parameterDescriptors)
    }
}
