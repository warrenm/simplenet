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
import SimpleNet

let usage = """
Usage: $cmd [--step-count n] [--checkpoint {path}] 
             --training-images {path} --training-labels {path}
             --test-images {path} --test-labels {path}
             [--checkpoint-dir {path}]
Usage: $cmd --export-model {path} --output {path}

Training Options
  --step-count      The total number of steps (updates) to run (defaults to 600)
  --checkpoint      The checkpoint file to resume from, in safetensors format
  --training-images The training image set, in IDX format (e.g. train-images.idx3-ubyte)
  --training-labels The training label set, in IDX format (e.g. train-labels.idx1-ubyte)
  --test-images     The training image set, in IDX format (e.g. t10k-images.idx3-ubyte)
  --test-labels     The training label set, in IDX format (e.g. t10k-labels.idx1-ubyte)
  --checkpoint-dir  The directory into which checkpoints are automatically saved (defaults to ./)

Export Options
  --export-model    The path to the trained model to export, in safetensors format
  --output          The path to which the model should be exported, in safetensors format

Checkpoint files, which are automatically created every 100 epochs, contain both 
trained parameters and their corresponding history tensors, which can be used to 
resume training from a particular step. They can also be used as export sources. 
The export procedure simply strips parameter histories, leaving the learned par-
ameters, which can then be used for inference. 

Checkpoint files and exported model files are in safetensors format, documented 
here: https://github.com/safetensors/safetensors#format
"""

enum Command {
    case train(_ params: RunParameters)
    case exportModel(input: URL, output: URL)
    case error(_ message: String)
    case help
}

let args = CommandLine.arguments
let cmd = parseArguments(Array(args))

do {
    switch cmd {
    case .train(params: let params):
        try Driver().run(params)
    case .exportModel(input: let input, output: let output):
        try Driver().export(input: input, output: output)
    case .error(let message):
        print(message)
        exit(-1)
    case .help:
        let prog = (CommandLine.arguments[0] as NSString).lastPathComponent
        print(usage.replacingOccurrences(of: "$cmd", with: prog))
    }
} catch {
    print("Unexpected exception: \(error)")
    exit(-1)
}

func parseArguments(_ args: [String]) -> Command {
    if let _ = args.firstIndex(of: "-h") ?? args.firstIndex(of: "--help") {
        return .help
    }

    if let exportModelArg = args.firstIndex(where: { $0 == "--export-model" }) {
        if args.count > exportModelArg {
            let exportModelPath = (args[exportModelArg + 1] as NSString).expandingTildeInPath
            let exportModelURL = URL(filePath: exportModelPath, directoryHint: .notDirectory)
            guard FileManager.default.fileExists(atPath: exportModelPath) else {
                return .error("Trained model file does not exist at provided path \(exportModelPath)")
            }
            if let targetModelArg = args.firstIndex(where: { $0 == "--output" }) {
                if args.count > targetModelArg {
                    let targetModelPath = args[targetModelArg + 1]
                    let targetModelURL = URL(filePath: targetModelPath, directoryHint: .notDirectory)
                    return .exportModel(input: exportModelURL, output: targetModelURL)
                } else {
                    return .error("Expected file path after --output")
                }
            }
        } else {
            return .error("Expected file path after --export-model")
        }
    }

    var restoreCheckpointURL: URL?
    if let checkpointArg = args.firstIndex(of: "--checkpoint") {
        if args.count > checkpointArg {
            let checkpointPath = (args[checkpointArg + 1] as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: checkpointPath) else {
                return .error("Checkpoint file does not exist at provided path \(checkpointPath)")
            }
            restoreCheckpointURL = URL(filePath: checkpointPath, directoryHint: .notDirectory)
        } else {
            return .error("Expected file path after --checkpoint")
        }
    }

    var stepCount = 600
    if let stepCountArg = args.firstIndex(of: "--step-count") {
        if args.count > stepCountArg {
            guard let stepCountInt = Int(args[stepCountArg + 1]) else {
                return .error("Could not parse provided step count \"\(args[stepCountArg + 1])\"")
            }
            stepCount = stepCountInt
        } else {
            return .error("Expected step count after --step-count")
        }
    }

    var trainingImageSetURL: URL?
    if let trainingImagesArg = args.firstIndex(of: "--training-images") {
        if args.count > trainingImagesArg {
            let path = (args[trainingImagesArg + 1] as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: path) else {
                return .error("File does not exist at provided path \(path)")
            }
            trainingImageSetURL = URL(filePath: path, directoryHint: .notDirectory)
        } else {
            return .error("Expected file path after --training-images")
        }
    }

    var trainingLabelSetURL: URL?
    if let trainingLabelsArg = args.firstIndex(of: "--training-labels") {
        if args.count > trainingLabelsArg {
            let path = (args[trainingLabelsArg + 1] as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: path) else {
                return .error("File does not exist at provided path \(path)")
            }
            trainingLabelSetURL = URL(filePath: path, directoryHint: .notDirectory)
        } else {
            return .error("Expected file path after --training-labels")
        }
    }

    var testImageSetURL: URL?
    if let testImagesArg = args.firstIndex(of: "--test-images") {
        if args.count > testImagesArg {
            let path = (args[testImagesArg + 1] as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: path) else {
                return .error("File does not exist at provided path \(path)")
            }
            testImageSetURL = URL(filePath: path, directoryHint: .notDirectory)
        } else {
            return .error("Expected file path after --test-images")
        }
    }

    var testLabelSetURL: URL?
    if let testLabelsArg = args.firstIndex(of: "--test-labels") {
        if args.count > testLabelsArg {
            let path = (args[testLabelsArg + 1] as NSString).expandingTildeInPath
            guard FileManager.default.fileExists(atPath: path) else {
                return .error("File does not exist at provided path \(path)")
            }
            testLabelSetURL = URL(filePath: path, directoryHint: .notDirectory)
        } else {
            return .error("Expected file path after --test-labels")
        }
    }

    var checkpointDirectory = URL(fileURLWithPath: "./")
    if let checkpointDirArg = args.firstIndex(of: "--checkpoint-dir") {
        if args.count > checkpointDirArg {
            let path = (args[checkpointDirArg + 1] as NSString).expandingTildeInPath
            var reallyIsDirectory: ObjCBool = true
            let exists = FileManager.default.fileExists(atPath: path, isDirectory: &reallyIsDirectory)
            if !exists {
                return .error("Provided checkpoint directory does not exist; create it first")
            }
            if exists && !reallyIsDirectory.boolValue {
                return .error("Checkpoint directory should be a directory; file exists at provided path")
            }
            checkpointDirectory = URL(filePath: path, directoryHint: .isDirectory)
        } else {
            return .error("Expected directory path after --checkpoint-dir")
        }
    }

    guard let trainingImageSetURL else {
        return .error("Missing required option: --training-images")
    }
    guard let trainingLabelSetURL else {
        return .error("Missing required option: --training-labels")
    }
    guard let testImageSetURL else {
        return .error("Missing required option: --test-images")
    }
    guard let testLabelSetURL else {
        return .error("Missing required option: --test-labels")
    }

    let params = RunParameters(trainingImageSetURL: trainingImageSetURL,
                               trainingLabelSetURL: trainingLabelSetURL,
                               testImageSetURL: testImageSetURL,
                               testLabelSetURL: testLabelSetURL,
                               restoreCheckpointURL: restoreCheckpointURL,
                               checkpointDirectory: checkpointDirectory,
                               stepCount: stepCount)
    return .train(params)
}
