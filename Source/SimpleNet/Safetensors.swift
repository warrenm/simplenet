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

public final class Safetensors {
    public enum ReadError: Error {
        case invalidFormat
        case unsupportedDataType(String)
    }

    public enum WriteError: Error {
        case duplicateOrReservedName(String)
        case unsupportedType(String)
        case missingResult(String)
    }

    enum CodingKey {
        static let metadata = "__metadata__"
        static let dType = "dtype"
        static let shape = "shape"
        static let dataOffsets = "data_offsets"
    }

    private let graph: MPSGraph
    private let commandQueue: MTLCommandQueue

    public init(graph: MPSGraph, commandQueue: MTLCommandQueue) {
        self.graph = graph
        self.commandQueue = commandQueue
    }

    public func read(url: URL) throws -> ([NamedVariable], [String: String]) {
        let fileData = try Data(contentsOf: url)

        let headerSize = fileData.bytes.load(fromByteOffset: 0, as: UInt64.self)
        precondition(headerSize < fileData.count)

        let headerEnd = Int(headerSize) + 8
        let jsonHeader = fileData.subdata(in: 8..<headerEnd)
        guard let header = try JSONSerialization.jsonObject(with: jsonHeader) as? [String : Any] else {
            throw ReadError.invalidFormat
        }

        let meta = header[CodingKey.metadata] as? [String : String]

        let variableKeys = header.keys.filter({ $0 != CodingKey.metadata }).sorted()

        let variables = try variableKeys.map { key in
            guard let variableDesc = header[key] as? [String : Any] else {
                throw ReadError.invalidFormat
            }
            guard let dType = variableDesc[CodingKey.dType] as? String else {
                throw ReadError.invalidFormat
            }
            guard let dataType = dataType(from: dType) else {
                throw ReadError.unsupportedDataType(dType)
            }
            guard let shapeArray = variableDesc[CodingKey.shape] as? [Int] else {
                throw ReadError.invalidFormat
            }
            let shape = shapeArray.shape
            guard let offsets = variableDesc[CodingKey.dataOffsets] as? [Int], offsets.count == 2 else {
                throw ReadError.invalidFormat
            }
            let begin = offsets[0]
            let end = offsets[1]

            let tensorData = fileData.subdata(in: (headerEnd + begin)..<(headerEnd + end))
            let tensor = graph.variable(with: tensorData, shape: shape, dataType: dataType, name: key)

            return NamedVariable(name: key, tensor: tensor)
        }

        return (variables, meta ?? [:])
    }

    public func save(_ variables: [NamedVariable], to url: URL, metadata: [String: String] = [:]) throws {
        let variables = variables.sorted { $0.name < $1.name }
        var names: Set<String> = [CodingKey.metadata]

        for variable in variables {
            guard names.insert(variable.name).inserted else {
                throw WriteError.duplicateOrReservedName(variable.name)
            }
            guard variable.tensor.dataType == .float32 else {
                throw WriteError.unsupportedType(variable.name)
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

        var header: [String: Any] = [CodingKey.metadata : metadata]
        var payload = Data()

        for variable in variables {
            guard let result = results[variable.tensor] else {
                throw WriteError.missingResult(variable.name)
            }

            let shape = result.shape.map(\.intValue)
            var values = [Float](repeating: 0, count: shape.reduce(1, *))

            if !values.isEmpty {
                values.withUnsafeMutableBufferPointer {
                    result.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil)
                }
            }

            let start = payload.count

            values.withUnsafeBytes {
                payload.append(contentsOf: $0)
            }

            header[variable.name] = [
                CodingKey.dType : "F32",
                CodingKey.shape : shape,
                CodingKey.dataOffsets : [start, payload.count]
            ]
        }

        var headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])

        // Pad the header with spaces to an eight-byte boundary.
        let padding = (8 - headerData.count % 8) % 8
        headerData.append(Data(repeating: 0x20, count: padding))

        var headerLength = UInt64(headerData.count).littleEndian
        var file = withUnsafeBytes(of: &headerLength) { Data($0) }
        file.append(headerData)
        file.append(payload)

        try file.write(to: url, options: .atomic)
    }

    private func dataType(from string: String) -> MPSDataType? {
        switch string {
        case "BOOL"    :  return .bool
        case "U8"      :  return .uInt8
        case "I8"      :  return .int8
        case "I16"     :  return .int16
        case "U16"     :  return .uInt16
        case "F16"     :  return .float16
        case "BF16"    :  return .bFloat16
        case "I32"     :  return .int32
        case "U32"     :  return .uInt32
        case "F32"     :  return .float32
        case "I64"     :  return .int64
        case "U64"     :  return .uInt64
        default:
            // n.b. some FP4 and FP8 types are available as of macOS 27,
            // but we don't support them, so we ignore them here.
            return nil
        }
    }
}
