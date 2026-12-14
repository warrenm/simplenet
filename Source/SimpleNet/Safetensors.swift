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
import MetalPerformanceShaders

public enum Safetensors {
    public enum ReadError: Error {
        case invalidFormat
        case unsupportedDataType(String)
    }

    public enum WriteError: Error {
        case duplicateOrReservedName(String)
        case unsupportedType(String)
    }

    enum CodingKey {
        static let metadata = "__metadata__"
        static let dType = "dtype"
        static let shape = "shape"
        static let dataOffsets = "data_offsets"
    }

    public static func read(from url: URL) throws -> TensorArchive {
        let fileData = try Data(contentsOf: url)
        guard fileData.count >= 8 else {
            throw ReadError.invalidFormat
        }

        let headerSize = fileData.bytes.load(fromByteOffset: 0, as: UInt64.self)
        guard headerSize <= UInt64(fileData.count - 8) else {
            throw ReadError.invalidFormat
        }

        let headerEnd = Int(headerSize) + 8
        let jsonHeader = fileData.subdata(in: 8..<headerEnd)
        guard let header = try JSONSerialization.jsonObject(with: jsonHeader) as? [String : Any] else {
            throw ReadError.invalidFormat
        }

        let meta = header[CodingKey.metadata] as? [String : String] ?? [:]

        let variableKeys = header.keys.filter({ $0 != CodingKey.metadata }).sorted()

        let variables = try variableKeys.map { key in
            guard let variableDesc = header[key] as? [String : Any] else {
                throw ReadError.invalidFormat
            }
            guard let dType = variableDesc[CodingKey.dType] as? String else {
                throw ReadError.invalidFormat
            }
            guard let dataType = Self.dataType(from: dType) else {
                throw ReadError.unsupportedDataType(dType)
            }
            guard let shapeArray = variableDesc[CodingKey.shape] as? [Int] else {
                throw ReadError.invalidFormat
            }
            let shape = TensorShape(shapeArray.shape)
            guard let offsets = variableDesc[CodingKey.dataOffsets] as? [Int], offsets.count == 2 else {
                throw ReadError.invalidFormat
            }
            let begin = offsets[0]
            let end = offsets[1]

            guard begin >= 0, end >= begin, end <= fileData.count - headerEnd else {
                throw ReadError.invalidFormat
            }

            let data = fileData.subdata(in: (headerEnd + begin)..<(headerEnd + end))

            return TensorData(shape: shape, dataType: dataType, data: data)
        }

        return TensorArchive(tensors: Dictionary(uniqueKeysWithValues: zip(variableKeys, variables)), metadata: meta)
    }

    public static func write(_ archive: TensorArchive, to url: URL) throws {
        let tensorNames = [String](archive.tensors.keys).sorted()
        var usedNames: Set<String> = [CodingKey.metadata]

        // Pre-flight uniqueness and valid data type check
        for (tensorName, tensor) in archive.tensors {
            guard usedNames.insert(tensorName).inserted else {
                throw WriteError.duplicateOrReservedName(tensorName)
            }
            guard tensor.dataType == .float32 else {
                throw WriteError.unsupportedType(tensorName)
            }
        }

        // Build the header and payload in tandem so we have correct byte offsets
        var header: [String: Any] = [CodingKey.metadata : archive.metadata]
        var payload = Data()
        for tensorName in tensorNames {
            let tensor = archive.tensors[tensorName]!
            let start = payload.count
            payload.append(contentsOf: tensor.data)
            header[tensorName] = [
                CodingKey.dType : "F32",
                CodingKey.shape : tensor.shape.numbers,
                CodingKey.dataOffsets : [start, payload.count]
            ]
        }
        var headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])

        // Pad the header with spaces to an eight-byte boundary
        let padding = (8 - headerData.count % 8) % 8
        headerData.append(Data(repeating: 0x20, count: padding))

        var headerLength = UInt64(headerData.count).littleEndian
        var file = withUnsafeBytes(of: &headerLength) { Data($0) }
        file.append(headerData)
        file.append(payload)

        try file.write(to: url, options: .atomic)
    }

    private static func dataType(from string: String) -> MPSDataType? {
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
