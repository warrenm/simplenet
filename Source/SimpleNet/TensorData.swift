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

public enum TensorError: Error {
    case unsupportedConversion
}

public enum ArchiveError: Error {
    case missingMetadata(_ field: String)
    case unsupportedVersion(expected: Int, got: Int?)
    case missingTensor(_ name: String)
    case shapeMismatch(_ name: String)
    case typeMismatch(_ name: String)
}

public struct TensorData {
    public let shape: TensorShape
    public let dataType: MPSDataType
    public let data: Data
}

extension TensorData {
    public init(_ values: [Float], shape: TensorShape) {
        self.shape = shape
        self.dataType = .float32
        self.data = values.data
    }

    public init(_ values: [Float16], shape: TensorShape) {
        self.shape = shape
        self.dataType = .float16
        self.data = values.data
    }

    public func floatValues() throws -> [Float] {
        guard dataType == .float32 else { throw TensorError.unsupportedConversion }
        let count = data.count / MemoryLayout<Float>.stride
        var values = [Float](repeating: 0, count: count)
        values.withUnsafeMutableBytes { destination in
            _ = data.copyBytes(to: destination)
        }
        return values
    }

    public func converted(to dataType: MPSDataType) throws -> TensorData {
        if dataType == self.dataType { return self }
        if self.dataType == .float32 && dataType == .float16 {
            return TensorData(try floatValues().map({ Float16($0) }), shape: shape)
        }
        throw TensorError.unsupportedConversion
    }
}

public struct TensorArchive {
    public static let versionNumber = 2

    public var tensors: [String: TensorData]
    public var metadata: [String: String]

    public init(tensors: [String : TensorData], metadata: [String : String]) {
        self.tensors = tensors
        self.metadata = metadata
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
