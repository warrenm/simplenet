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

public class IDXLoader {
    public enum DataType: UInt8 {
        case ubyte = 0x08
        case byte = 0x09
        case short = 0x0B
        case int = 0x0C
        case float = 0x0D
        case double = 0x0E

        func stride() -> Int {
            switch self {
            case .ubyte: return 1
            case .byte: return 1
            case .short: return 2
            case .int: return 4
            case .float: return 4
            case .double: return 8
            }
        }
    }

    public enum LoaderError : Swift.Error {
        case headerMissing
        case unsupportedDataType(_ code: UInt8)
        case unsupportedDimensionCount(_ count: Int)
        case corruptFile
        case requestOutOfRange
        case readError
    }

    // The type of each data element
    public let dataType: DataType
    // The dimensions of the N-dim data set in the file (e.g., [count, height, width, channels], etc.)
    public let shape: TensorShape
    // The total number of data elements in the file
    public let elementCount: Int

    private let fileHandle: FileHandle
    private let headerLength: Int

    public init(url: URL) throws {
        let file = try FileHandle(forReadingFrom: url)

        try file.seek(toOffset: 0)

        guard let magicData = try file.read(upToCount: 4), magicData.count == 4 else {
            throw LoaderError.headerMissing
        }
        let magic = magicData.bytes.load(fromByteOffset: 0, as: UInt32.self).byteSwapped

        guard let dataType = DataType(rawValue: UInt8(magic >> 8 & 0xff)), dataType == .ubyte else {
            throw LoaderError.unsupportedDataType(UInt8(magic >> 8 & 0xff))
        }
        self.dataType = dataType

        let dim = Int(magic & 0xff)
        if dim < 1 || dim > 3 {
            throw LoaderError.unsupportedDimensionCount(dim)
        }

        shape = .init(try (0..<dim).map { _ in
            guard let sizeData = try file.read(upToCount: 4), sizeData.count == 4 else {
                throw LoaderError.corruptFile
            }
            return Int(sizeData.bytes.load(fromByteOffset: 0, as: UInt32.self).byteSwapped)
        })

        headerLength = MemoryLayout<UInt32>.stride * (shape.count + 1)
        elementCount = shape.reduce(1, *)

        let expectedFileSize = headerLength + elementCount * dataType.stride()
        try file.seekToEnd()
        let endOffset = try file.offset()

        if endOffset != expectedFileSize {
            throw LoaderError.corruptFile
        }

        self.fileHandle = file
    }

    public func load(range: Range<Int>) throws -> Data {
        if range.lowerBound < 0 || range.upperBound > elementCount {
            throw LoaderError.requestOutOfRange
        }

        let requiredByteCount = range.count * dataType.stride()
        try fileHandle.seek(toOffset: UInt64(headerLength + range.lowerBound * dataType.stride()))
        guard let data = try fileHandle.read(upToCount: requiredByteCount), data.count == requiredByteCount else {
            throw LoaderError.readError
        }
        return data
    }
}
