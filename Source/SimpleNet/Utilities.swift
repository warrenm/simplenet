import Foundation
import MetalPerformanceShadersGraph

public extension Array {
    var data: Data {
        return withUnsafeBytes { Data($0) }
    }
}

public extension Array where Element == Int {
    var shape: [NSNumber] {
        return map { .init(value: $0) }
    }
}

public struct TensorShape: ExpressibleByArrayLiteral {
    public typealias ArrayLiteralElement = Int

    public var elements: [Int]

    public var count: Int { return elements.count }

    public init(arrayLiteral elements: Int...) {
        self.elements = Array(elements)
    }

    public init(_ array: [Int]) {
        elements = array
    }

    public init(_ array: [NSNumber]) {
        elements = array.map { $0.intValue }
    }

    public var numbers: [NSNumber] {
        return elements.map { NSNumber(value: $0) }
    }

    public subscript(_ index: Int) -> Int {
        return elements[index]
    }
}

extension TensorShape : Equatable {}

extension TensorShape : Collection {
    public func index(after i: Int) -> Int {
        return i + 1
    }
    
    public var startIndex: Int {
        elements.startIndex
    }
    
    public var endIndex: Int {
        elements.endIndex
    }
}

public func readResult(_ tensor: MPSGraphTensor,
                       from results: [MPSGraphTensor: MPSGraphTensorData],
                       name: String,
                       expectedShape: TensorShape) -> [Float]
{
    guard let tensorData = results[tensor] else {
        fatalError("Missing graph result: \(name)")
    }
    let actualShape = TensorShape(tensorData.shape)
    precondition(actualShape == expectedShape, "\(name) shape: expected \(expectedShape), got \(actualShape)")

    var values = [Float](repeating: 0, count: expectedShape.reduce(1, *))
    values.withUnsafeMutableBufferPointer {
        tensorData.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil)
    }
    return values
}
