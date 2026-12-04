import Foundation

func lerp<Real>(_ min: Real, _ max: Real, _ param: Real) -> Real where Real : FloatingPoint {
    return min + (max - min) * param
}

func unlerp<Real>(_ min: Real, _ max: Real, _ value: Real) -> Real where Real : FloatingPoint {
    if max == min { return .zero }
    return (value - min) / (max - min)
}

func remap<Real>(value: Real,
                 from fromRange: ClosedRange<Real>,
                 to toRange: ClosedRange<Real>) -> Real where Real:  FloatingPoint
{
    let t = unlerp(fromRange.lowerBound, fromRange.upperBound, value)
    return lerp(toRange.lowerBound, toRange.upperBound, t)
}
