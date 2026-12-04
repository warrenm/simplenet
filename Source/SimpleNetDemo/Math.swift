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
