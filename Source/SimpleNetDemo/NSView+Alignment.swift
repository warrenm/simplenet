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

import Cocoa

extension NSView {
    @discardableResult
    func alignToTrailing(padding: CGFloat = 0) -> NSView {
        setFrameOrigin(NSPoint(x: (superview?.bounds.maxX ?? 0) - bounds.width - padding,
                               y: self.frame.origin.y))
        return self
    }

    @discardableResult
    func alignToVerticalCenter() -> NSView {
        setFrameOrigin(NSPoint(x: frame.origin.x,
                               y: (superview?.bounds.midY ?? 0) - bounds.height * 0.5))
        return self
    }

    @discardableResult
    func alignToBottom(padding: CGFloat = 0) -> NSView {
        setFrameOrigin(NSPoint(x: frame.origin.x,
                               y: (superview?.bounds.minY ?? 0) + padding))
        return self
    }

    @discardableResult
    func center(offset: CGVector? = nil) -> NSView {
        setFrameOrigin(NSPoint(x: (superview?.frame.midX ?? 0) - frame.width * 0.5 + (offset?.dx ?? 0),
                               y: (superview?.frame.midY ?? 0) - frame.height * 0.5 + (offset?.dy ?? 0)))
        return self
    }

    func constrainSize(toFixedSize size: NSSize) {
        self.translatesAutoresizingMaskIntoConstraints = false
        self.addConstraints([
            NSLayoutConstraint(item: self, attribute: .width, relatedBy: .equal,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: size.width),
            NSLayoutConstraint(item: self, attribute: .height, relatedBy: .equal,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0.0, constant: size.height),
        ])
    }
}
