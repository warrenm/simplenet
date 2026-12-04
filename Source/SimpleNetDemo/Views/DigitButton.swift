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

class DigitButton: NSButton {
    static let fixedSize = 65.0

    private var _tag: Int = -1

    override var tag: Int {
        get { _tag }
        set { _tag = newValue }
    }

    convenience init(digit: Int, target: AnyObject?, action: Selector?) {
        self.init(frame: NSRect())

        self.title = "\(digit)"
        self.target = target
        self.action = action

        _tag = digit

        self.font = NSFont.boldSystemFont(ofSize: 18.0)

        addConstraints([
            NSLayoutConstraint(item: self, attribute: .width, relatedBy: .equal,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0, constant: Self.fixedSize),
            NSLayoutConstraint(item: self, attribute: .height, relatedBy: .equal,
                               toItem: nil, attribute: .notAnAttribute, multiplier: 0, constant: Self.fixedSize),
        ])
        translatesAutoresizingMaskIntoConstraints = false

        bezelStyle = .circular
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
    }
    
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
}
