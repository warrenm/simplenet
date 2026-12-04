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
