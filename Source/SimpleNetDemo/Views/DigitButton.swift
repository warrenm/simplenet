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
