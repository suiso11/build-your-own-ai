"""Computer-use agent driving a virtual screen of clickable UI elements."""
from dataclasses import dataclass
from typing import Callable, Optional


class BoundsError(Exception):
    """Raised when a pointer action falls outside the virtual screen."""


class NoFocusedField(Exception):
    """Raised when typing without a focused input field."""


@dataclass
class UIElement:
    name: str
    kind: str  # "field", "button", or "label"
    x: int
    y: int
    width: int
    height: int
    text: str = ""
    value: str = ""
    on_click: Optional[Callable] = None

    def contains(self, x, y):
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def center(self):
        return (self.x + self.width // 2, self.y + self.height // 2)


class Screen:
    def __init__(self, width, height, elements=None):
        self.width = width
        self.height = height
        self.elements = list(elements or [])
        self.focused = None

    def find(self, name):
        for element in self.elements:
            if element.name == name:
                return element
        raise KeyError(name)

    def element_at(self, x, y):
        for element in reversed(self.elements):
            if element.contains(x, y):
                return element
        return None


class ComputerUseAgent:
    def __init__(self, screen):
        self.screen = screen
        self.trace = []

    def _in_bounds(self, x, y):
        return 0 <= x < self.screen.width and 0 <= y < self.screen.height

    def _check_bounds(self, x, y):
        if not self._in_bounds(x, y):
            raise BoundsError(
                f"point ({x}, {y}) outside {self.screen.width}x{self.screen.height} screen"
            )

    def move(self, x, y):
        self._check_bounds(x, y)
        self.trace.append({"action": "move", "x": x, "y": y})
        return (x, y)

    def click(self, x, y):
        self._check_bounds(x, y)
        target = self.screen.element_at(x, y)
        entry = {
            "action": "click",
            "x": x,
            "y": y,
            "target": target.name if target else None,
        }
        if target is not None and target.kind == "field":
            self.screen.focused = target
            entry["focused"] = target.name
            result = target.name
        else:
            self.screen.focused = None
            result = target.on_click(self.screen) if target and target.on_click else None
        self.trace.append(entry)
        return result

    def type(self, text):
        field = self.screen.focused
        if field is None:
            raise NoFocusedField("no focused field to type into")
        field.value += text
        self.trace.append({"action": "type", "text": text, "field": field.name})
        return field.value

    def screenshot(self):
        grid = [["." for _ in range(self.screen.width)] for _ in range(self.screen.height)]
        for element in self.screen.elements:
            char = "*" if element is self.screen.focused else element.kind[0].upper()
            for yy in range(max(0, element.y), min(self.screen.height, element.y + element.height)):
                for xx in range(max(0, element.x), min(self.screen.width, element.x + element.width)):
                    grid[yy][xx] = char
        return ["".join(row) for row in grid]

    def snapshot(self):
        return [
            {
                "name": element.name,
                "kind": element.kind,
                "text": element.text,
                "value": element.value,
                "focused": element is self.screen.focused,
            }
            for element in self.screen.elements
        ]

    def run(self, script):
        """Execute a script of (action, *args) steps and return each result."""
        outputs = []
        for step in script:
            action, *args = step
            if action == "move":
                outputs.append(self.move(*args))
            elif action == "click":
                outputs.append(self.click(*args))
            elif action == "type":
                outputs.append(self.type(*args))
            elif action == "screenshot":
                outputs.append(self.screenshot())
            elif action == "snapshot":
                outputs.append(self.snapshot())
            else:
                raise ValueError(f"unknown action: {action!r}")
        return outputs
