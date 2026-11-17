"""Borderless always-on-top subtitle strip with language pickers.

Shows the two most recent phrases: the previous one stays readable while the
next one is still being drafted. Each line updates in place, so a final that
arrives after the next phrase's draft simply lands on its own line.
"""
import queue
import time
import tkinter as tk
from tkinter import ttk
from collections.abc import Callable

from ..events import Subtitle
from ..languages import display, picker_items

BG = "#000000"
FG_FINAL = "#ffffff"
FG_DRAFT = "#9aa0a6"
FG_OLD = "#c8c8c8"
FG_DIM = "#7a7f85"
FG_ERROR = "#ff6b6b"
FONT = "Segoe UI"
AUTO = "Auto"
LINES = 2
CLEAR_AFTER_S = 8.0


class SubtitleOverlay:
    def __init__(self, source: str | None = None, target: str = "ru"):
        self.on_source_change: Callable[[str | None], None] = lambda iso: None
        self.on_target_change: Callable[[str], None] = lambda iso: None
        self.on_close: Callable[[], None] = lambda: None
        self._queue: queue.Queue = queue.Queue()
        self._lines: dict[int, Subtitle] = {}
        self._last_update = 0.0
        self._closed = False
        self._items = picker_items()
        self._by_label = {label: iso for iso, label in self._items}
        self._drag = (0, 0)
        self.root = tk.Tk()
        self._build(source, target)

    # --- thread-safe API ----------------------------------------------------

    def show(self, subtitle: Subtitle) -> None:
        self._queue.put(("show", subtitle))

    def status(self, message: str, error: bool = False) -> None:
        self._queue.put(("status", (message, error)))

    def detected(self, language: str) -> None:
        self._queue.put(("detected", language))

    def clear(self) -> None:
        self._queue.put(("clear", None))

    def finished(self) -> None:
        pass  # the window stays open until the user closes it

    def run(self) -> None:
        self._poll()
        self.root.mainloop()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.on_close()
        finally:
            self.root.destroy()

    # --- layout -------------------------------------------------------------

    def _build(self, source: str | None, target: str) -> None:
        root = self.root
        root.title("live-translate")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.9)
        root.configure(bg=BG)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        height = 170
        root.geometry(f"{sw}x{height}+0+{sh - height - 48}")

        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=16, pady=(6, 0))
        labels = [label for _, label in self._items]

        tk.Label(bar, text="Source:", font=(FONT, 10), fg=FG_DIM, bg=BG).pack(side="left")
        self.source_picker = ttk.Combobox(bar, state="readonly", width=13, font=(FONT, 10),
                                          values=[AUTO] + labels)
        self.source_picker.set(display(source) if source else AUTO)
        self.source_picker.pack(side="left", padx=(6, 18))
        self.source_picker.bind("<<ComboboxSelected>>", self._source_changed)

        tk.Label(bar, text="Translate to:", font=(FONT, 10), fg=FG_DIM, bg=BG).pack(side="left")
        self.target_picker = ttk.Combobox(bar, state="readonly", width=13, font=(FONT, 10), values=labels)
        self.target_picker.set(display(target))
        self.target_picker.pack(side="left", padx=(6, 0))
        self.target_picker.bind("<<ComboboxSelected>>", self._target_changed)

        tk.Button(bar, text="✕", font=(FONT, 10), fg=FG_DIM, bg=BG, relief="flat", bd=0,
                  activebackground=BG, activeforeground=FG_ERROR, command=self.close).pack(side="right")
        self.detected_label = tk.Label(bar, text="", font=(FONT, 10), fg=FG_DIM, bg=BG)
        self.detected_label.pack(side="right", padx=(0, 16))
        self.status_label = tk.Label(bar, text="", font=(FONT, 10), fg=FG_DIM, bg=BG)
        self.status_label.pack(side="right", padx=(0, 16))

        self.line_labels = []
        for index in range(LINES):
            label = tk.Label(root, text="", font=(FONT, 18 if index < LINES - 1 else 21, "bold"),
                             fg=FG_FINAL, bg=BG, wraplength=sw - 60, justify="center")
            label.pack(fill="x", padx=20, pady=(4, 0))
            self.line_labels.append(label)
        self.line_labels[-1].config(text="Waiting for speech…", fg=FG_DIM)

        for widget in (root, bar, *self.line_labels):
            widget.bind("<Button-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)
        root.bind("<Escape>", lambda _: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _source_changed(self, _event) -> None:
        label = self.source_picker.get()
        iso = None if label == AUTO else self._by_label.get(label)
        self.detected_label.config(text="" if iso else "detecting…")
        self.on_source_change(iso)
        self.root.focus_set()

    def _target_changed(self, _event) -> None:
        iso = self._by_label.get(self.target_picker.get())
        if iso:
            self.on_target_change(iso)
        self.root.focus_set()

    def _drag_start(self, event) -> None:
        self._drag = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _drag_move(self, event) -> None:
        dx, dy = self._drag
        self.root.geometry(f"+{event.x_root - dx}+{event.y_root - dy}")

    # --- main loop ----------------------------------------------------------

    def _poll(self) -> None:
        changed = False
        try:
            while True:
                kind, value = self._queue.get_nowait()
                if kind == "show":
                    changed |= self._accept(value)
                elif kind == "clear":
                    self._lines.clear()
                    changed = True
                elif kind == "status":
                    message, error = value
                    self.status_label.config(text=message, fg=FG_ERROR if error else FG_DIM)
                elif kind == "detected" and self.source_picker.get() == AUTO:
                    self.detected_label.config(text=f"detected: {display(value)}")
        except queue.Empty:
            pass
        if self._lines and time.monotonic() - self._last_update > CLEAR_AFTER_S:
            self._lines.clear()
            changed = True
        if changed:
            self._render()
        self.root.after(30, self._poll)

    def _accept(self, subtitle: Subtitle) -> bool:
        phrase = subtitle.phrase
        old = self._lines.get(phrase.phrase_id)
        if old is not None and not phrase.supersedes(old.phrase):
            return False
        if old is None and len(self._lines) >= LINES and phrase.phrase_id < min(self._lines):
            return False  # older than everything on screen
        self._lines[phrase.phrase_id] = subtitle
        for stale in sorted(self._lines)[:-LINES]:
            del self._lines[stale]
        self._last_update = time.monotonic()
        return True

    def _render(self) -> None:
        shown = [self._lines[key] for key in sorted(self._lines)]
        shown = [None] * (LINES - len(shown)) + shown
        for index, (label, subtitle) in enumerate(zip(self.line_labels, shown)):
            if subtitle is None:
                label.config(text="")
                continue
            text = subtitle.text if subtitle.text is not None else subtitle.source_text
            newest = index == LINES - 1
            color = (FG_DRAFT if not subtitle.phrase.is_final or subtitle.text is None
                     else FG_FINAL if newest else FG_OLD)
            label.config(text=text, fg=color)
