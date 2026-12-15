import numpy as np


class MonitorCapture:
    """Capture one physical monitor using MSS, preferring the verified primary."""

    def __init__(self, monitor_index=None):
        try:
            import mss
        except ImportError as exc:
            raise RuntimeError("Monitor capture requires the mss package") from exc

        try:
            self._sct = mss.mss()
        except Exception as exc:
            raise RuntimeError("Could not initialize MSS monitor capture: {}".format(exc)) from exc
        monitors = self._sct.monitors
        if len(monitors) < 2:
            self.close()
            raise RuntimeError("MSS did not report any physical monitors")

        self.primary_index = self._find_primary_index(monitors)
        if monitor_index is None:
            if self.primary_index is None:
                self.close()
                raise RuntimeError(
                    "Could not verify the primary monitor. Specify --monitor-index "
                    "with an MSS physical monitor index (starting at 1)."
                )
            monitor_index = self.primary_index

        if monitor_index < 1 or monitor_index >= len(monitors):
            self.close()
            raise ValueError(
                "Monitor index {} is unavailable; MSS reports physical indexes 1-{}".format(
                    monitor_index, len(monitors) - 1
                )
            )

        self.monitor_index = monitor_index
        self.monitor = dict(monitors[monitor_index])
        self.is_primary = monitor_index == self.primary_index

    @staticmethod
    def _find_primary_index(monitors):
        """Match the Windows primary display rectangle to an MSS monitor entry."""
        try:
            import win32api

            for handle, _, _ in win32api.EnumDisplayMonitors(None, None):
                info = win32api.GetMonitorInfo(handle)
                if not info.get("Flags", 0) & 1:  # MONITORINFOF_PRIMARY
                    continue
                left, top, right, bottom = info["Monitor"]
                primary_rect = (left, top, right - left, bottom - top)
                for index, monitor in enumerate(monitors[1:], start=1):
                    rect = (
                        monitor["left"],
                        monitor["top"],
                        monitor["width"],
                        monitor["height"],
                    )
                    if rect == primary_rect:
                        return index
        except Exception:
            return None
        return None

    def get_screenshot(self):
        try:
            pixels = np.asarray(self._sct.grab(self.monitor))
        except Exception as exc:
            raise RuntimeError("Could not capture the selected monitor: {}".format(exc)) from exc
        if pixels.ndim != 3 or pixels.shape[2] < 3:
            raise RuntimeError("MSS returned an image with an unexpected format")
        return np.ascontiguousarray(pixels[:, :, :3])

    @staticmethod
    def crop_region(image, x1=525, y1=805, x2=1414, y2=975):
        height, width = image.shape[:2]
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Capture region coordinates are invalid")
        if x2 > width or y2 > height:
            raise ValueError(
                "Capture region (525, 805)-(1414, 975) is outside the selected "
                "monitor image ({}x{})".format(width, height)
            )
        return image[y1:y2, x1:x2].copy()

    def close(self):
        if getattr(self, "_sct", None) is not None:
            self._sct.close()
            self._sct = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()