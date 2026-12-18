# vim: set expandtab shiftwidth=4 softtabstop=4:
"""Mouse mode that moves streamed OME-Zarr slices through their planes."""

from chimerax.mouse_modes import MouseMode

MODE_NAME = "omezarr plane"
# Pixels of vertical drag per plane of the displayed resolution.
DRAG_PIXELS_PER_PLANE = 6


def _slice_models(session):
    from .lodstone_adapter import LodstoneZarrModel

    return [
        model
        for model in session.models.list()
        if isinstance(model, LodstoneZarrModel) and model.slice_axis is not None and model.display
    ]


class PlaneMouseMode(MouseMode):
    """Scroll or drag to move streamed slices; one step is one displayed plane."""

    name = MODE_NAME

    def __init__(self, session):
        super().__init__(session)
        self._drag = 0.0
        self._wheel = 0.0

    def _move(self, planes: int) -> None:
        if not planes:
            return
        for model in _slice_models(self.session):
            model.set_plane(model.slice_index + planes * model.plane_step())
            axis = model.ome_zarr_metadata.multiscales.axes[model.slice_axis].name
            self.session.logger.status(f"{model.name}: plane {axis}={model.slice_index} of 0-{model.plane_count - 1}")

    def mouse_down(self, event):
        super().mouse_down(event)
        self._drag = 0.0

    def mouse_drag(self, event):
        _dx, dy = self.mouse_motion(event)
        self._drag += -dy / DRAG_PIXELS_PER_PLANE  # drag up moves to higher planes
        planes = int(self._drag)
        self._drag -= planes
        self._move(planes)

    def wheel(self, event):
        self._wheel += event.wheel_value()
        planes = int(self._wheel)
        self._wheel -= planes
        self._move(planes)

    def touchpad_two_finger_trans(self, event):
        self.wheel(event)


def enable_plane_mouse_mode(session) -> bool:
    """Register the mode once and bind Shift+wheel, Shift+right drag and Shift+two-finger swipe.

    Returns True when this call created the bindings.
    """
    ui = getattr(session, "ui", None)
    if ui is None or not ui.is_gui:
        return False
    modes = ui.mouse_modes
    if modes.named_mode(MODE_NAME) is not None:
        return False
    mode = PlaneMouseMode(session)
    modes.add_mode(mode)
    modes.bind_mouse_mode("wheel", ["shift"], mode)
    modes.bind_mouse_mode("right", ["shift"], mode)
    modes.bind_mouse_mode(trackpad_action="two finger swipe", trackpad_modifiers=["shift"], mode=mode)
    return True
