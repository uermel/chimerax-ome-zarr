# vim: set expandtab shiftwidth=4 softtabstop=4:
"""Commands for streamed OME-Zarr models."""

from chimerax.core.commands import CmdDesc, IntArg, ModelsArg, NonNegativeIntArg
from chimerax.core.errors import UserError


def _slice_models(session, models):
    from .lodstone_adapter import LodstoneZarrModel

    candidates = session.models.list() if models is None else models
    slices = [model for model in candidates if isinstance(model, LodstoneZarrModel) and model.slice_axis is not None]
    if not slices:
        raise UserError("No streamed OME-Zarr slices; open one with 'streaming true plane z'.")
    return slices


def omezarr_plane(session, models=None, index=None, step=None):
    """Move streamed OME-Zarr slices to another plane, or report their position."""
    if index is not None and step is not None:
        raise UserError("Give either index or step, not both.")
    for model in _slice_models(session, models):
        if index is not None:
            model.set_plane(index)
        elif step is not None:
            model.set_plane(model.slice_index + step)
        axis = model.ome_zarr_metadata.multiscales.axes[model.slice_axis].name
        session.logger.status(f"{model.name}: plane {axis}={model.slice_index} of 0-{model.plane_count - 1}")


omezarr_plane_desc = CmdDesc(
    optional=[("models", ModelsArg)],
    keyword=[("index", NonNegativeIntArg), ("step", IntArg)],
    synopsis="move streamed OME-Zarr slices to another plane",
)


def register_command(command_name, logger):
    from chimerax.core.commands import register

    if command_name == "omezarr plane":
        register(command_name, omezarr_plane_desc, omezarr_plane, logger=logger)
