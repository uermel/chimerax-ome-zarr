# vim: set expandtab shiftwidth=4 softtabstop=4:

from chimerax.core.toolshed import BundleAPI


class _MyAPI(BundleAPI):
    api_version = 1

    @staticmethod
    def run_provider(session, name, mgr, **kw):
        if mgr == session.open_command:
            if "OME-Zarr" in name:
                from .info import OMEZarrOpenerInfo

                return OMEZarrOpenerInfo()

            elif "ngff" in name:
                from .info import NGFFFetcherInfo

                return NGFFFetcherInfo()

    @staticmethod
    def register_command(bundle_info, command_info, logger):
        from .cmd import register_command

        register_command(command_info.name, logger)

    @staticmethod
    def get_class(name):
        if name == "LodstoneZarrModel":
            from .lodstone_adapter import LodstoneZarrModel

            return LodstoneZarrModel

        from .map_data.labels import OMELabelIndexGrid, OMELabelMaskGrid, OMEZarrSegmentation
        from .map_data.zarr_grid import WrappedZarrGrid, ZarrGrid, ZarrModel

        clsdict = {
            "ZarrModel": ZarrModel,
            "WrappedZarrGrid": WrappedZarrGrid,
            "ZarrGrid": ZarrGrid,
            "OMELabelIndexGrid": OMELabelIndexGrid,
            "OMELabelMaskGrid": OMELabelMaskGrid,
            "OMEZarrSegmentation": OMEZarrSegmentation,
        }

        return clsdict[name]


# Create the ``bundle_api`` object that ChimeraX expects.
bundle_api = _MyAPI()
