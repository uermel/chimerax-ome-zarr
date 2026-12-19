"""Native ChimeraX integration and reader tests."""

from copy import deepcopy

import fsspec
import numpy as np
import pytest
import zarr
from lodstone import Layout, Plan, Planner, Region, ResidentWindow, Runtime, Tile, TileKey, Update, View

from src.info import NGFFFetcherInfo, OMEZarrOpenerInfo
from src.lodstone_adapter import (
    ChimeraXDispatcher,
    ChimeraXVolumeTarget,
    LodstoneVolumeController,
    LodstoneZarrModel,
    _pyramid_in_view,
    context_level_count,
    source_from_group,
)
from src.map_data.ome_metadata import (
    OMEZarrFormatError,
    bioformats2raw_series_paths,
    ome_zarr_group_kind,
    parse_labels_metadata,
    parse_ome_zarr_metadata,
    spatial_transform_angstrom,
)
from src.map_data.temporal_cache import TemporalReadAheadManager
from src.map_data.zarr_grid import WrappedZarrGrid, ZarrGridSlice, ZarrModel
from src.open import open_ome_zarr_from_fs, open_ome_zarr_from_store

pytestmark = pytest.mark.chimerax

AXIS_CASES = {
    "yx": (["space", "space"], (6, 8)),
    "zyx": (["space", "space", "space"], (4, 6, 8)),
    "tyx": (["time", "space", "space"], (2, 6, 8)),
    "cyx": (["channel", "space", "space"], (3, 6, 8)),
    "tcyx": (["time", "channel", "space", "space"], (2, 3, 6, 8)),
    "tzyx": (["time", "space", "space", "space"], (2, 4, 6, 8)),
    "czyx": (["channel", "space", "space", "space"], (3, 4, 6, 8)),
    "tczyx": (["time", "channel", "space", "space", "space"], (2, 3, 4, 6, 8)),
}


def _axes(axis_types):
    spatial_names = iter(("z", "y", "x") if axis_types.count("space") == 3 else ("y", "x"))
    axes = []
    for axis_type in axis_types:
        if axis_type == "time":
            axes.append({"name": "t", "type": "time", "unit": "second"})
        elif axis_type == "channel":
            axes.append({"name": "c", "type": "channel"})
        else:
            axes.append({"name": next(spatial_names), "type": "space", "unit": "nanometer"})
    return axes


def _create_array(group, zarr_format, name, data, chunks, dimension_names=None, shards=None):
    kwargs = {"name": name, "shape": data.shape, "dtype": data.dtype, "chunks": chunks}
    if zarr_format == 3:
        kwargs["dimension_names"] = dimension_names
        if shards is not None:
            kwargs["shards"] = shards
    array = group.create_array(**kwargs)
    array[:] = data
    return array


def _make_image(
    zarr_format,
    axis_types,
    shape,
    *,
    transforms=None,
    group_transforms=None,
    omero=None,
    shards=None,
    store=None,
    path=None,
):
    if store is None:
        store = zarr.storage.MemoryStore()
    group = zarr.create_group(store=store, path=path, zarr_format=zarr_format)
    axes = _axes(axis_types)
    names = tuple(axis["name"] for axis in axes)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    _create_array(
        group,
        zarr_format,
        "0",
        data,
        tuple(max(1, min(4, size)) for size in shape),
        dimension_names=names,
        shards=shards,
    )

    scale = [1.0] * len(shape)
    raw_multiscale = {
        "name": "image",
        "axes": axes,
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": transforms or [{"type": "scale", "scale": scale}],
            },
        ],
    }
    if group_transforms is not None:
        raw_multiscale["coordinateTransformations"] = group_transforms
    if zarr_format == 2:
        raw_multiscale["version"] = "0.4"
        attrs = {"multiscales": [raw_multiscale]}
        if omero is not None:
            attrs["omero"] = omero
        group.attrs.update(attrs)
    else:
        ome = {"version": "0.5", "multiscales": [raw_multiscale]}
        if omero is not None:
            ome["omero"] = omero
        group.attrs["ome"] = ome
    return group, data


def _add_coarse_level(group, zarr_format, data, scale):
    axes = group.attrs["multiscales"][0]["axes"] if zarr_format == 2 else group.attrs["ome"]["multiscales"][0]["axes"]
    names = tuple(axis["name"] for axis in axes)
    _create_array(
        group,
        zarr_format,
        "1",
        data,
        tuple(max(1, min(4, size)) for size in data.shape),
        dimension_names=names,
    )
    if zarr_format == 2:
        metadata = deepcopy(group.attrs["multiscales"])
        metadata[0]["datasets"].append(
            {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": scale}]},
        )
        group.attrs["multiscales"] = metadata
    else:
        metadata = deepcopy(group.attrs["ome"])
        metadata["multiscales"][0]["datasets"].append(
            {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": scale}]},
        )
        group.attrs["ome"] = metadata


def _make_bioformats2raw_collection(zarr_format, series_paths, *, explicit_series):
    store = zarr.storage.MemoryStore()
    root = zarr.create_group(store=store, zarr_format=zarr_format)
    if zarr_format == 2:
        root.attrs["bioformats2raw.layout"] = 3
    else:
        root.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}

    if explicit_series:
        ome_group = root.create_group("OME")
        if zarr_format == 2:
            ome_group.attrs["series"] = series_paths
        else:
            ome_group.attrs["ome"] = {"version": "0.5", "series": series_paths}

    for path in series_paths:
        _make_image(zarr_format, ["space", "space", "space"], (4, 6, 8), store=store, path=path)
    return root


def _add_label_image(source_group, zarr_format, axis_types, data, *, colors=None, properties=None, name="cells"):
    labels_group = source_group.create_group("labels")
    if zarr_format == 2:
        labels_group.attrs["labels"] = [name]
    else:
        labels_group.attrs["ome"] = {"version": "0.5", "labels": [name]}

    label_group = labels_group.create_group(name)
    axes = _axes(axis_types)
    dimension_names = tuple(axis["name"] for axis in axes)
    _create_array(
        label_group,
        zarr_format,
        "0",
        data,
        tuple(max(1, min(4, size)) for size in data.shape),
        dimension_names=dimension_names,
    )
    multiscale = {
        "name": name,
        "axes": axes,
        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1] * data.ndim}]}],
    }
    image_label = {
        "version": "0.4" if zarr_format == 2 else "0.5",
        "source": {"image": "../../"},
        "colors": colors or [],
        "properties": properties or [],
    }
    if zarr_format == 2:
        multiscale["version"] = "0.4"
        label_group.attrs.update({"multiscales": [multiscale], "image-label": image_label})
    else:
        label_group.attrs["ome"] = {
            "version": "0.5",
            "multiscales": [multiscale],
            "image-label": image_label,
        }
    return label_group


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize(("case", "axis_types_shape"), AXIS_CASES.items())
def test_supported_axis_combinations(zarr_format, case, axis_types_shape):
    del case
    axis_types, shape = axis_types_shape
    group, _ = _make_image(zarr_format, axis_types, shape)

    metadata = parse_ome_zarr_metadata(group)

    assert metadata.zarr_format == zarr_format
    assert metadata.ome_version == ("0.4" if zarr_format == 2 else "0.5")
    assert [axis.type for axis in metadata.multiscales.axes] == axis_types
    assert metadata.multiscales.spatial_ndim == axis_types.count("space")
    assert metadata.multiscales.datasets[0].path == "0"


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_omero_channel_metadata_is_normalized(zarr_format):
    omero = {
        "channels": [
            {
                "label": "DNA",
                "color": "3366FF",
                "active": False,
                "window": {"start": 1, "end": 10, "min": 0, "max": 255},
            },
        ],
    }
    group, _ = _make_image(zarr_format, ["channel", "space", "space"], (1, 6, 8), omero=omero)

    metadata = parse_ome_zarr_metadata(group)

    channel = metadata.omero.channels[0]
    assert channel.label == "DNA"
    assert channel.color == "3366FF"
    assert channel.active is False
    assert channel.window.end == 10


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_dataset_and_group_transforms_are_composed_and_converted(zarr_format):
    dataset_transforms = [
        {"type": "scale", "scale": [1, 2, 3]},
        {"type": "translation", "translation": [5, 6, 7]},
    ]
    group_transforms = [
        {"type": "scale", "scale": [1, 10, 10]},
        {"type": "translation", "translation": [0, 1, 2]},
    ]
    group, _ = _make_image(
        zarr_format,
        ["time", "space", "space"],
        (2, 6, 8),
        transforms=dataset_transforms,
        group_transforms=group_transforms,
    )

    metadata = parse_ome_zarr_metadata(group)
    dataset = metadata.multiscales.datasets[0]
    step, origin = spatial_transform_angstrom(metadata.multiscales, dataset)

    # Spatial units are nanometers, so values are multiplied by 10 Angstrom/nm.
    assert step == pytest.approx((200.0, 300.0))
    assert origin == pytest.approx((610.0, 720.0))


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_lodstone_source_preserves_axes_chunks_and_angstrom_transforms(zarr_format):
    group, data = _make_image(
        zarr_format,
        ["channel", "space", "space", "space"],
        (2, 4, 6, 8),
        transforms=[
            {"type": "scale", "scale": [1, 2, 3, 4]},
            {"type": "translation", "translation": [0, 5, 6, 7]},
        ],
    )

    source = source_from_group(group)
    level = source.pyramid.levels[0]

    assert source.pyramid.axes == ("c", "z", "y", "x")
    assert level.shape == data.shape
    assert level.chunks == (2, 4, 4, 4)
    # _make_image uses nanometers for spatial axes; Lodstone/ChimeraX share
    # Angstrom world coordinates at this boundary.
    np.testing.assert_allclose(np.diag(level.voxel_to_world), (1, 20, 30, 40, 1))
    np.testing.assert_allclose(level.voxel_to_world[:-1, -1], (0, 50, 60, 70))


def _grid_extent(grid):
    """Distance from the first to the last grid point along x, y, z."""
    return tuple((size - 1) * step for size, step in zip(reversed(grid.matrix.shape), grid.step, strict=True))


def test_lodstone_bounds_span_finest_level_when_coarsest_is_one_voxel(monkeypatch):
    # Deep pyramids end in a 1x1x1 level. Bounds built from it have zero size,
    # so ChimeraX would fit the camera onto a point inside the data.
    group, _data = _make_image(2, ["space", "space", "space"], (8, 12, 16))
    _add_coarse_level(group, 2, np.zeros((1, 1, 1), dtype=np.uint16), [8, 12, 16])
    metadata = parse_ome_zarr_metadata(group)
    source = source_from_group(group, metadata)
    assert source.pyramid.levels[-1].shape == (1, 1, 1)

    class Grid:
        def __init__(self, matrix, *, origin, step, name):
            self.matrix, self.origin, self.step, self.name = matrix, origin, step, name

    class Volume:
        def __init__(self, grid, session):
            self.grid, self.session, self.display = grid, session, False

        def update_drawings(self):
            pass

    monkeypatch.setattr("src.lodstone_adapter.ArrayGridData", Grid)
    monkeypatch.setattr(
        "src.lodstone_adapter.volume_from_grid_data",
        lambda grid, session, **_kwargs: Volume(grid, session),
    )
    session = type("Session", (), {"main_view": type("MainView", (), {"redraw_needed": False})()})()
    owner = type("Owner", (), {"session": session, "add": lambda self, models: None})()

    target = ChimeraXVolumeTarget(
        owner,
        source,
        metadata,
        (0, 1, 2),
        name="deep",
        channel_index=0,
        time_index=0,
        gpu_budget=1024**2,
    )

    bounds_grid = target._bounds_resource[1]
    finest_step, finest_origin = spatial_transform_angstrom(metadata.multiscales, metadata.multiscales.datasets[0])
    assert bounds_grid.origin == pytest.approx(tuple(reversed(finest_origin)))
    # Grid points spanning the first to last finest-level voxel centers (x, y, z).
    assert _grid_extent(bounds_grid) == pytest.approx(
        tuple((size - 1) * step for size, step in zip((16, 12, 8), reversed(finest_step), strict=True)),
    )


def test_lodstone_context_ends_at_first_level_that_fits_the_budget():
    # z, y, x levels of a deep pyramid; the tail shrinks to a single voxel.
    shapes = [(1024, 2048, 2048), (512, 1024, 1024), (256, 512, 512), (128, 256, 256), (2, 4, 4), (1, 1, 1)]
    arrays = [type("A", (), {"shape": shape, "dtype": np.dtype(np.uint8)})() for shape in shapes]
    # 256x512x512 bytes = 64 MiB fits exactly; nothing coarser is streamed.
    assert context_level_count(arrays, (0, 1, 2), max_extent=512, max_bytes=64 * 1024**2) == 3
    # A tighter byte budget moves the context one level coarser.
    assert context_level_count(arrays, (0, 1, 2), max_extent=512, max_bytes=8 * 1024**2) == 4
    # When no level fits, every level is kept.
    assert context_level_count(arrays[:2], (0, 1, 2), max_extent=512, max_bytes=64 * 1024**2) == 2

    group, _data = _make_image(2, ["space", "space", "space"], (8, 12, 16))
    _add_coarse_level(group, 2, np.zeros((1, 1, 1), dtype=np.uint16), [8, 12, 16])
    assert len(source_from_group(group).pyramid.levels) == 2
    limited = source_from_group(group, context_limits=(16, 1024**2))
    assert [level.shape for level in limited.pyramid.levels] == [(8, 12, 16)]


def test_lodstone_planning_skips_views_that_cannot_see_the_image():
    group, _data = _make_image(2, ["space", "space", "space"], (8, 12, 16))
    pyramid = source_from_group(group).pyramid

    level = pyramid.levels[0]
    extent_z, extent_y, extent_x = np.asarray(level.shape) * np.diag(level.voxel_to_world)[:3]

    def view(offset_x):
        # Orthographic clip transform for local (z, y, x) coordinates: the image
        # spans clip x in [-offset_x, 1 - offset_x], y in [0, 1], depth in [0, 1].
        world_to_clip = np.array(
            [
                [0, 0, 1 / extent_x, -offset_x],
                [0, 1 / extent_y, 0, 0],
                [1 / extent_z, 0, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        return View(
            displayed_axes=(0, 1, 2),
            index=(None, None, None),
            viewport=(100, 100),
            world_to_clip=world_to_clip,
        )

    assert _pyramid_in_view(pyramid, view(0.0))
    assert _pyramid_in_view(pyramid, view(1.5))  # partly visible
    assert not _pyramid_in_view(pyramid, view(3.0))  # entirely to one side


def test_lodstone_status_line_reports_planning_progress_and_completion():
    from types import SimpleNamespace

    def controller(phase, *, wanted=0, done=0, resident=0, read=0, level=None, shown=None):
        progress = done / wanted if wanted else 1.0
        status = (
            None
            if phase in {"starting", "planning"}
            else SimpleNamespace(wanted=wanted, resident=resident, progress=progress, bytes_read=read)
        )
        window = None if shown is None else SimpleNamespace(level=shown)
        return SimpleNamespace(
            phase=phase,
            last_status=status,
            planned_level=level,
            target=SimpleNamespace(current_window=window),
        )

    def message(*controllers):
        model = SimpleNamespace(
            status_title="cell",
            controllers=list(controllers),
            level_label=lambda level: f"level s{level}",
        )
        return LodstoneZarrModel.stream_status_message(model)

    assert message(controller("starting")) == "cell: fetching a coarse overview…"
    assert message(controller("planning"), controller("complete", shown=3)) == (
        "cell: choosing the detail to load for this view…"
    )
    assert (
        message(
            # resident includes blocks kept from the previous view; it must not inflate progress
            controller("loading", wanted=60, done=15, resident=90, read=2 * 1024**2, level=2),
            controller("loading", wanted=40, done=15, resident=70, read=1024**2, level=2),
        )
        == "cell: loading level s2 — 30/100 blocks (30%), 3.0 MiB read"
    )
    assert message(controller("complete", shown=2), controller("complete", shown=2)) == (
        "cell: showing level s2, loading complete"
    )
    assert message(controller("out of view")) == "cell: not in view"
    assert message(controller("failed"), controller("complete", shown=1)) == "cell: streaming failed, see the log"


def test_lodstone_target_uses_offset_bounded_resident_window(monkeypatch):
    group, _data = _make_image(
        3,
        ["time", "space", "space", "space"],
        (1, 20, 30, 40),
    )
    metadata = parse_ome_zarr_metadata(group)
    source = source_from_group(group, metadata)

    class Grid:
        def __init__(self, matrix, *, origin, step, name):
            self.matrix = matrix
            self.origin = origin
            self.step = step
            self.name = name
            self.changed = 0

        def values_changed(self):
            self.changed += 1

    class Volume:
        def __init__(self, grid, session):
            self.grid = grid
            self.session = session
            self.display = False
            self.deleted = False
            self.parameters = []
            self.drawing_updates = 0

        def update_drawings(self):
            self.drawing_updates += 1

        def set_parameters(self, **kwargs):
            self.parameters.append(kwargs)

        def delete(self):
            self.deleted = True

    monkeypatch.setattr("src.lodstone_adapter.ArrayGridData", Grid)
    monkeypatch.setattr(
        "src.lodstone_adapter.volume_from_grid_data",
        lambda grid, session, **_kwargs: Volume(grid, session),
    )

    session = type(
        "Session",
        (),
        {"main_view": type("MainView", (), {"redraw_needed": False})()},
    )()

    class Owner:
        def __init__(self):
            self.session = session
            self.children = []

        def add(self, models):
            self.children.extend(models)

    owner = Owner()
    target = ChimeraXVolumeTarget(
        owner,
        source,
        metadata,
        (1, 2, 3),
        name="bounded",
        channel_index=0,
        time_index=0,
        gpu_budget=1024**2,
    )
    bounds_grid = target._bounds_resource[1]
    assert _grid_extent(bounds_grid) == pytest.approx((390, 290, 190))
    key = TileKey(0, (0, 0, 0), (0, -1, -1, -1))
    region = Region((0, 4, 5, 6), (1, 8, 10, 12))
    tile = Tile(key, region, 0.0)
    plan = Plan((tile,), frozenset({key}), 0, (tile,))

    target.register_plan(plan, 1, "test")
    prepared = target.stage_prepare(None, plan)
    lease = target.prepare(None, plan, prepared)
    window = target.resident.windows[0]

    assert window.data.shape == (1, 4, 5, 6)
    assert window.nbytes < np.prod(source.pyramid.levels[0].shape) * 2
    assert lease.available_keys == frozenset()
    assert lease.pending_keys == frozenset({key})

    changes = target.stage(
        [
            Update(
                key,
                region,
                np.ones(region.shape, dtype=np.uint16),
                source.pyramid.levels[0].voxel_to_world,
            ),
        ],
    )
    target.apply(changes)
    assert target.current_window is None
    assert lease.available_keys == frozenset({key})
    stale_publications = target.stage_phase(None, plan, 0)
    target.invalidate_request(2)
    target.phase_complete(None, plan, 0, stale_publications)
    assert window not in target.resources

    target.register_plan(plan, 3, "test")
    publications = target.stage_phase(None, plan, 0)
    target.phase_complete(None, plan, 0, publications)
    _live_buffer, published_grid, published_volume = target.resources[window]
    assert target.current_window is window
    assert published_grid.matrix.shape == (4, 5, 6)
    assert published_grid.origin == pytest.approx((60, 50, 40))
    assert published_volume.drawing_updates == 1
    assert target._bounds_resource is None
    target.complete(None, plan)

    assert np.all(published_grid.matrix == 1)
    assert not np.shares_memory(window.data, published_grid.matrix)
    assert target.resident.active == {0: window}
    assert target._bounds_resource is None

    changes = target.stage(
        [
            Update(
                key,
                region,
                np.full(region.shape, 2, dtype=np.uint16),
                source.pyramid.levels[0].voxel_to_world,
            ),
        ],
    )
    target.apply(changes)
    assert np.all(published_grid.matrix == 1)
    publications = target.stage_phase(None, plan, 0)
    target.phase_complete(None, plan, 0, publications)
    _buffer, replacement_grid, replacement_volume = target.resources[window]

    assert published_volume.deleted
    assert replacement_volume.display
    assert np.all(replacement_grid.matrix == 2)
    assert any(record.operation == "snapshot_copy_and_range" and record.thread == "cpu" for record in target.timeline)
    assert all(record.bytes_processed == 0 for record in target.timeline if record.operation == "target.apply")


def test_lodstone_target_keeps_coarse_context_and_user_contrast(monkeypatch):
    group, _fine = _make_image(
        3,
        ["time", "space", "space", "space"],
        (1, 8, 8, 8),
    )
    coarse = np.arange(1, 65, dtype=np.uint16).reshape(1, 4, 4, 4)
    _add_coarse_level(group, 3, coarse, [1, 2, 2, 2])
    metadata = parse_ome_zarr_metadata(group)
    source = source_from_group(group, metadata)

    class Grid:
        def __init__(self, array, *, origin, step, name):
            self.array = array
            self.origin = origin
            self.step = step
            self.name = name
            self.changed = 0

        def values_changed(self):
            self.changed += 1

    class Volume:
        def __init__(self, grid, session):
            self.grid = grid
            self.session = session
            self.display = False
            self.deleted = False
            self.image_levels = [(0.0, 0.0), (1.0, 1.0)]
            self.image_colors = [(1.0, 1.0, 1.0, 1.0)] * 2
            self.image_brightness_factor = 1.0
            self.transparency_depth = 0.5
            self.default_rgba = (1.0, 1.0, 1.0, 1.0)
            self.change_callbacks = []

        def add_volume_change_callback(self, callback):
            self.change_callbacks.append(callback)

        def update_drawings(self):
            return None

        def set_parameters(self, **kwargs):
            for name, value in kwargs.items():
                setattr(self, name, list(value) if name in {"image_levels", "image_colors"} else value)
            changes = []
            if "image_levels" in kwargs:
                changes.append("thresholds changed")
            if set(kwargs) - {"image_levels"}:
                changes.append("colors changed")
            for callback in tuple(self.change_callbacks):
                for change in changes:
                    callback(self, change)

        def delete(self):
            self.deleted = True

    monkeypatch.setattr("src.lodstone_adapter.ArrayGridData", Grid)
    monkeypatch.setattr(
        "src.lodstone_adapter.volume_from_grid_data",
        lambda grid, session, **_kwargs: Volume(grid, session),
    )
    session = type(
        "Session",
        (),
        {"main_view": type("MainView", (), {"redraw_needed": False})()},
    )()

    class Owner:
        def __init__(self):
            self.session = session
            self.children = []

        def add(self, models):
            self.children.extend(models)

    target = ChimeraXVolumeTarget(
        Owner(),
        source,
        metadata,
        (1, 2, 3),
        name="clipmap",
        channel_index=0,
        time_index=0,
        gpu_budget=1024**2,
    )
    assert target.layout(None, source.pyramid).mixed_lod
    assert target.layout(None, source.pyramid).focus_depth_weight == 0.5
    assert target.layout(None, source.pyramid).focus_depth_target == 0.5

    selection = (0, -1, -1, -1)
    coarse_key = TileKey(1, (0, 0, 0), selection)
    fine_key = TileKey(0, (0, 0, 0), selection)
    coarse_region = Region((0, 0, 0, 0), (1, 4, 4, 4))
    fine_region = Region((0, 0, 0, 0), (1, 6, 6, 6))
    coarse_tile = Tile(coarse_key, coarse_region, 0.0, 0)
    fine_tile = Tile(fine_key, fine_region, 0.0, 1)
    plan = Plan(
        (coarse_tile, fine_tile),
        frozenset({coarse_key, fine_key}),
        0,
        (coarse_tile, fine_tile),
    )
    target.register_plan(plan, 1, "test")
    prepared = target.stage_prepare(None, plan)
    target.prepare(None, plan, prepared)
    sparse_focus = np.full(fine_region.shape, 100, dtype=np.uint16)
    target.stage(
        [
            Update(
                coarse_key,
                coarse_region,
                coarse,
                source.pyramid.levels[1].voxel_to_world,
            ),
            Update(
                fine_key,
                fine_region,
                sparse_focus,
                source.pyramid.levels[0].voxel_to_world,
            ),
        ],
    )

    target.phase_complete(None, plan, 0, target.stage_phase(None, plan, 0))
    context_window, (_base, context_grid, context_volume) = target._front_resources[1]
    assert context_volume.display
    # ChimeraX's default image levels: dark at the 10th percentile, 0.8 at the
    # 99th, full at the maximum, so dim background does not fill the box.
    low, mid, high = context_volume.image_levels
    assert low == (pytest.approx(np.quantile(coarse, 0.10)), 0.0)
    assert mid == (pytest.approx(np.quantile(coarse, 0.99)), 0.8)
    assert high == (64.0, 1.0)

    target.phase_complete(None, plan, 1, target.stage_phase(None, plan, 1))
    _focus_window, (_focus, _focus_grid, focus_volume) = target._front_resources[0]
    assert context_window.level == 1
    assert context_volume.display and focus_volume.display
    assert focus_volume.image_levels == context_volume.image_levels
    # Coarse samples 0 and 1 are drawn out to centers 0.5 .. 2.5, inside the
    # detail's centers 0.25 .. 2.75 (coarse units); sample 2 reaches 3.5.
    hidden = context_grid.array.reshape(4, 4, 4) == 0
    assert hidden[:2, :2, :2].all() and np.count_nonzero(hidden) == 8

    focus_volume.set_parameters(image_levels=[(20.0, 0.0), (40.0, 1.0)])
    assert context_volume.image_levels == [(20.0, 0.0), (40.0, 1.0)]

    target.complete(None, plan)
    assert set(target.resident.active) == {0, 1}
    assert set(target._front_resources) == {0, 1}


def test_lodstone_snapshot_is_immutable_and_upload_bounded():
    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target.displayed_axes = (1, 2, 3)
    target.max_focus_dimension = 8
    target.snapshot_budget = 64
    target.upload_budget = 64
    region = Region((0, 10, 20, 30), (1, 18, 28, 38))
    window = ResidentWindow(
        0,
        region,
        np.ones(region.shape, dtype=np.uint16),
        np.eye(5),
    )

    snapshot, bounded_region = target._bounded_snapshot(window)

    assert snapshot.nbytes <= 64
    assert not snapshot.flags.writeable
    assert all(size <= 8 for size in snapshot.shape)
    assert bounded_region.start != region.start
    with pytest.raises(ValueError):
        snapshot[...] = 2


def _slice_pyramid():
    from types import SimpleNamespace

    def level(scale, offset, shape):
        transform = np.diag([scale, scale, scale, 1.0])
        transform[:3, 3] = offset
        return SimpleNamespace(voxel_to_world=transform, shape=shape)

    # Level 1 halves level 0, with OME's half-voxel offset between centers.
    return SimpleNamespace(levels=[level(1.0, 0.0, (16, 16, 16)), level(2.0, 0.5, (8, 8, 8))])


def test_lodstone_slice_snapshot_keeps_only_the_selected_plane():
    # Overview tiles span whole chunks along the hidden axis. Drawn opaque,
    # the extra planes of a coarse context window would hide the detail plane.
    from types import SimpleNamespace

    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target.source = SimpleNamespace(pyramid=_slice_pyramid())
    target.displayed_axes = (0, 1, 2)
    target.slice_axis = 0
    target.slice_index = 9
    target.max_focus_dimension = 64
    target.snapshot_budget = target.upload_budget = 1024**2
    region = Region((0, 0, 0), (8, 8, 8))
    planes = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None], region.shape).copy()
    window = ResidentWindow(1, region, planes, np.eye(4))

    snapshot, bounded_region = target._bounded_snapshot(window)

    # Finest plane 9 lies at world 9, nearest level-1 plane (9 - 0.5) / 2 = 4.25.
    assert snapshot.shape == (1, 8, 8)
    assert np.all(snapshot == 4)
    assert bounded_region == Region((4, 0, 0), (5, 8, 8))


def test_lodstone_slice_plane_change_reslices_resident_context_at_once():
    # The coarse context window holds many planes. Moving the slice must show
    # the new plane from it right away instead of sliding the old image along.
    import threading
    from types import SimpleNamespace

    from src.lodstone_adapter import PreparedPublication

    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target.source = SimpleNamespace(pyramid=_slice_pyramid())
    target.resident = SimpleNamespace(lock=threading.Lock())
    target.displayed_axes = (0, 1, 2)
    target.slice_axis = 0
    target.slice_index = 9
    target.max_focus_dimension = 64
    target.snapshot_budget = target.upload_budget = 1024**2
    target._context_level = 1
    target._masked_focus = None
    target._front_resource = None
    target._channel_active = lambda: True
    target._place_slice_volume = lambda volume, level: None
    target._refresh_proxy = lambda: None
    target.redraw = lambda: None
    target.parent = None

    region = Region((0, 0, 0), (8, 8, 8))
    planes = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None], region.shape).copy()
    context_window = ResidentWindow(1, region, planes, np.eye(4))
    focus_window = ResidentWindow(0, Region((9, 0, 0), (10, 16, 16)), np.full((1, 16, 16), 3, np.uint8), np.eye(4))

    def resource(window):
        array, snapshot_region = target._bounded_snapshot(window)
        grid = SimpleNamespace(array=array, values_changed=lambda: None)
        volume = type("Volume", (), {"deleted": False, "display": True, "data": grid})()
        publication = PreparedPublication(
            request_epoch=1,
            channel=0,
            level=window.level,
            region=snapshot_region,
            array=array,
            transform=window.transform,
            coverage=None,
            bytes=array.nbytes,
            value_range=None,
            reason="test",
        )
        return (array, grid, volume), publication

    context_resource, context_publication = resource(context_window)
    back_resource, back_publication = resource(context_window)
    back_resource[2].display = False
    focus_resource, focus_publication = resource(focus_window)
    # The window's newest volume is a back buffer not shown yet; the front
    # volume on screen is a different one and must follow the plane too.
    target.resources = {context_window: back_resource, focus_window: focus_resource}
    target._front_resources = {1: (context_window, context_resource), 0: (focus_window, focus_resource)}
    target._back_resources = {1: (context_window, back_resource)}
    target._publication_context = {
        context_resource[2]: context_publication,
        back_resource[2]: back_publication,
        focus_resource[2]: focus_publication,
    }
    target.current_window = focus_window
    assert np.all(context_resource[1].array == 4)

    # Finest plane 13 maps to level-1 plane (13 - 0.5) / 2 = 6.25 -> 6.
    target.slice_index = 13
    target.plane_changed()

    base, grid, volume = target._front_resources[1][1]
    assert volume is context_resource[2]
    assert np.all(grid.array == 6) and base is grid.array
    assert volume.display
    assert target._publication_context[volume].region == Region((6, 0, 0), (7, 8, 8))
    back_base, back_grid, back_volume = target.resources[context_window]
    assert back_volume is back_resource[2] and target._back_resources[1][1][0] is back_base
    assert np.all(back_grid.array == 6) and not back_volume.display
    # The one-plane focus window cannot follow; it hides until restreamed.
    assert not focus_resource[2].display


def test_lodstone_slice_view_is_planned_at_the_plane_depth():
    from types import SimpleNamespace

    controller = LodstoneVolumeController.__new__(LodstoneVolumeController)
    controller.source = SimpleNamespace(pyramid=_slice_pyramid())
    controller.index = (9, None, None)
    assert controller._plane_world_position(0) == pytest.approx(9.0)

    controller._signature = controller._active_coverage = "previous"
    controller.set_index((10, None, None))
    assert controller.index == (10, None, None)
    # A new plane must replan although the camera has not moved.
    assert controller._signature is None and controller._active_coverage is None


def test_lodstone_slice_masks_context_whose_plane_sits_at_another_depth():
    # A coarse context plane's center rarely matches the detail plane's depth.
    # Masking must still clear the context under the detail, or the context
    # drawn nearer the camera hides the streamed detail.
    from types import SimpleNamespace

    from src.lodstone_adapter import PreparedPublication

    def publication(level, region, array, transform):
        return PreparedPublication(
            request_epoch=1,
            channel=0,
            level=level,
            region=region,
            array=array,
            transform=transform,
            coverage=None,
            bytes=array.nbytes,
            value_range=None,
            reason="test",
        )

    coarse = np.diag([4.0, 4.0, 4.0, 1.0])
    coarse[:3, 3] = 1.5
    # Finest plane 8 (center 1.625 in coarse coordinates) rounds to coarse
    # plane 2, but its extent [1.625, 1.875] lies inside coarse plane 1.
    context = publication(1, Region((2, 0, 0), (3, 4, 4)), np.full((1, 4, 4), 7, np.uint8), coarse)
    focus = publication(0, Region((8, 0, 0), (9, 8, 8)), np.full((1, 8, 8), 5, np.uint8), np.eye(4))

    half = np.zeros((1, 8, 8), np.uint8)
    half[0, :, :4] = 5
    # Finest centers sit at coarse -0.25 .. 1.5. Coarse sample 0 is drawn out to
    # the next center, 0.5 .. 1.5, inside the detail; sample 1 reaches 2.5,
    # beyond it, and hiding it would leave a seam. Half the detail covers neither.
    full_mask = np.full((4, 4), 7)
    full_mask[0, 0] = 0
    half_mask = np.full((4, 4), 7)
    for data, expected in ((focus.array, full_mask), (half, half_mask)):
        grid = SimpleNamespace(array=None)
        volume = object()
        target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
        target.displayed_axes = (0, 1, 2)
        target.slice_axis = 0
        target._context_level = 1
        target._masked_focus = None
        target._front_resources = {1: (None, (context.array, grid, volume))}
        target._publication_context = {volume: context}

        target._mask_context(publication(0, focus.region, data, np.eye(4)))

        np.testing.assert_array_equal(grid.array[0], expected)


def test_chimerax_dispatcher_drains_cheap_callbacks_within_a_frame_budget():
    import time

    from src.lodstone_adapter import DISPATCH_BUDGET_MS

    class Triggers:
        def add_handler(self, _name, callback):
            self.callback = callback
            return type("Handler", (), {"remove": lambda self: None})()

    triggers = Triggers()
    dispatcher = ChimeraXDispatcher(type("Session", (), {"triggers": triggers})())
    calls = []

    def slow():
        calls.append("slow")
        time.sleep(DISPATCH_BUDGET_MS / 1000 * 1.5)

    dispatcher(lambda: calls.append(1))
    dispatcher(lambda: calls.append(2))
    dispatcher(slow)
    dispatcher(lambda: calls.append(3))

    # Cheap callbacks share one graphics cycle; a slow one ends the cycle.
    triggers.callback()
    assert calls == [1, 2, "slow"]
    triggers.callback()
    assert calls == [1, 2, "slow", 3]


def test_lodstone_volume_deletion_is_idempotent():
    class Manager:
        def __init__(self):
            self._volumes_to_update = set()
            self._displayed_volumes_to_update = set()

    class Volume:
        def __init__(self):
            self.deleted = False
            self.display = True
            self.session = type("Session", (), {})()
            self.session._volume_update_manager = Manager()
            self.session._volume_update_manager._volumes_to_update.add(self)
            self.session._volume_update_manager._displayed_volumes_to_update.add(self)
            self.delete_calls = 0

        def delete(self):
            if self.deleted:
                raise RuntimeError("deleted twice")
            self.deleted = True
            self.delete_calls += 1

    volume = Volume()
    ChimeraXVolumeTarget._delete_volume(volume)
    ChimeraXVolumeTarget._delete_volume(volume)

    assert volume.deleted
    assert not volume.display
    assert volume.delete_calls == 1
    assert not volume.session._volume_update_manager._volumes_to_update
    assert not volume.session._volume_update_manager._displayed_volumes_to_update


def _plane_model():
    from types import SimpleNamespace

    model = LodstoneZarrModel.__new__(LodstoneZarrModel)
    model.ome_zarr_metadata = SimpleNamespace(multiscales=SimpleNamespace(spatial_indices=(0, 1, 2)))
    return model


def test_lodstone_proxy_planes_follow_orthoplanes_and_single_planes():
    from types import SimpleNamespace

    model = _plane_model()

    def proxy(mode, shown, positions, region):
        rendering = SimpleNamespace(image_mode=mode, orthoplanes_shown=shown, orthoplane_positions=positions)
        return SimpleNamespace(rendering_options=rendering, region=(*region, (1, 1, 1)))

    full = ((0, 0, 0), (9, 9, 9))
    # ChimeraX orders orthoplanes x, y, z; data axes are z, y, x.
    assert model._proxy_planes(proxy("orthoplanes", (True, False, True), (5, 6, 7), full)) == {2: 5, 0: 7}
    assert model._proxy_planes(proxy("full region", (False,) * 3, (0, 0, 0), ((0, 0, 4), (9, 9, 4)))) == {0: 4}
    assert model._proxy_planes(proxy("full region", (False,) * 3, (0, 0, 0), ((3, 0, 0), (3, 9, 9)))) == {2: 3}
    assert model._proxy_planes(proxy("full region", (False,) * 3, (0, 0, 0), full)) is None


def test_lodstone_unstreamed_image_modes_return_to_streamed_planes():
    # Tilted slabs and box faces need data off the streamed planes; the proxy
    # goes back to what is streamed instead of drawing an empty slab.
    from types import SimpleNamespace

    model = _plane_model()
    model._name = "cell"
    model.slice_axis, model.slice_index = 0, 40
    model._syncing_region = False
    messages = []
    model.session = SimpleNamespace(logger=SimpleNamespace(status=lambda message, **_kw: messages.append(message)))
    model.set_planes = lambda planes: pytest.fail("an unstreamed mode must not change the streams")

    class Proxy:
        def __init__(self):
            self.rendering_options = SimpleNamespace(
                image_mode="tilted slab",
                orthoplanes_shown=(False,) * 3,
                orthoplane_positions=(1, 2, 3),
            )
            self.region = ((0, 0, 0), (99, 99, 99), (4, 4, 4))
            self.data = SimpleNamespace(size=(5000, 3000, 100))

        def set_parameters(self, **options):
            for name, value in options.items():
                setattr(self.rendering_options, name, value)

        def new_region(self, ijk_min, ijk_max, ijk_step, **_kw):
            self.region = (tuple(ijk_min), tuple(ijk_max), tuple(ijk_step))

    single = Proxy()
    model.planes = {0: 40}
    LodstoneZarrModel._proxy_changed(model, single, "rendering options changed")
    assert single.rendering_options.image_mode == "full region"
    # The overview step returns to the proxy's normal in-plane sampling.
    assert single.region == ((0, 0, 40), (99, 99, 40), (5, 5, 1))
    assert "tilted slab is not available" in messages[-1]

    ortho = Proxy()
    ortho.rendering_options.image_mode = "box faces"
    model.planes = {0: 40, 2: 7}
    LodstoneZarrModel._proxy_changed(model, ortho, "rendering options changed")
    assert ortho.rendering_options.image_mode == "orthoplanes"
    assert ortho.rendering_options.orthoplanes_shown == (True, False, True)
    assert ortho.rendering_options.orthoplane_positions == (7, 2, 40)


def test_lodstone_set_planes_reuses_moves_and_closes_axis_streams():
    from types import SimpleNamespace

    events = []

    class Target:
        def __init__(self, axis, index):
            self.slice_axis, self.slice_index = axis, index
            self.channel_index = 0
            self._display_state = f"state-{axis}"

        def plane_changed(self):
            events.append(("plane", self.slice_axis, self.slice_index))

        def close(self):
            events.append(("close target", self.slice_axis))

    class Controller:
        def __init__(self, axis, index):
            self.target = Target(axis, index)
            self.index = [None, None, None]

        def set_index(self, selection):
            events.append(("index", self.target.slice_axis, tuple(selection)))

        def close(self):
            events.append(("close", self.target.slice_axis))

    model = _plane_model()
    model.source = SimpleNamespace(pyramid=SimpleNamespace(levels=[SimpleNamespace(shape=(100, 200, 300))]))
    model.session = SimpleNamespace(main_view=SimpleNamespace(redraw_needed=False))
    model.report_stream_status = lambda: None
    created = []

    def create_stream(axis, index, stream_axes=None, display_states=None):
        created.append((axis, index, display_states))
        return [Controller(axis, index)]

    model._create_stream = create_stream
    model.slice_axis, model.slice_index = 0, 50
    model.planes = {0: 50}
    model.streams = {0: [Controller(0, 50)]}
    model._update_controllers()

    # Orthoplanes: keep the z stream (moved), add y and x streams.
    model.set_planes({0: 60, 1: 70, 2: 999})
    assert [(axis, index) for axis, index, _states in created] == [(1, 70), (2, 299)]
    assert created[0][2] == {0: "state-0"}
    assert ("plane", 0, 60) in events and ("index", 0, (60, None, None)) in events
    assert set(model.streams) == {0, 1, 2} and len(model.controllers) == 3
    assert (model.slice_axis, model.slice_index) == (0, 60)

    # Back to a single plane along x: the other streams close.
    events.clear()
    model.set_planes({2: 10})
    assert set(model.streams) == {2}
    assert {("close", 0), ("close target", 0), ("close", 1), ("close target", 1)} <= set(events)
    assert (model.slice_axis, model.slice_index) == (2, 10)


def test_lodstone_planes_present_levels_independently():
    activated = []

    class Target:
        def __init__(self, axis):
            self.slice_axis = axis
            self._back_resources = {}
            self._context_level = 3

        def _activate_back(self, level):
            self._back_resources.pop(level)
            activated.append(self.slice_axis)

        def _flush_deferred_retired(self):
            pass

    targets = [Target(0), Target(2)]
    model = type("StreamingModel", (), {})()
    model.controllers = [type("Controller", (), {"target": target})() for target in targets]
    model.session = type("Session", (), {"main_view": type("MainView", (), {"redraw_needed": False})()})()
    model.dispatcher = lambda callback: None
    targets[0]._back_resources[1] = (object(), object())

    # The x plane has nothing at level 1 yet; that must not hold back z.
    LodstoneZarrModel.present_lodstone_level(model, 1, targets[0])

    assert activated == [0]


def test_lodstone_multichannel_back_buffers_switch_before_fronts_retire():
    events = []

    class Target:
        def __init__(self, channel):
            self.channel = channel
            self._back_resources = {}

        def _activate_back(self, level):
            self._back_resources.pop(level)
            events.append(("activate", self.channel))
            return (None, None, f"front-{self.channel}")

        def _delete_volume(self, volume):
            events.append(("delete", volume))

        def _flush_deferred_retired(self):
            events.append(("flush", self.channel))

    targets = [Target(0), Target(1)]
    model = type("StreamingModel", (), {})()
    model.controllers = [type("Controller", (), {"target": target})() for target in targets]
    model.session = type(
        "Session",
        (),
        {"main_view": type("MainView", (), {"redraw_needed": False})()},
    )()
    queued = []
    model.dispatcher = queued.append
    targets[0]._back_resources[0] = (object(), object())

    LodstoneZarrModel.present_lodstone_level(model, 0)

    assert events == []
    targets[1]._back_resources[0] = (object(), object())

    LodstoneZarrModel.present_lodstone_level(model, 0)

    assert events[:2] == [("activate", 0), ("activate", 1)]
    assert len(queued) == 1
    assert len(events) == 2
    queued.pop()()
    assert events[2:4] == [("delete", "front-0"), ("delete", "front-1")]


def test_lodstone_context_phase_keeps_previous_focus_until_detail_is_ready():
    events = []

    class Target:
        _planned_target_level = 0
        _context_level = 2

        def __init__(self):
            self._back_resources = {2: (object(), object())}

        def _activate_back(self, level):
            self._back_resources.pop(level)
            events.append(("activate", level))
            return None

        def _hide_other_focus_levels(self, level):
            events.append(("hide", level))

        def _retain_clipmap_levels(self, levels):
            events.append(("retain", levels))

        def _flush_deferred_retired(self):
            events.append(("flush",))

    target = Target()
    model = type("StreamingModel", (), {})()
    model.controllers = [type("Controller", (), {"target": target})()]
    model.session = type(
        "Session",
        (),
        {"main_view": type("MainView", (), {"redraw_needed": False})()},
    )()
    queued = []
    model.dispatcher = queued.append

    LodstoneZarrModel.present_lodstone_level(model, 2)
    queued.pop()()

    assert events == [("activate", 2)]


def test_lodstone_streaming_steps_through_timepoints():
    from chimerax.core.session import Session

    group, _data = _make_image(
        3,
        ["time", "space", "space", "space"],
        (3, 4, 6, 8),
    )
    session = Session("OME-Zarr Lodstone time-series test", offscreen_rendering=True)

    # A time series opens at its first timepoint and streams any other.
    model = LodstoneZarrModel("time series", session, group)
    try:
        assert model.time_count == 3 and model.time_index == 0
        assert {tuple(controller.index) for controller in model.controllers} == {(0, None, None, None)}

        model.set_time(2)
        assert {controller.target.time_index for controller in model.controllers} == {2}
        assert {tuple(controller.index) for controller in model.controllers} == {(2, None, None, None)}
        assert model.status_title == "time series t=2"
        model.set_time(9)
        assert model.time_index == 2
    finally:
        model.delete()

    model = LodstoneZarrModel("time series", session, group, time_index=1)
    try:
        assert {controller.target.time_index for controller in model.controllers} == {1}
    finally:
        model.delete()

    with pytest.raises(OMEZarrFormatError, match="available range 0-2"):
        LodstoneZarrModel("time series", session, group, time_index=3)


def test_lodstone_streamed_time_series_drives_the_model_like_a_map_series():
    from types import SimpleNamespace

    from src.lodstone_adapter import StreamedTimeSeries

    calls = []
    model = SimpleNamespace(time_index=0, time_count=4, set_time=calls.append)
    proxy = SimpleNamespace(name="cell - GFP", deleted=False, shown=lambda: True, data=SimpleNamespace(size=(8, 6, 4)))
    series = StreamedTimeSeries(model, proxy)

    assert series.number_of_times() == 4 and len(series.maps) == 4
    assert series.grid_size() == (8, 6, 4)
    series.show_time(3)
    assert calls == [3]
    assert series.time_shown(0) and not series.time_shown(3)


def test_lodstone_new_timepoint_hides_detail_of_the_previous_one():
    from src.lodstone_adapter import PreparedPublication

    def publication(level, time):
        array = np.ones((1, 2, 2), np.uint8)
        return PreparedPublication(
            1,
            0,
            level,
            Region((time, 0, 0, 0), (time + 1, 1, 2, 2)),
            array,
            np.eye(5),
            None,
            4,
            None,
            "test",
        )

    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target._time_axis = 0
    target.time_index = 0
    volume = type("Volume", (), {"display": True, "deleted": False})
    context, focus = volume(), volume()
    target._front_resources = {2: (None, (None, None, context)), 0: (None, (None, None, focus))}
    target._publication_context = {context: publication(2, 0), focus: publication(0, 0)}

    target.set_time(1)
    # Nothing of time 1 is shown yet: keep time 0 rather than nothing.
    target._hide_stale_times(context)
    assert context.display and focus.display

    target._publication_context[context] = publication(2, 1)
    target._hide_stale_times(context)
    assert context.display and not focus.display


def test_lodstone_context_level_fills_in_only_while_nothing_else_is_shown():
    from types import SimpleNamespace

    from src.lodstone_adapter import PreparedPublication

    def publication(level, time):
        array = np.ones((1, 2, 2), np.uint8)
        region = Region((time, 0, 0, 0), (time + 1, 1, 2, 2))
        return PreparedPublication(1, 0, level, region, array, np.eye(5), None, 4, None, "test")

    def change(level, loaded):
        return SimpleNamespace(window=SimpleNamespace(level=level, key_regions={0: None} if loaded else {}))

    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target._time_axis = 0
    target.time_index = 0
    target._planned_target_level = 0
    target._context_level = 2
    target._front_resources = {}
    target._publication_context = {}

    # The empty detail window does not hide a filling context window.
    assert target._progress_level([change(0, False), change(2, True)]) == 2
    assert target._progress_level([change(0, True), change(2, True)]) == 0

    volume = type("Volume", (), {})
    context = volume()
    target._front_resources = {2: (None, (None, None, context))}
    target._publication_context = {context: publication(2, 0)}
    assert target._progress_level([change(2, True)]) == 2

    # Another timepoint stays on screen until its context has fully loaded.
    target.time_index = 1
    assert target._progress_level([change(2, True)]) is None


def test_lodstone_in_place_refresh_rebuilds_multichannel_blend():
    from types import SimpleNamespace

    from src.lodstone_adapter import _grid_values_changed

    calls = []
    grid = SimpleNamespace(values_changed=lambda: calls.append("grid"))
    blend = SimpleNamespace(map_values_changed=lambda: calls.append("blend"))
    _grid_values_changed(grid, SimpleNamespace(_image=SimpleNamespace(_blend_image=blend)))
    assert calls == ["grid", "blend"]

    calls.clear()
    _grid_values_changed(grid, SimpleNamespace(_image=None))
    assert calls == ["grid"]


@pytest.mark.parametrize(
    ("start", "values", "expected"),
    [
        # Detail centers at coarse 2.125 .. 5.875: samples 3 and 4 are drawn
        # (center to neighbouring center) entirely over loaded detail.
        (8, np.ones(16), [0, 0, 0, 1, 1, 0, 0, 0]),
        # From the image edge, where the context starts at its first center.
        (0, np.ones(24), [1, 1, 1, 1, 1, 0, 0, 0]),
        # One missing detail sample keeps the two coarse samples drawn over it.
        (0, np.r_[np.ones(12), 0, np.ones(11)], [1, 1, 0, 0, 1, 0, 0, 0]),
    ],
)
def test_lodstone_context_hides_only_samples_drawn_over_loaded_detail(start, values, expected):
    from src.lodstone_adapter import PreparedPublication, _hidden_context

    def publication(region, array, scale):
        transform = np.diag([1.0, 1.0, scale, 1.0])
        return PreparedPublication(1, 0, 0, region, array, transform, None, array.nbytes, None, "test")

    focus_array = np.asarray(values, np.uint8).reshape(1, 1, -1)
    focus = publication(Region((0, 0, start), (1, 1, start + focus_array.shape[2])), focus_array, 1.0)
    context = publication(Region((0, 0, 0), (1, 1, 8)), np.ones((1, 1, 8), np.uint8), 4.0)

    hidden = _hidden_context((1, 1, 8), context, focus, (0, 1, 2), None)

    np.testing.assert_array_equal(hidden[0, 0], expected)


def test_lodstone_context_hiding_with_rotated_levels_keeps_a_rim():
    from src.lodstone_adapter import PreparedPublication, _hidden_context

    def publication(region, array, transform):
        return PreparedPublication(1, 0, 0, region, array, transform, None, array.nbytes, None, "test")

    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    flip[1:3, 3] = 8.0
    focus = publication(Region((0, 0, 0), (1, 8, 8)), np.ones((1, 8, 8), np.uint8), flip)
    context = publication(Region((0, 0, 0), (1, 8, 8)), np.ones((1, 8, 8), np.uint8), np.eye(4))

    hidden = _hidden_context((1, 8, 8), context, focus, (0, 1, 2), 0)

    assert hidden[0, 1:-1, 1:-1].all()


def _playback_model(levels, rate=None):
    from time import perf_counter
    from types import SimpleNamespace

    from src.lodstone_adapter import ThroughputMeter

    class Controller:
        def __init__(self):
            self.stream = SimpleNamespace(planner=SimpleNamespace(lod_bias=1.5))
            self.index = (0, -1, -1, -1)
            self.displayed_axes = (1, 2, 3)
            self.phase = "idle"
            self.planned_level = 0
            self.last_view = "view"
            self.replans = 0
            region = SimpleNamespace(start=(0, 0, 0, 0), stop=(1, 4, 64, 64))
            self.target = SimpleNamespace(_publication_window=lambda level: SimpleNamespace(region=region))

        def request_replan(self):
            self.replans += 1

        def timepoint_bytes(self, level):
            return None  # Not planned: estimate from the shown window.

    model = LodstoneZarrModel.__new__(LodstoneZarrModel)
    controller = Controller()
    model.controllers = [controller]
    model._name = "series"
    model.source = SimpleNamespace(
        pyramid=SimpleNamespace(levels=[SimpleNamespace(shape=shape, dtype=np.dtype("u1")) for shape in levels]),
    )
    model.session = SimpleNamespace(main_view=SimpleNamespace(redraw_needed=False), logger=SimpleNamespace(info=print))
    model._playing = False
    model._paused_lod_bias = {}
    model._throughput = ThroughputMeter()
    if rate is not None:
        model._throughput.record(rate * 10, 0.0, 10.0)
    model._playback_level = None
    model._slow_steps = 0
    model._step_noted = None
    model._read_ahead_keys = set()
    model._read_ahead = lambda: None
    model._time_axis = 0
    model.time_index = 0
    model._time_changed_at = perf_counter()
    return model, controller


def test_lodstone_playback_streams_coarsest_level_and_waits_for_each_timepoint():
    import src.lodstone_adapter as adapter

    # Nothing measured yet: play the coarsest level.
    model, controller = _playback_model([(9, 4, 64, 64), (9, 4, 32, 32)])
    model.set_playing(True)
    assert model._playback_level == 1
    assert controller.stream.planner.lod_bias == adapter.PLAYBACK_LOD_BIAS
    model.set_playing(False)
    # The user's level of detail comes back, and the view refines.
    assert controller.stream.planner.lod_bias == 1.5
    assert controller.replans == 2

    assert not model.time_loading()
    model.time_index = 1  # The controller still streams timepoint 0.
    assert model.time_loading()
    model._time_changed_at -= adapter.PLAYBACK_MAX_WAIT_S + 1
    assert not model.time_loading()  # Do not stall playback on a slow timepoint.


def test_lodstone_playback_level_follows_the_download_rate(monkeypatch):
    import src.lodstone_adapter as adapter

    monkeypatch.setattr(adapter, "level_lod_bias", lambda levels, view, level: 10.0 * (level + 1))
    levels = [(9, 4, 256, 256), (9, 4, 128, 128), (9, 4, 64, 64), (9, 4, 32, 32)]
    # The shown window holds 4 x 64 x 64 bytes at level 0, a quarter of that at level 1.
    model, controller = _playback_model(levels, rate=4 * 64 * 64 / 4 / adapter.PLAYBACK_STEP_S)
    model.set_playing(True)
    assert model._playback_level == 1
    assert controller.stream.planner.lod_bias == 20.0

    model.set_playing(False)
    controller.planned_level = 0
    model, controller = _playback_model(levels, rate=1e9)
    model.set_playing(True)
    # Fast enough for what is shown: play at the user's level of detail.
    assert model._playback_level == 0
    assert controller.stream.planner.lod_bias == 1.5

    # Timepoints that keep loading slowly step playback coarser.
    model._playing = True
    for time_index in range(1, 1 + adapter.PLAYBACK_SLOW_STEPS):
        model.time_index = time_index
        controller.index = (time_index, -1, -1, -1)
        model._time_changed_at -= adapter.PLAYBACK_SLOW_STEP_S + 0.1
        assert not model.time_loading()
    assert model._playback_level == 1
    assert controller.stream.planner.lod_bias == 20.0
    # Bytes read during playback (mostly read ahead) do not count.
    model.record_throughput(1e12, 20.0, 21.0)
    assert model._throughput.rate() == 1e9


def test_lodstone_throughput_meter_combines_parallel_streams():
    from src.lodstone_adapter import ThroughputMeter

    meter = ThroughputMeter(window_s=10.0, min_busy_s=0.5)
    assert meter.rate() is None
    meter.record(100, 0.0, 1.0)
    meter.record(100, 0.0, 1.0)  # A second channel loading at the same time.
    assert meter.rate() == 200
    meter.record(0, 5.0, 6.0)  # Waiting for data counts as loading time.
    assert meter.rate() == 100
    meter.record(2000, 6.0, 26.0)
    assert meter.rate() == 2200 / 22  # Older loading fades proportionally.


def test_lodstone_playback_level_picks_the_finest_level_that_keeps_up():
    from types import SimpleNamespace

    from src.lodstone_adapter import TileKey, playback_level, tiles_bytes, window_timepoint_bytes

    costs = [800, 200, 50]
    asked = []

    def cost(level):
        asked.append(level)
        return costs[level]

    assert playback_level(cost, None, 0, 2) == 2
    assert asked == []  # Nothing to compare against: no planning.
    assert playback_level(cost, 1000, 0, 2) == 0
    assert playback_level(cost, 300, 0, 2) == 1
    assert playback_level(cost, 300, 2, 2) == 2  # Never finer than shown.
    assert playback_level(cost, 10, 0, 2) == 2
    assert 2 not in asked  # The coarsest level is the fallback anyway.

    tile = SimpleNamespace(
        key=TileKey(1, (0, 0), (-1, -1, -1)),
        region=SimpleNamespace(start=(3, 0, 0), stop=(4, 16, 8)),
    )
    other = SimpleNamespace(key=TileKey(0, (0, 0), (-1, -1, -1)), region=tile.region)
    assert tiles_bytes([tile, tile, other], 1, (1, 2), 2) == 2 * 16 * 8 * 2

    levels = [SimpleNamespace(shape=shape, dtype=np.dtype("u2")) for shape in [(8, 100, 100), (8, 50, 50)]]
    region = SimpleNamespace(start=(0, 0, 0), stop=(8, 40, 40))
    assert window_timepoint_bytes(levels, (1, 2), 0, region, 0) == 40 * 40 * 2
    assert window_timepoint_bytes(levels, (1, 2), 0, region, 1) == 20 * 20 * 2
    assert window_timepoint_bytes(levels, (1, 2), 0, None, 1) == 50 * 50 * 2
    wide = SimpleNamespace(start=(0, 0, 0), stop=(8, 400, 400))  # Clipped to the level.
    assert window_timepoint_bytes(levels, (1, 2), 0, wide, 1) == 50 * 50 * 2


def test_lodstone_read_ahead_reads_chunk_by_chunk():
    from src.lodstone_adapter import _chunk_selections

    pieces = list(_chunk_selections((slice(3, 4), slice(0, 5), slice(2, 9)), (1, 4, 4)))

    assert pieces[0] == (slice(3, 4), slice(0, 4), slice(2, 4))
    assert pieces[-1] == (slice(3, 4), slice(4, 5), slice(8, 9))
    assert len(pieces) == 6


def test_lodstone_blocks_stay_within_thin_chunks():
    from types import SimpleNamespace

    from src.lodstone_adapter import level_block_shapes

    def pyramid(*levels):
        return SimpleNamespace(
            levels=[SimpleNamespace(shape=shape, chunks=chunks, dtype=np.dtype("u2")) for shape, chunks in levels],
        )

    # One 2048 x 2332 plane per chunk at full resolution, as in many
    # light-microscopy time-lapses: a 64-plane block would need 600 MB.
    planes = pyramid(
        ((10, 2, 150, 2048, 2332), (1, 1, 1, 2048, 2332)),
        ((10, 2, 150, 256, 291), (1, 1, 64, 256, 291)),
    )
    assert level_block_shapes(planes, (2, 3, 4), (64, 128, 128)) == ((1, 512, 512), None)
    # A slice of the same data reads one plane per block anyway.
    assert level_block_shapes(planes, (3, 4), (256, 256)) is None

    cubes = pyramid(((512, 512, 512), (64, 64, 64)))
    assert level_block_shapes(cubes, (0, 1, 2), (64, 128, 128)) is None

    # A slice target displays the slice axis too, but its blocks are 2-D.
    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target.displayed_axes, target.slice_axis = (2, 3, 4), 2
    wide = pyramid(((10, 2, 150, 4096, 16384), (1, 1, 4, 32, 16384)))
    assert target._level_block_shapes(wide, (256, 256)) == ((128, 512),)
    assert target._level_block_shapes(planes, (256, 256)) is None


def test_lodstone_deleted_back_buffer_is_not_activated():
    from types import SimpleNamespace

    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    front = SimpleNamespace(display=True, deleted=False)
    stale = SimpleNamespace(deleted=True)  # Setting display on it would raise.
    target._front_resources = {0: ("front window", (None, None, front))}
    target._back_resources = {0: ("stale window", (None, None, stale))}

    assert target._activate_back(0) is None
    assert front.display and target._front_resources[0][1][2] is front
    assert 0 not in target._back_resources


def test_lodstone_controller_skips_coverage_equivalent_plan_submissions():
    key0 = TileKey(0, (0, 0, 0), (-1, -1, -1))
    key1 = TileKey(0, (0, 0, 1), (-1, -1, -1))
    tile0 = Tile(key0, Region((0, 0, 0), (4, 4, 4)), 1.0)
    tile1 = Tile(key1, Region((0, 0, 4), (4, 4, 8)), 2.0)
    initial = Plan((tile0, tile1), frozenset({key0, key1}), 0, (tile0, tile1))
    reprioritized0 = Tile(key0, tile0.region, -2.0, 7)
    reprioritized1 = Tile(key1, tile1.region, -1.0, 7)
    equivalent = Plan(
        (reprioritized1, reprioritized0),
        initial.retain,
        0,
        (reprioritized1, reprioritized0),
    )
    changed_tile1 = Tile(key1, Region((0, 0, 4), (4, 4, 7)), 2.0)
    changed = Plan(
        (tile0, changed_tile1),
        initial.retain,
        0,
        (tile0, changed_tile1),
    )

    class StreamStub:
        def __init__(self):
            self.plans = iter((initial, equivalent, changed))
            self.submissions = []

        def plan(self, _view, **_kwargs):
            return next(self.plans)

        def submit(self, view, plan):
            self.submissions.append((view, plan))

    logger = type("Logger", (), {"status": lambda *_args, **_kwargs: None})()
    controller = LodstoneVolumeController.__new__(LodstoneVolumeController)
    controller.stream = StreamStub()
    controller.session = type("Session", (), {"logger": logger})()
    controller.target = type(
        "Target",
        (),
        {
            "name": "test",
            "register_plan": lambda *_args: None,
        },
    )()
    controller.owner = type("Owner", (), {"deleted": False})()
    controller._request_epoch = 3
    controller._target_level = None
    controller._active_coverage = None
    view = object()

    controller._submit_planned(view, initial, 3, "test")
    controller._submit_planned(view, equivalent, 3, "test")
    controller._submit_planned(view, changed, 3, "test")

    assert [plan for _view, plan in controller.stream.submissions] == [initial, changed]


def test_lodstone_controller_prefixes_full_coarse_context():
    group, _fine = _make_image(
        3,
        ["time", "space", "space", "space"],
        (1, 8, 8, 8),
    )
    _add_coarse_level(
        group,
        3,
        np.ones((1, 4, 4, 4), dtype=np.uint16),
        [1, 2, 2, 2],
    )
    source = source_from_group(group)
    fine_key = TileKey(0, (0, 0, 0), (0, -1, -1, -1))
    fine_tile = Tile(
        fine_key,
        Region((0, 2, 2, 2), (1, 6, 6, 6)),
        0.0,
        1,
    )
    primary = Plan((fine_tile,), frozenset({fine_key}), 0, (fine_tile,))

    class StreamStub:
        available = frozenset()
        planner = Planner()

        def plan(self, _view, **_kwargs):
            return primary

    target = type(
        "Target",
        (),
        {
            "context_budget": 1024**2,
            "layout": lambda _self, _view, _pyramid: Layout(max_axis_extent=512),
        },
    )()
    controller = LodstoneVolumeController.__new__(LodstoneVolumeController)
    controller.stream = StreamStub()
    controller.source = source
    controller.target = target
    controller.displayed_axes = (1, 2, 3)
    view = View(
        displayed_axes=(1, 2, 3),
        index=(0, None, None, None),
        viewport=(512, 512),
        world_to_clip=np.eye(4),
    )

    plan = controller._plan_view(view, previous_target_level=None)
    context_tiles = [tile for tile in plan.desired if tile.level == 1]

    assert plan.target_level == 0
    assert context_tiles
    assert min(tile.region.start for tile in context_tiles) == (0, 0, 0, 0)
    assert max(tile.region.stop for tile in context_tiles) == (1, 4, 4, 4)
    assert {key.level for key in plan.retain} == {0, 1}


def test_lodstone_controller_uses_model_shared_runtime():
    group, _data = _make_image(
        3,
        ["channel", "space", "space", "space"],
        (1, 4, 4, 4),
    )
    source = source_from_group(group)

    class Handler:
        def remove(self):
            return None

    class Triggers:
        def add_handler(self, _name, _callback):
            return Handler()

    runtime = Runtime()
    session = type("Session", (), {"triggers": Triggers()})()
    owner = type(
        "Owner",
        (),
        {"session": session, "runtime": runtime, "deleted": False},
    )()

    class Target:
        gpu_budget = 1024**2
        name = "shared-runtime"

        def layout(self, _view, _pyramid):
            return Layout(kind="dense", squeeze_hidden=False)

        def apply(self, _updates):
            return None

        def discard(self, _keys):
            return None

        def redraw(self):
            return None

    controller = LodstoneVolumeController(
        owner,
        source,
        Target(),
        (0, None, None, None),
        (1, 2, 3),
        lambda callback: callback(),
    )
    try:
        assert controller.stream.runtime is runtime
        controller.close()
        assert not runtime.closed
    finally:
        controller.close()
        runtime.close()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_identity_transform_is_noop_at_group_and_dataset_levels(zarr_format):
    group_identity, _ = _make_image(
        zarr_format,
        ["time", "space", "space"],
        (2, 6, 8),
        transforms=[{"type": "scale", "scale": [1, 2, 3]}],
        group_transforms=[{"type": "identity"}],
    )
    identity_dataset, _ = _make_image(
        zarr_format,
        ["time", "space", "space"],
        (2, 6, 8),
        transforms=[{"type": "identity"}],
    )

    scaled = parse_ome_zarr_metadata(group_identity).multiscales.datasets[0]
    unchanged = parse_ome_zarr_metadata(identity_dataset).multiscales.datasets[0]

    assert scaled.scale == pytest.approx((1.0, 2.0, 3.0))
    assert scaled.translation == pytest.approx((0.0, 0.0, 0.0))
    assert unchanged.scale == pytest.approx((1.0, 1.0, 1.0))
    assert unchanged.translation == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_path_backed_transform_vectors(zarr_format):
    store = zarr.storage.MemoryStore()
    group = zarr.create_group(store=store, zarr_format=zarr_format)
    axes = _axes(["space", "space", "space"])
    _create_array(
        group,
        zarr_format,
        "0",
        np.zeros((4, 6, 8), dtype=np.uint8),
        (2, 3, 4),
        dimension_names=("z", "y", "x"),
    )
    _create_array(
        group,
        zarr_format,
        "vectors/scale",
        np.asarray([2.0, 3.0, 4.0]),
        (3,),
        dimension_names=("axis",),
    )
    multiscale = {
        "axes": axes,
        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "path": "vectors/scale"}]}],
    }
    if zarr_format == 2:
        multiscale["version"] = "0.4"
        group.attrs["multiscales"] = [multiscale]
    else:
        group.attrs["ome"] = {"version": "0.5", "multiscales": [multiscale]}

    metadata = parse_ome_zarr_metadata(group)

    assert metadata.multiscales.datasets[0].scale == (2.0, 3.0, 4.0)


def test_2d_time_channel_slice_becomes_singleton_z_grid():
    group, data = _make_image(3, ["time", "channel", "space", "space"], (2, 3, 6, 8))
    array = group["0"]
    grid = ZarrGridSlice(
        array,
        fixed_indices=(1, 2),
        spatial_ndim=2,
        origin=(20.0, 30.0),
        step=(2.0, 3.0),
        time_index=1,
        channel_index=2,
    )

    matrix = grid.read_matrix((0, 0, 0), grid.size, (1, 1, 1))

    assert grid.size == (8, 6, 1)
    assert grid.origin == (30.0, 20.0, 0.0)
    assert grid.step == (3.0, 2.0, 1.0)
    assert grid.time == 1
    assert grid.channel == 2
    np.testing.assert_array_equal(matrix, data[1, 2][np.newaxis, :, :])


def test_3d_time_channel_slice_reads_requested_values():
    group, data = _make_image(3, ["time", "channel", "space", "space", "space"], (2, 3, 4, 6, 8))
    grid = ZarrGridSlice(group["0"], fixed_indices=(1, 2), spatial_ndim=3)

    matrix = grid.read_matrix((1, 1, 1), (4, 3, 2), (2, 1, 1))

    np.testing.assert_array_equal(matrix, data[1, 2, 1:3, 1:4, 1:5:2])


def test_v3_sharded_array_reads_through_grid():
    group, data = _make_image(
        3,
        ["space", "space", "space"],
        (8, 8, 8),
        shards=(8, 8, 8),
    )
    grid = ZarrGridSlice(group["0"], spatial_ndim=3)

    matrix = grid.read_matrix((1, 1, 1), (4, 3, 2), (2, 1, 1))

    np.testing.assert_array_equal(matrix, data[1:3, 1:4, 1:5:2])


def test_wrapped_grid_uses_aligned_coarse_level():
    coarse_group, _ = _make_image(3, ["space", "space", "space"], (2, 3, 4))
    fine_group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    coarse_group["0"][:] = 7
    fine_group["0"][:] = 9
    coarse = ZarrGridSlice(coarse_group["0"], spatial_ndim=3, step=(2.0, 2.0, 2.0))
    fine = ZarrGridSlice(fine_group["0"], spatial_ndim=3, step=(1.0, 1.0, 1.0))
    wrapped = WrappedZarrGrid(grids=[coarse, fine])

    coarse_matrix = wrapped.read_matrix((0, 0, 0), (8, 6, 4), (2, 2, 2))
    fine_matrix = wrapped.read_matrix((1, 1, 1), (4, 4, 2), (2, 2, 2))

    assert np.all(coarse_matrix == 7)
    assert np.all(fine_matrix == 9)


def test_wrapped_grid_keeps_chimerax_caches_separate_by_scale():
    from chimerax.map_data.datacache import Data_Cache

    coarse_group, _ = _make_image(3, ["space", "space", "space"], (2, 3, 4))
    fine_group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    coarse_group["0"][:] = 7
    fine_group["0"][:] = 9
    coarse = ZarrGridSlice(coarse_group["0"], spatial_ndim=3, step=(2.0, 2.0, 2.0))
    fine = ZarrGridSlice(fine_group["0"], spatial_ndim=3, step=(1.0, 1.0, 1.0))
    wrapped = WrappedZarrGrid(grids=[coarse, fine])
    cache = Data_Cache(1024**2)
    wrapped.data_cache = cache

    fine_matrix = wrapped.matrix((0, 0, 0), (8, 6, 4), (1, 1, 1))
    coarse_matrix = wrapped.matrix((0, 0, 0), (8, 6, 4), (2, 2, 2))

    assert coarse.data_cache is fine.data_cache is cache
    assert np.all(fine_matrix == 9)
    assert np.all(coarse_matrix == 7)


def test_plane_reads_reuse_chunk_aligned_decoded_slab():
    from chimerax.map_data.datacache import Data_Cache

    group, data = _make_image(3, ["space", "space", "space"], (8, 8, 8))

    class CountingGrid(ZarrGridSlice):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reads = []

        def read_matrix(self, ijk_origin=(0, 0, 0), ijk_size=None, ijk_step=(1, 1, 1), progress=None):
            self.reads.append((ijk_origin, ijk_size, ijk_step))
            return super().read_matrix(ijk_origin, ijk_size, ijk_step, progress)

    grid = CountingGrid(group["0"], spatial_ndim=3)
    grid.data_cache = Data_Cache(1024**2)

    first = grid.matrix((0, 0, 1), (8, 8, 1), (1, 1, 1))
    adjacent = grid.matrix((0, 0, 2), (8, 8, 1), (1, 1, 1))
    resampled = grid.matrix((0, 0, 3), (8, 8, 1), (2, 2, 2))

    np.testing.assert_array_equal(first, data[1:2])
    np.testing.assert_array_equal(adjacent, data[2:3])
    np.testing.assert_array_equal(resampled, data[3:4:2, ::2, ::2])
    assert grid.reads == [((0, 0, 0), (8, 8, 4), (1, 1, 1))]

    crossing = grid.matrix((0, 0, 4), (8, 8, 1), (1, 1, 1))
    np.testing.assert_array_equal(crossing, data[4:5])
    assert grid.reads[-1] == ((0, 0, 4), (8, 8, 4), (1, 1, 1))
    assert len(grid.reads) == 2


def test_plane_read_ahead_respects_decoded_cache_limit():
    from chimerax.map_data.datacache import Data_Cache

    group, data = _make_image(3, ["space", "space", "space"], (8, 8, 8))

    class CountingGrid(ZarrGridSlice):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reads = []

        def read_matrix(self, ijk_origin=(0, 0, 0), ijk_size=None, ijk_step=(1, 1, 1), progress=None):
            self.reads.append((ijk_origin, ijk_size, ijk_step))
            return super().read_matrix(ijk_origin, ijk_size, ijk_step, progress)

    grid = CountingGrid(group["0"], spatial_ndim=3)
    grid.data_cache = Data_Cache(32)

    matrix = grid.matrix((0, 0, 1), (8, 8, 1), (1, 1, 1))

    np.testing.assert_array_equal(matrix, data[1:2])
    assert grid.reads == [((0, 0, 1), (8, 8, 1), (1, 1, 1))]


def test_plane_read_ahead_clamps_step_aligned_plane_past_upper_boundary():
    """ChimeraX can align a one-plane region to size when size is not step-aligned."""

    from chimerax.map_data.datacache import Data_Cache

    coarse_array = zarr.create_array(
        store=zarr.storage.MemoryStore(),
        shape=(125, 232, 232),
        chunks=(256, 256, 256),
        dtype=np.float32,
        zarr_format=2,
    )
    fine_array = zarr.create_array(
        store=zarr.storage.MemoryStore(),
        shape=(500, 928, 928),
        chunks=(256, 256, 256),
        dtype=np.float32,
        zarr_format=2,
    )
    coarse = ZarrGridSlice(coarse_array, spatial_ndim=3, step=(4.0, 4.0, 4.0))
    fine = ZarrGridSlice(fine_array, spatial_ndim=3)
    wrapped = WrappedZarrGrid(grids=[coarse, fine])
    wrapped.data_cache = Data_Cache(1024**3)

    # For size 500 at step 4, ChimeraX's _step_aligned_region maps z=499 to
    # z=500. The coarse-level request is consequently z=125, one past its end.
    matrix = wrapped.matrix((0, 0, 500), (928, 928, 1), (4, 4, 4))

    assert matrix.shape == (1, 232, 232)


def test_temporal_read_ahead_promotes_decoded_matrix_to_chimerax_cache():
    from chimerax.map_data.datacache import Data_Cache

    group, data = _make_image(3, ["time", "space", "space", "space"], (3, 4, 6, 8))

    class CountingGrid(ZarrGridSlice):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.read_count = 0

        def read_matrix(self, ijk_origin=(0, 0, 0), ijk_size=None, ijk_step=(1, 1, 1), progress=None):
            self.read_count += 1
            return super().read_matrix(ijk_origin, ijk_size, ijk_step, progress)

    grids = [CountingGrid(group["0"], fixed_indices=(time,), spatial_ndim=3, time_index=time) for time in range(3)]
    cache = Data_Cache(1024**2)
    for grid in grids:
        grid.data_cache = cache
    manager = TemporalReadAheadManager(1024**2)
    sequence = manager.create_sequence(grids)
    for index, grid in enumerate(grids):
        grid.set_temporal_read_ahead(sequence, index)

    current = grids[0].matrix((0, 0, 0), grids[0].size, (1, 1, 1))
    manager.flush()

    assert manager.wait_for_idle()
    assert grids[1].read_count == 1
    assert grids[1].cached_data((0, 0, 0), grids[1].size, (1, 1, 1)) is None
    prefetched = grids[1].matrix((0, 0, 0), grids[1].size, (1, 1, 1))
    np.testing.assert_array_equal(current, data[0])
    np.testing.assert_array_equal(prefetched, data[1])
    assert grids[1].read_count == 1
    assert grids[1].cached_data((0, 0, 0), grids[1].size, (1, 1, 1)) is prefetched
    manager.close(wait=True)


def test_temporal_read_ahead_ignores_planes_and_cache_only_probes():
    from chimerax.map_data.datacache import Data_Cache

    group, _ = _make_image(3, ["time", "space", "space", "space"], (2, 4, 6, 8))

    class CountingGrid(ZarrGridSlice):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.read_count = 0

        def read_matrix(self, ijk_origin=(0, 0, 0), ijk_size=None, ijk_step=(1, 1, 1), progress=None):
            self.read_count += 1
            return super().read_matrix(ijk_origin, ijk_size, ijk_step, progress)

    grids = [CountingGrid(group["0"], fixed_indices=(time,), spatial_ndim=3) for time in range(2)]
    manager = TemporalReadAheadManager(1024**2)
    sequence = manager.create_sequence(grids)
    for index, grid in enumerate(grids):
        grid.data_cache = Data_Cache(1024**2)
        grid.set_temporal_read_ahead(sequence, index)

    grids[0].matrix((0, 0, 1), (8, 6, 1), (1, 1, 1))
    assert grids[0].matrix((0, 0, 0), grids[0].size, (1, 1, 1), from_cache_only=True) is not None
    manager.flush()

    assert manager.wait_for_idle()
    assert grids[1].read_count == 0
    assert manager.reserved_bytes == 0
    manager.close(wait=True)


def test_zarr_model_configures_adaptive_or_disabled_temporal_read_ahead():
    from chimerax.core.session import Session

    group, _ = _make_image(3, ["time", "channel", "space", "space", "space"], (3, 2, 4, 6, 8))
    adaptive_session = Session("OME-Zarr adaptive read-ahead test", offscreen_rendering=True)
    adaptive = ZarrModel("adaptive", adaptive_session, group.store)
    adaptive_levels = [level for volume in adaptive.child_models() for level in volume.data.grids]

    assert len(adaptive_levels) == 6
    assert all(level._temporal_read_ahead is not None for level in adaptive_levels)
    assert hasattr(adaptive_session, "_ome_zarr_temporal_read_ahead")
    current = next(level for level in adaptive_levels if level.time == 0 and level.channel == 0)
    following = next(level for level in adaptive_levels if level.time == 1 and level.channel == 0)
    current.matrix((0, 0, 0), current.size, (1, 1, 1))
    adaptive_session.triggers.activate_trigger("frame drawn", None)
    assert adaptive_session._ome_zarr_temporal_read_ahead.wait_for_idle()
    assert adaptive_session._ome_zarr_temporal_read_ahead.ready_count == 2
    assert following.matrix((0, 0, 0), following.size, (1, 1, 1)) is not None
    assert adaptive_session._ome_zarr_temporal_read_ahead.ready_count == 1

    disabled_session = Session("OME-Zarr disabled read-ahead test", offscreen_rendering=True)
    disabled = ZarrModel("disabled", disabled_session, group.store, read_ahead=0)
    disabled_levels = [level for volume in disabled.child_models() for level in volume.data.grids]

    assert all(level._temporal_read_ahead is None for level in disabled_levels)
    assert not hasattr(disabled_session, "_ome_zarr_temporal_read_ahead")
    with pytest.raises(OMEZarrFormatError, match="nonnegative"):
        ZarrModel("invalid", disabled_session, group.store, read_ahead=-1)

    adaptive_session._ome_zarr_temporal_read_ahead.close(wait=True)


def test_open_and_fetch_providers_expose_nonnegative_read_ahead_option():
    from chimerax.core.commands import NonNegativeIntArg

    assert OMEZarrOpenerInfo().open_args["read_ahead"] is NonNegativeIntArg
    assert NGFFFetcherInfo().fetch_args["read_ahead"] is NonNegativeIntArg
    assert OMEZarrOpenerInfo().open_args["time"] is NonNegativeIntArg
    assert NGFFFetcherInfo().fetch_args["time"] is NonNegativeIntArg


def test_wrapped_grid_rejects_noninteger_scale_and_misaligned_translation():
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    fine = ZarrGridSlice(group["0"], spatial_ndim=3)
    noninteger = ZarrGridSlice(group["0"], spatial_ndim=3, step=(1.5, 2.0, 2.0))
    translated = ZarrGridSlice(group["0"], spatial_ndim=3, step=(2.0, 2.0, 2.0), origin=(0.5, 0, 0))

    with pytest.raises(OMEZarrFormatError, match="Non-integer"):
        WrappedZarrGrid(grids=[noninteger, fine])
    with pytest.raises(OMEZarrFormatError, match="align"):
        WrappedZarrGrid(grids=[translated, fine])


def test_translated_levels_can_be_opened_explicitly_but_not_wrapped():
    from chimerax.core.session import Session

    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    _create_array(
        group,
        3,
        "1",
        np.zeros((2, 3, 4), dtype=np.uint16),
        (2, 3, 4),
        dimension_names=("z", "y", "x"),
    )
    ome = deepcopy(group.attrs["ome"])
    ome["multiscales"][0]["datasets"].append(
        {
            "path": "1",
            "coordinateTransformations": [
                {"type": "scale", "scale": [2, 2, 2]},
                {"type": "translation", "translation": [0.5, 0, 0]},
            ],
        },
    )
    group.attrs["ome"] = ome
    session = Session("OME-Zarr translated scales test", offscreen_rendering=True)

    model = ZarrModel("explicit", session, group.store, scales=["0", "1"])
    session.models.add([model])
    volumes = list(model.child_models())

    assert [volume.data.scale_path for volume in volumes] == ["0", "1"]
    assert volumes[1].data.origin == pytest.approx((0.0, 0.0, 5.0))
    session.models.close([model])


def test_v3_dimension_names_must_match_axes():
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    ome = deepcopy(group.attrs["ome"])
    ome["multiscales"][0]["axes"][0]["name"] = "depth"
    group.attrs["ome"] = ome

    with pytest.raises(OMEZarrFormatError, match="dimension_names"):
        parse_ome_zarr_metadata(group)


def test_image_group_with_labels_child_remains_a_supported_image():
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    group.create_group("labels")

    metadata = parse_ome_zarr_metadata(group)

    assert metadata.image_label is None
    assert ome_zarr_group_kind(group) == "image"


def test_multiple_multiscales_entries_still_fail_clearly():
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    ome = deepcopy(group.attrs["ome"])
    ome["multiscales"].append(deepcopy(ome["multiscales"][0]))
    group.attrs["ome"] = ome

    with pytest.raises(OMEZarrFormatError, match="Exactly one"):
        parse_ome_zarr_metadata(group)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_label_collection_and_image_label_metadata_are_normalized(zarr_format):
    group, _ = _make_image(zarr_format, ["space", "space", "space"], (4, 6, 8))
    label_group = _add_label_image(
        group,
        zarr_format,
        ["space", "space", "space"],
        np.zeros((4, 6, 8), dtype=np.uint16),
        colors=[{"label-value": 3, "rgba": [10, 20, 30, 128]}],
        properties=[{"label-value": 3, "class": "nucleus", "score": 7}],
    )

    labels = parse_labels_metadata(group["labels"])
    metadata = parse_ome_zarr_metadata(label_group)

    assert labels.paths == ("cells",)
    assert ome_zarr_group_kind(label_group) == "image-label"
    assert metadata.image_label.source_image == "../../"
    assert metadata.image_label.values[0].value == 3
    assert metadata.image_label.values[0].rgba == (10, 20, 30, 128)
    assert metadata.image_label.values[0].properties == {"class": "nucleus", "score": 7}


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_label_arrays_must_be_integer(zarr_format):
    group, _ = _make_image(zarr_format, ["space", "space", "space"], (4, 6, 8))
    label_group = _add_label_image(
        group,
        zarr_format,
        ["space", "space", "space"],
        np.zeros((4, 6, 8), dtype=np.float32),
        colors=[{"label-value": 1, "rgba": [255, 0, 0, 255]}],
    )

    with pytest.raises(OMEZarrFormatError, match="integer"):
        parse_ome_zarr_metadata(label_group)


def test_ome_and_zarr_versions_must_match():
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    ome = deepcopy(group.attrs["ome"])
    ome["version"] = "0.4"
    group.attrs["ome"] = ome

    with pytest.raises(OMEZarrFormatError, match="expected OME-Zarr 0.5"):
        parse_ome_zarr_metadata(group)


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("explicit_series", [False, True])
def test_bioformats2raw_collection_discovers_and_opens_every_series(zarr_format, explicit_series):
    from chimerax.core.session import Session
    from chimerax.map.volume import Volume

    series_paths = ["images/first", "images/second"] if explicit_series else ["0", "1"]
    root = _make_bioformats2raw_collection(zarr_format, series_paths, explicit_series=explicit_series)
    session = Session("OME-Zarr bioformats2raw collection test", offscreen_rendering=True)

    assert ome_zarr_group_kind(root) == "bioformats2raw"
    assert bioformats2raw_series_paths(root) == tuple(series_paths)

    models, message = open_ome_zarr_from_store(session, root, "collection")
    session.models.add(models)
    collection = models[0]
    volumes = [model for model in collection.all_models() if isinstance(model, Volume)]

    assert message == "Opened collection."
    assert [model.name for model in collection.child_models()] == [f"collection - {path}" for path in series_paths]
    assert len(volumes) == 2
    assert all(volume.data.size == (8, 6, 4) for volume in volumes)
    session.models.close(models)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_bioformats2raw_collection_rejects_missing_declared_series(zarr_format):
    root = _make_bioformats2raw_collection(zarr_format, ["0"], explicit_series=True)
    ome_group = root["OME"]
    if zarr_format == 2:
        ome_group.attrs["series"] = ["missing"]
    else:
        ome_group.attrs["ome"] = {"version": "0.5", "series": ["missing"]}

    with pytest.raises(OMEZarrFormatError, match="series path 'missing' does not exist"):
        bioformats2raw_series_paths(root)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_zarr_model_builds_2d_time_channel_volumes_in_chimerax(zarr_format):
    from chimerax.core.session import Session

    group, _ = _make_image(zarr_format, ["time", "channel", "space", "space"], (2, 3, 6, 8))
    session = Session("OME-Zarr test", offscreen_rendering=True)

    model = ZarrModel("image", session, group.store)
    session.models.add([model])

    volumes = list(model.child_models())
    assert len(volumes) == 6
    assert all(volume.data.size == (8, 6, 1) for volume in volumes)
    assert all(volume.data.data_cache is not None for volume in volumes)
    assert all(level.data_cache is volume.data.data_cache for volume in volumes for level in volume.data.grids)
    assert sorted({volume.data.time for volume in volumes}) == [0, 1]
    assert sorted({volume.data.channel for volume in volumes}) == [0, 1, 2]
    session.models.close([model])


def test_explicit_scales_preserve_independent_time_channel_hierarchies():
    from chimerax.core.session import Session
    from chimerax.map.volume import MultiChannelSeries

    group, _ = _make_image(3, ["time", "channel", "space", "space"], (2, 3, 6, 8))
    _create_array(
        group,
        3,
        "1",
        np.zeros((2, 3, 3, 4), dtype=np.uint16),
        (2, 3, 3, 4),
        dimension_names=("t", "c", "y", "x"),
    )
    ome = deepcopy(group.attrs["ome"])
    ome["multiscales"][0]["datasets"].append(
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 2, 2]}]},
    )
    group.attrs["ome"] = ome
    session = Session("OME-Zarr explicit scales test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_store(session, group.store, "image", scales=["0", "1"])
    session.models.add(models)
    scale_models = list(models[0].child_models())

    assert len(scale_models) == 2
    assert all(isinstance(model, MultiChannelSeries) for model in scale_models)
    assert [model.name for model in scale_models] == ["image - 0", "image - 1"]
    assert all(len(model.map_series) == 3 for model in scale_models)
    assert all(len(series.maps) == 2 for model in scale_models for series in model.map_series)
    session.models.close(models)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_associated_labels_open_as_index_map_and_native_segmentations(zarr_format):
    from chimerax.core.session import Session
    from chimerax.map.volume import Volume
    from chimerax.segmentations import Segmentation
    from chimerax.segmentations.segmentation_tracker import get_tracker, register_model_trigger_handlers

    group, _ = _make_image(zarr_format, ["space", "space", "space"], (4, 6, 8))
    label_data = np.zeros((4, 6, 8), dtype=np.uint16)
    label_data[0, 0, 0] = 1
    label_data[0, 0, 1] = 2
    label_group = _add_label_image(
        group,
        zarr_format,
        ["space", "space", "space"],
        label_data,
        colors=[
            {"label-value": 1, "rgba": [255, 0, 0, 255]},
            {"label-value": 2, "rgba": [0, 255, 0, 128]},
        ],
        properties=[{"label-value": 1, "class": "nucleus"}, {"label-value": 2, "name": "cell"}],
    )
    session = Session("OME-Zarr labels integration test", offscreen_rendering=True)
    register_model_trigger_handlers(session)

    models, _ = open_ome_zarr_from_store(session, group.store, "image", labels=True)
    session.models.add(models)
    all_models = models[0].all_models()
    segmentations = [model for model in all_models if isinstance(model, Segmentation)]
    index_maps = [
        model
        for model in all_models
        if isinstance(model, Volume) and getattr(model.data, "file_type", None) == "ome-zarr-label"
    ]

    assert len(index_maps) == 1
    assert index_maps[0].display is False
    assert index_maps[0].data.data_cache is not None
    assert sorted(segmentation.ome_label_value for segmentation in segmentations) == [1, 2]
    assert all(segmentation.data.data_cache is not None for segmentation in segmentations)
    assert all(segmentation.reference_volume is not None for segmentation in segmentations)
    reference = segmentations[0].reference_volume
    assert set(segmentations) == get_tracker().segmentations_for_volume(reference)
    assert all(segmentation.display is False for segmentation in segmentations)
    assert next(segmentation for segmentation in segmentations if segmentation.ome_label_value == 2).default_rgba == (
        0.0,
        1.0,
        0.0,
        128 / 255,
    )

    class AddVoxel:
        def execute(self, grid, reference_grid):
            del reference_grid
            grid.array[0, 0, 0] = 1

    label_two = next(segmentation for segmentation in segmentations if segmentation.ome_label_value == 2)
    label_one = next(segmentation for segmentation in segmentations if segmentation.ome_label_value == 1)
    _ = index_maps[0].data.matrix((0, 0, 0), (2, 1, 1), (1, 1, 1))
    _ = label_one.data.matrix((0, 0, 0), (2, 1, 1), (1, 1, 1))
    label_two.segment(AddVoxel())

    assert index_maps[0].data.matrix((0, 0, 0), (2, 1, 1), (1, 1, 1)).tolist() == [[[2, 2]]]
    assert label_one.data.matrix((0, 0, 0), (2, 1, 1), (1, 1, 1)).tolist() == [[[0, 0]]]
    np.testing.assert_array_equal(label_group["0"][:], label_data)
    session.models.close(models)


def test_singleton_channel_labels_broadcast_and_share_edits():
    from chimerax.core.session import Session
    from chimerax.segmentations import Segmentation

    group, _ = _make_image(3, ["channel", "space", "space", "space"], (2, 4, 6, 8))
    label_data = np.zeros((1, 4, 6, 8), dtype=np.uint8)
    label_data[0, 0, 0, 0] = 5
    _add_label_image(
        group,
        3,
        ["channel", "space", "space", "space"],
        label_data,
        colors=[{"label-value": 5, "rgba": [10, 20, 30, 255]}],
    )
    session = Session("OME-Zarr label broadcasting test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_store(session, group.store, "image", labels=True)
    session.models.add(models)
    segmentations = [model for model in models[0].all_models() if isinstance(model, Segmentation)]

    assert len(segmentations) == 2
    assert sorted(segmentation.reference_volume.data.channel for segmentation in segmentations) == [0, 1]

    class RemoveVoxel:
        def execute(self, grid, reference_grid):
            del reference_grid
            grid.array[0, 0, 0] = 0

    segmentations[0].segment(RemoveVoxel())
    other = segmentations[1]
    assert other.data.read_matrix((0, 0, 0), (1, 1, 1), (1, 1, 1)).item() == 0
    session.models.close(models)


def test_label_pyramid_stays_lazy_until_first_edit():
    from chimerax.core.session import Session
    from chimerax.map.volume import Volume
    from chimerax.segmentations import Segmentation

    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    _create_array(
        group,
        3,
        "1",
        np.zeros((2, 3, 4), dtype=np.uint16),
        (2, 3, 4),
        dimension_names=("z", "y", "x"),
    )
    ome = deepcopy(group.attrs["ome"])
    ome["multiscales"][0]["datasets"].append(
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2, 2]}]},
    )
    group.attrs["ome"] = ome
    label_group = _add_label_image(
        group,
        3,
        ["space", "space", "space"],
        np.full((4, 6, 8), 7, dtype=np.uint8),
        colors=[{"label-value": 7, "rgba": [255, 0, 0, 255]}],
    )
    _create_array(
        label_group,
        3,
        "1",
        np.full((2, 3, 4), 7, dtype=np.uint8),
        (2, 3, 4),
        dimension_names=("z", "y", "x"),
    )
    label_ome = deepcopy(label_group.attrs["ome"])
    label_ome["multiscales"][0]["datasets"].append(
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2, 2]}]},
    )
    label_group.attrs["ome"] = label_ome
    session = Session("OME-Zarr lazy label pyramid test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_store(session, group.store, "image", labels=True)
    session.models.add(models)
    index_map = next(
        model
        for model in models[0].all_models()
        if isinstance(model, Volume) and getattr(model.data, "file_type", None) == "ome-zarr-label"
    )
    segmentation = next(model for model in models[0].all_models() if isinstance(model, Segmentation))

    assert index_map.data.state.materialized is False
    assert np.all(index_map.data.read_matrix((0, 0, 0), index_map.data.size, (2, 2, 2)) == 7)
    assert index_map.data.state.materialized is False
    _ = segmentation.data.array
    assert index_map.data.state.materialized is True
    session.models.close(models)


def test_undeclared_label_values_open_index_map_without_scanning():
    from chimerax.core.session import Session
    from chimerax.map.volume import Volume
    from chimerax.segmentations import Segmentation

    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    _add_label_image(
        group,
        3,
        ["space", "space", "space"],
        np.full((4, 6, 8), 9, dtype=np.uint8),
    )
    session = Session("OME-Zarr undeclared labels test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_store(session, group.store, "image", labels=True)
    session.models.add(models)
    all_models = models[0].all_models()
    index_map = next(
        model
        for model in all_models
        if isinstance(model, Volume) and getattr(model.data, "file_type", None) == "ome-zarr-label"
    )

    assert not any(isinstance(model, Segmentation) for model in all_models)
    assert index_map.data.state.materialized is False
    session.models.close(models)


def test_associated_labels_are_opt_in():
    from chimerax.core.session import Session
    from chimerax.map.volume import Volume
    from chimerax.segmentations import Segmentation

    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8))
    _add_label_image(
        group,
        3,
        ["space", "space", "space"],
        np.ones((4, 6, 8), dtype=np.uint8),
        colors=[{"label-value": 1, "rgba": [255, 0, 0, 255]}],
    )
    session = Session("OME-Zarr labels opt-in test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_store(session, group.store, "image")
    session.models.add(models)

    all_models = models[0].all_models()
    assert not any(isinstance(model, Segmentation) for model in all_models)
    assert not any(
        isinstance(model, Volume) and getattr(model.data, "file_type", None) == "ome-zarr-label" for model in all_models
    )
    session.models.close(models)


def test_direct_image_label_open_resolves_its_source():
    from chimerax.core.session import Session
    from chimerax.segmentations import Segmentation

    filesystem = fsspec.filesystem("memory")
    source_path = "/direct-source.zarr"
    write_store = zarr.storage.FsspecStore.from_mapper(filesystem.get_mapper(source_path))
    group, _ = _make_image(3, ["space", "space", "space"], (4, 6, 8), store=write_store)
    _add_label_image(
        group,
        3,
        ["space", "space", "space"],
        np.ones((4, 6, 8), dtype=np.uint8),
        colors=[{"label-value": 1, "rgba": [255, 0, 0, 255]}],
    )
    session = Session("OME-Zarr direct label test", offscreen_rendering=True)

    models, _ = open_ome_zarr_from_fs(
        session,
        filesystem,
        f"{source_path}/labels/cells",
        log=False,
    )
    session.models.add(models)

    segmentations = [model for model in models[0].all_models() if isinstance(model, Segmentation)]
    assert len(segmentations) == 1
    assert segmentations[0].reference_volume in models[0].all_models()
    session.models.close(models)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_fsspec_entry_point_opens_both_zarr_formats(zarr_format):
    from chimerax.core.session import Session

    filesystem = fsspec.filesystem("memory")
    path = f"/image-{zarr_format}.zarr"
    write_store = zarr.storage.FsspecStore.from_mapper(filesystem.get_mapper(path))
    _make_image(zarr_format, ["space", "space", "space"], (4, 6, 8), store=write_store)
    session = Session("OME-Zarr fsspec test", offscreen_rendering=True)

    models, message = open_ome_zarr_from_fs(session, filesystem, path, log=False)
    session.models.add(models)

    assert len(models) == 1
    assert message == f"Opened {path}."
    assert list(models[0].child_models())[0].data.size == (8, 6, 4)
    session.models.close(models)


def test_lodstone_ignores_placeholder_omero_windows():
    from types import SimpleNamespace

    from src.lodstone_adapter import usable_display_window

    def window(start, end):
        return SimpleNamespace(start=start, end=end)

    # A 0-1 placeholder on 16-bit data would draw every sample white.
    assert not usable_display_window(window(0.0, 1.0), np.uint16)
    assert usable_display_window(window(0.0, 1.0), np.float32)
    assert usable_display_window(window(100, 900), np.uint16, (70, 2020))
    assert not usable_display_window(window(5000, 9000), np.uint16, (70, 2020))
    assert not usable_display_window(window(10, 10), np.uint16)
    assert not usable_display_window(None, np.uint16)


@pytest.mark.parametrize("channels", [1, 2])
def test_lodstone_slice_levels_blend_only_for_several_channels(channels):
    from types import SimpleNamespace

    class Volume:
        default_rgba = (0.0, 1.0, 0.0, 1.0)

        def set_parameters(self, **kwargs):
            self.__dict__.update(kwargs)

    class Window:
        data = np.zeros((1, 4, 4), dtype=np.uint16)

    volume, window = Volume(), Window()
    target = ChimeraXVolumeTarget.__new__(ChimeraXVolumeTarget)
    target.resources = {window: (None, None, volume)}
    target._display_state = None
    target.slice_axis = 2
    target.channel_index = 0
    target.owner = SimpleNamespace(_channel_count=channels)
    placeholder = SimpleNamespace(start=0.0, end=1.0)  # Ignored for 16-bit data.
    target.metadata = SimpleNamespace(omero=SimpleNamespace(channels=[SimpleNamespace(window=placeholder)] * channels))
    target._remember_display_state = lambda volume: None
    target._pending_appearance = None

    target._update_thresholds(window, (88.0, 616.0))

    if channels == 1:
        # Opaque black to white, like an electron micrograph.
        assert volume.image_levels[-2:] == [(88.0, 1.0), (616.0, 1.0)]
        assert volume.image_colors[-1] == (1.0, 1.0, 1.0, 1.0)
    else:
        # ChimeraX blends channels on one plane only from a transparent ramp.
        assert volume.image_levels == [(88.0, 0.0), (616.0, 1.0)]
        assert all(color[:3] == (0.0, 1.0, 0.0) for color in volume.image_colors)


def test_lodstone_channels_with_one_omero_colour_take_palette_colours():
    from types import SimpleNamespace

    from src.lodstone_adapter import CHANNEL_PALETTE, palette_channel_rgba

    def omero(*colors):
        return SimpleNamespace(channels=[SimpleNamespace(color=color) for color in colors])

    # Both channels white, as some writers store them: they would blend to grey.
    assert palette_channel_rgba(omero("ffffff", "ffffff"), 2, 1) == CHANNEL_PALETTE[1]
    assert palette_channel_rgba(None, 3, 2) == CHANNEL_PALETTE[2]
    # Distinct OMERO colours, or a single channel, stay as they are.
    assert palette_channel_rgba(omero("00ff00", "ff00ff"), 2, 0) is None
    assert palette_channel_rgba(omero("ffffff"), 1, 0) is None
