"""Lodstone streaming adapter for ChimeraX volume rendering."""

from __future__ import annotations

import contextlib
import itertools
import math
from collections import deque
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from threading import Lock
from time import perf_counter

import numpy as np
from chimerax.core.models import Model
from chimerax.map import volume_from_grid_data
from chimerax.map_data import ArrayGridData, GridData
from lodstone import (
    Layout,
    PlanCoverage,
    Planner,
    Region,
    ResidentArrays,
    ResidentLease,
    ResidentTransition,
    ResidentWindow,
    Runtime,
    Stream,
    TileKey,
    Update,
    View,
    merge_plans,
)
from lodstone.sources import ArrayPyramidSource

try:  # Private: used to pin playback to one level; without it playback uses the coarsest.
    from lodstone.planner import _voxel_footprint_px
except ImportError:  # pragma: no cover - depends on the installed lodstone
    _voxel_footprint_px = None

from .map_data.constants import UNITFACTOR
from .map_data.ome_metadata import OMEZarrFormatError, parse_ome_zarr_metadata, spatial_transform_angstrom
from .map_data.zarr_grid import _apply_omero_display

DEFAULT_GPU_BUDGET = 256 * 1024**2
DEFAULT_SNAPSHOT_BUDGET = 64 * 1024**2
DEFAULT_UPLOAD_BUDGET = 64 * 1024**2
DEFAULT_MAX_FOCUS_DIMENSION = 512
# A single plane is cheap to draw, so a slice can use a window as large as the
# screen; 3-D rendering cost grows with the cube of the focus extent.
DEFAULT_MAX_SLICE_DIMENSION = 2048
# ChimeraX image modes that need data off the streamed axis-aligned planes.
UNSTREAMED_IMAGE_MODES = frozenset({"tilted slab", "box faces"})
# An empty proxy's image levels until streamed data provides real ones: its
# zeros fall below the first level and draw nothing.
PROXY_PLACEHOLDER_LEVELS = ((1.0, 0.0), (2.0, 1.0))
VOLUME_BLOCK_SHAPE = (64, 128, 128)
# Most bytes of whole chunks one block may need before it can be shown.
MAX_BLOCK_FETCH_BYTES = 16 * 1024**2
LAYOUT_HAS_LEVEL_BLOCK_SHAPES = "level_block_shapes" in getattr(Layout, "__dataclass_fields__", {})
# Time-series playback streams the finest level whose timepoint the measured
# download rate fetches in about PLAYBACK_STEP_S (the coarsest level while the
# rate is unknown; detail follows once playback stops), and steps coarser after
# PLAYBACK_SLOW_STEPS timepoints in a row took longer than PLAYBACK_SLOW_STEP_S.
# It waits (at most PLAYBACK_MAX_WAIT_S) for a timepoint to load before showing
# the next, and fetches the following timepoints' chunks ahead into the store
# cache.
PLAYBACK_LOD_BIAS = 1e9
PLAYBACK_STEP_S = 1.0
PLAYBACK_SLOW_STEP_S = 2.0
PLAYBACK_SLOW_STEPS = 2
PLAYBACK_MAX_WAIT_S = 4.0
READAHEAD_TIMEPOINTS = 8
# The download rate is averaged over this much recent loading time.
THROUGHPUT_WINDOW_S = 30.0
THROUGHPUT_MIN_BUSY_S = 0.5
SLICE_BLOCK_EXTENT = 256
BOUNDS_SAMPLES = 64
SLICE_CONTRAST_PERCENTILES = (0.5, 99.5)
# While a level streams in, republish its partially filled window (unloaded
# parts hold upsampled coarser data) so detail appears block by block.
SLICE_PROGRESS_INTERVAL_S = 0.25
VOLUME_PROGRESS_INTERVAL_S = 1.0
CAMERA_DEBOUNCE_MS = 180
LOD_HYSTERESIS = 0.2
MAX_INITIAL_VOXEL_FOOTPRINT = 4.0
SLOW_CALLBACK_THRESHOLDS_MS = (16.0, 33.0, 100.0)
DISPATCH_BUDGET_MS = 6.0
# The proxy volume samples about this many points along each in-plane axis;
# Lodstone streams the detail, so the proxy only needs overview resolution.
PROXY_PLANE_SAMPLES = 1024


@dataclass(frozen=True, slots=True)
class TimingRecord:
    completed_at: float
    operation: str
    duration_ms: float
    bytes_processed: int
    request_epoch: int
    level: int | None
    roi_shape: tuple[int, ...]
    channel: int
    reason: str
    thread: str


@dataclass(frozen=True, slots=True)
class PreparedPublication:
    request_epoch: int
    channel: int
    level: int
    region: Region
    array: np.ndarray
    transform: np.ndarray
    coverage: PlanCoverage
    bytes: int
    value_range: tuple[float, float] | None
    reason: str


@dataclass(frozen=True, slots=True)
class PreparedResidency:
    transition: ResidentTransition
    desired_keys: frozenset[TileKey]
    request_epoch: int
    reason: str


@dataclass(frozen=True, slots=True)
class VolumeDisplayState:
    """User-controlled image display parameters shared by clipmap levels."""

    image_levels: tuple[tuple[float, float], ...]
    image_colors: tuple[tuple[float, ...], ...]
    image_brightness_factor: float
    transparency_depth: float
    default_rgba: tuple[float, ...]


def session_has_gui(session) -> bool:
    ui = getattr(session, "ui", None)
    return bool(getattr(ui, "is_gui", False))


def _homogeneous_place(place) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :] = place.matrix
    return matrix


def _level_transform(multiscales, dataset) -> np.ndarray:
    """Build a full-axis Lodstone transform with spatial values in Angstrom."""

    ndim = len(multiscales.axes)
    transform = np.eye(ndim + 1, dtype=np.float64)
    for axis_index, axis in enumerate(multiscales.axes):
        factor = 1.0
        if axis.type == "space":
            try:
                factor = UNITFACTOR[axis.unit or "angstrom"]
            except KeyError as error:
                raise OMEZarrFormatError(
                    f"Unsupported spatial unit '{axis.unit}' on axis '{axis.name}'.",
                ) from error
        transform[axis_index, axis_index] = dataset.scale[axis_index] * factor
        transform[axis_index, ndim] = dataset.translation[axis_index] * factor
    return transform


def context_level_count(arrays, spatial_axes, *, max_extent: int, max_bytes: int) -> int:
    """Number of levels to stream, ending at the first one usable as context.

    Lodstone keeps the coarsest level resident as a context volume beneath the
    camera-focused detail. Deep pyramids continue far below a useful size (a
    1.4 TB image ends in a single voxel), leaving no visible context once the
    view zooms in. Levels coarser than the first one that fits within the
    context budget are dropped; if none fits, every level is kept.
    """

    for index, array in enumerate(arrays):
        shape = [int(array.shape[axis]) for axis in spatial_axes]
        if max(shape) <= max_extent and math.prod(shape) * np.dtype(array.dtype).itemsize <= max_bytes:
            return index + 1
    return len(arrays)


def source_from_group(group, metadata=None, *, context_limits: tuple[int, int] | None = None) -> ArrayPyramidSource:
    """Adapt a normalized ChimeraX OME-Zarr group to a Lodstone source.

    ``context_limits`` (maximum extent, maximum bytes) drops levels coarser than
    the first one usable as a context volume; see ``context_level_count``.
    """

    metadata = metadata or parse_ome_zarr_metadata(group)
    multiscales = metadata.multiscales
    datasets = list(multiscales.datasets)
    arrays = [group[dataset.path] for dataset in datasets]
    if context_limits is not None:
        max_extent, max_bytes = context_limits
        count = context_level_count(arrays, multiscales.spatial_indices, max_extent=max_extent, max_bytes=max_bytes)
        arrays, datasets = arrays[:count], datasets[:count]
    transforms = [_level_transform(multiscales, dataset) for dataset in datasets]
    return ArrayPyramidSource(
        arrays,
        axes=tuple(axis.name for axis in multiscales.axes),
        transforms=transforms,
        chunks=[tuple(int(value) for value in array.chunks) for array in arrays],
    )


def _pyramid_in_view(pyramid, view: View) -> bool:
    """Return False only when the image's box is certainly outside the view frustum.

    Conservative clip-space test: the box is culled only if all eight corners lie
    outside the same clip plane. Coordinates follow Lodstone's convention
    (``voxel_to_world`` of the finest level, then the displayed axes).
    """

    level = pyramid.levels[0]
    base = np.array([0.0 if value is None else float(value) for value in view.index], dtype=np.float64)
    corners = []
    for upper in product((False, True), repeat=len(view.displayed_axes)):
        point = base.copy()
        for axis, is_upper in zip(view.displayed_axes, upper, strict=True):
            point[axis] = float(level.shape[axis]) if is_upper else 0.0
        corners.append(point)
    homogeneous = np.concatenate([np.asarray(corners), np.ones((len(corners), 1))], axis=1)
    world = (np.asarray(level.voxel_to_world, dtype=np.float64) @ homogeneous.T).T
    local = np.zeros((len(corners), 4), dtype=np.float64)
    for local_axis, data_axis in enumerate(view.displayed_axes):
        local[:, local_axis] = world[:, data_axis]
    local[:, 3] = 1.0
    clip = (np.asarray(view.world_to_clip, dtype=np.float64) @ local.T).T
    if not np.all(np.isfinite(clip)):
        return True
    w = clip[:, 3]
    return not any(np.all(clip[:, axis] > w) or np.all(clip[:, axis] < -w) for axis in range(3))


class StreamedGridData(GridData):
    """Full-resolution grid of a streamed image that holds no data itself.

    The proxy volume built on it is what users see in ChimeraX's model and
    Volume Viewer panels: its region, levels and display drive streaming,
    while the streamed resolution levels render as its child drawings.
    ``sample(ijk_origin, ijk_size, ijk_step)`` supplies the proxy's own
    overview image from data already streamed, or ``None`` for an empty one.
    """

    def __init__(self, size_xyz, *, value_type, origin, step, name, sample) -> None:
        GridData.__init__(
            self,
            tuple(int(value) for value in size_xyz),
            value_type=value_type,
            origin=origin,
            step=step,
            name=name,
        )
        self._sample = sample

    def read_matrix(self, ijk_origin=(0, 0, 0), ijk_size=None, ijk_step=(1, 1, 1), progress=None):
        if ijk_size is None:
            ijk_size = self.size
        shape = tuple(
            max(1, (int(size) + int(step) - 1) // int(step)) for size, step in zip(ijk_size, ijk_step, strict=False)
        )
        array = self._sample(tuple(ijk_origin), tuple(ijk_size), tuple(ijk_step))
        if array is None or array.shape != tuple(reversed(shape)):
            return np.zeros(tuple(reversed(shape)), dtype=self.value_type)
        return array


class ChimeraXDispatcher:
    """Drain Lodstone target calls on ChimeraX's graphics thread."""

    def __init__(self, session) -> None:
        self._callbacks = deque()
        self._lock = Lock()
        self._handler = session.triggers.add_handler("graphics update", self._graphics_update)

    def __call__(self, callback) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def _graphics_update(self, *_args) -> None:
        # Bound host work per graphics cycle by time rather than count: most
        # deliveries take well under a millisecond, and running only one per
        # frame added a frame of latency to every hop of a plan. A slow
        # callback still ends the cycle's drain, so bursts cannot stall a frame.
        started = perf_counter()
        while True:
            with self._lock:
                if not self._callbacks:
                    return
                callback = self._callbacks.popleft()
            callback()
            if (perf_counter() - started) * 1000.0 >= DISPATCH_BUDGET_MS:
                return

    def close(self) -> None:
        if self._handler is not None:
            self._handler.remove()
            self._handler = None


class ChimeraXVolumeTarget:
    """Render bounded Lodstone resident windows as ChimeraX volumes."""

    slice_axis: int | None = None
    slice_index: int | None = None
    _progress_time = 0.0
    _slice_facing = 1
    _closed = False
    # Colour and lighting chosen on the proxy before real levels existed.
    _pending_appearance = None
    _time_axis: int | None = None
    _desired_counts: dict[int, int] = {}

    def __init__(
        self,
        owner,
        source,
        metadata,
        displayed_axes,
        *,
        name: str,
        channel_index: int,
        time_index: int,
        gpu_budget: int,
        snapshot_budget: int = DEFAULT_SNAPSHOT_BUDGET,
        upload_budget: int = DEFAULT_UPLOAD_BUDGET,
        max_focus_dimension: int = DEFAULT_MAX_FOCUS_DIMENSION,
        slice_axis: int | None = None,
        slice_index: int | None = None,
        parent=None,
    ) -> None:
        self.owner = owner
        self.session = owner.session
        # The proxy volume that owns this target's drawings, if any.
        self.parent = parent
        self.source = source
        self.metadata = metadata
        self.displayed_axes = tuple(displayed_axes)
        self.name = name
        self.channel_index = channel_index
        self.time_index = time_index
        axis_types = [axis.type for axis in metadata.multiscales.axes]
        self._time_axis = axis_types.index("time") if "time" in axis_types else None
        self.gpu_budget = gpu_budget
        self.snapshot_budget = min(int(snapshot_budget), gpu_budget)
        self.upload_budget = min(int(upload_budget), gpu_budget)
        self.context_budget = min(
            self.gpu_budget,
            self.snapshot_budget,
            self.upload_budget,
        )
        # Slice mode streams one plane: ``slice_axis`` is the data axis held
        # at ``slice_index`` (a finest-level index). Windows keep that axis
        # with length one, so each volume is drawn at the plane's depth.
        self.slice_axis = slice_axis
        self.slice_index = slice_index
        if slice_axis is not None and max_focus_dimension == DEFAULT_MAX_FOCUS_DIMENSION:
            max_focus_dimension = DEFAULT_MAX_SLICE_DIMENSION
        self.max_focus_dimension = int(max_focus_dimension)
        self.max_texture_extent = self._maximum_texture_extent()
        dtypes = [
            np.float32 if level.dtype in (np.dtype(np.float16), np.dtype(np.uint64)) else level.dtype
            for level in source.pyramid.levels
        ]
        self._state_lock = Lock()
        self._plan_context = {}
        self._current_request_epoch = 0
        self.timeline = deque(maxlen=512)
        self._warning_times = {}
        self.resident = ResidentArrays(
            source.pyramid,
            dtypes=dtypes,
            compose=True,
            on_timing=self._resident_timing,
        )
        self.resources = {}
        self.current_window = None
        self._front_resource = None
        self._front_resources = {}
        self._back_resources = {}
        self._pending_publication = None
        self._publication_context = {}
        self._published_windows = set()
        self._deferred_retired = set()
        self._context_level = len(source.pyramid.levels) - 1
        self._planned_target_level = None
        self._masked_focus = None
        self._display_state = None
        self._synchronizing_display = False
        self._progress_time = 0.0

        # Establish bounds before the first camera-driven plan. This lets the
        # normal ChimeraX open/view logic position the camera around the data.
        # Use the finest level's extent: a deep pyramid's coarsest level can be
        # a single voxel, whose zero-size bounds would fit the camera onto a
        # point inside the data and make the first plan request full
        # resolution everywhere.
        # A proxy volume already spans the data, so it provides the bounds.
        self._bounds_resource = None
        if parent is None:
            self._bounds_resource = self._create_bounds_volume(0)
            self._bounds_resource[2].display = self._channel_active()
        else:
            add_callback = getattr(parent, "add_volume_change_callback", None)
            if add_callback is not None:
                add_callback(self._volume_changed)

    def layout(self, view, pyramid) -> Layout:
        block_shape = VOLUME_BLOCK_SHAPE if self.slice_axis is None else (SLICE_BLOCK_EXTENT,) * 2
        options = {}
        if LAYOUT_HAS_LEVEL_BLOCK_SHAPES:
            # Thinner blocks where a level's chunks are thin, so one block
            # never waits on hundreds of megabytes of whole chunks.
            options["level_block_shapes"] = self._level_block_shapes(pyramid, block_shape)
        return Layout(
            kind="dense",
            # Logical focus blocks remain small while Stream's native-chunk
            # cache coalesces the larger underlying Zarr chunk reads.
            block_shape=block_shape,
            **options,
            mixed_lod=True,
            memory_limit=min(
                self.gpu_budget,
                self.snapshot_budget,
                self.upload_budget,
            ),
            squeeze_hidden=False,
            max_axis_extent=min(
                value
                for value in (
                    self.max_texture_extent,
                    self.max_focus_dimension,
                )
                if value is not None
            ),
            memory_policy="crop",
            # Translucent volumes benefit from a camera-centered column of
            # detail before spending the entire focus budget on a near slab.
            focus_depth_weight=0.5,
            focus_depth_target=0.5,
        )

    def _level_block_shapes(self, pyramid, block_shape):
        key = (id(pyramid), block_shape)
        cached = getattr(self, "_level_block_shapes_cache", None)
        if cached is None or cached[0] != key:
            # A slice's blocks span its in-plane axes only.
            axes = tuple(axis for axis in self.displayed_axes if axis != self.slice_axis)
            shapes = level_block_shapes(pyramid, axes, block_shape)
            cached = (key, shapes)
            self._level_block_shapes_cache = cached
        return cached[1]

    def register_plan(self, plan, request_epoch: int, reason: str) -> None:
        with self._state_lock:
            self._current_request_epoch = request_epoch
            self._planned_target_level = plan.target_level
            self._plan_context[id(plan)] = (request_epoch, reason)
            if len(self._plan_context) > 16:
                oldest = next(iter(self._plan_context))
                self._plan_context.pop(oldest, None)

    def invalidate_request(self, request_epoch: int) -> None:
        """Suppress stale texture publication as soon as motion resumes."""
        with self._state_lock:
            self._current_request_epoch = max(self._current_request_epoch, request_epoch)

    def stage_prepare(self, view, plan) -> PreparedResidency:
        request_epoch, reason = self._context(plan)
        started = perf_counter()
        transition = self.resident.prepare(plan)
        self._record_timing(
            "ResidentArrays.prepare",
            started,
            sum(window.nbytes for window in transition.prepared),
            request_epoch,
            plan.target_level,
            self._plan_shape(plan),
            reason,
            "cpu",
        )
        desired = plan.desired or plan.wanted
        counts = {}
        for tile in desired:
            counts[tile.level] = counts.get(tile.level, 0) + 1
        self._desired_counts = counts
        return PreparedResidency(
            transition,
            frozenset(tile.key for tile in desired),
            request_epoch,
            reason,
        )

    def prepare(self, view, plan, prepared: PreparedResidency):
        started = perf_counter()
        if prepared.request_epoch != self._current_request_epoch:
            return None
        transition = prepared.transition
        for window in transition.retired:
            if self._is_front_window(window):
                # Keep what is on screen until a replacement is shown.
                self._deferred_retired.add(window)
            else:
                self._retire_window(window)
        if self.current_window is None:
            with self.resident.lock:
                fallback = self.resident.active.get(plan.target_level)
            if fallback is not None:
                self._show_window(fallback)
            elif self._bounds_resource is not None:
                self._bounds_resource[2].display = self._channel_active()
        self._record_timing(
            "target.prepare",
            started,
            0,
            prepared.request_epoch,
            plan.target_level,
            self._plan_shape(plan),
            prepared.reason,
            "graphics",
        )
        return ResidentLease(self.resident, prepared.desired_keys)

    def stage(self, updates: Sequence[Update]):
        started = perf_counter()
        changes = self.resident.apply(updates)
        request_epoch = self._current_request_epoch
        self._record_timing(
            "ResidentArrays.apply",
            started,
            sum(update.data.nbytes for update in updates),
            request_epoch,
            updates[0].level if updates else None,
            updates[0].region.shape if updates else (),
            "stream-update",
            "cpu",
        )
        return changes

    def apply(self, changes) -> None:
        started = perf_counter()
        # All dense writes, composition, and value inspection have already
        # completed on Lodstone's runtime thread. The host callback is a
        # deliberately cheap stale-checked handoff.
        self._record_timing(
            "target.apply",
            started,
            0,
            self._current_request_epoch,
            changes[0].window.level if changes else None,
            changes[0].window.region.shape if changes else (),
            "stream-update",
            "graphics",
        )
        self._publish_progress(changes)

    def stage_phase(self, view, plan, phase: int):
        request_epoch, reason = self._context(plan)
        publications = []
        levels = {tile.level for tile in plan.desired if tile.phase == phase}
        with self.resident.lock:
            for level in sorted(levels):
                window = self.resident.windows.get(level)
                if window is None or not window.key_regions:
                    continue
                started = perf_counter()
                array, region = self._bounded_snapshot(window)
                value_range = self._value_range(array)
                transform = np.array(window.transform, copy=True)
                transform.setflags(write=False)
                publications.append(
                    PreparedPublication(
                        request_epoch=request_epoch,
                        channel=self.channel_index,
                        level=window.level,
                        region=region,
                        array=array,
                        transform=transform,
                        coverage=plan.coverage,
                        bytes=array.nbytes,
                        value_range=value_range,
                        reason=reason,
                    ),
                )
                self._record_timing(
                    "snapshot_copy_and_range",
                    started,
                    array.nbytes,
                    request_epoch,
                    window.level,
                    region.shape,
                    reason,
                    "cpu",
                )
        return tuple(publications)

    def _value_range(self, array: np.ndarray) -> tuple[float, float] | None:
        if not array.size:
            return None
        if self.slice_axis is None:
            return (float(np.min(array)), float(np.max(array)))
        # A slice is shown as an opaque grayscale image; clip the extreme
        # values so a few outliers do not flatten contrast. Zero marks masked
        # or missing samples, so it does not count toward the contrast.
        values = array[array != 0]
        if not values.size:
            return None
        low, high = np.percentile(values, SLICE_CONTRAST_PERCENTILES)
        return (float(low), float(high))

    def _progress_level(self, changes) -> int | None:
        """Level whose partial window to show for these resident changes.

        Normally the planned detail level. While nothing else is on screen,
        the coarse context level fills in progressively too, so a slow first
        load shows data instead of a black view.
        """
        levels = {change.window.level for change in changes if change.window.key_regions}
        if self._planned_target_level in levels:
            return self._planned_target_level
        if self._context_level in levels and self._context_still_filling():
            return self._context_level
        return None

    def _context_still_filling(self) -> bool:
        """True while the screen shows nothing but this timepoint's partial context.

        Once detail or another timepoint is shown, that stays on screen until
        the context level has fully loaded.
        """
        return all(
            level == self._context_level and self._is_current_time(self._publication_context.get(candidate[1][2]))
            for level, candidate in self._front_resources.items()
        )

    def _publish_progress(self, changes) -> None:
        """Show a streaming level's partially loaded window, at a bounded rate."""
        if self._closed or getattr(self.owner, "deleted", False):
            return
        level = self._progress_level(changes)
        if level is None:
            return
        now = perf_counter()
        interval = SLICE_PROGRESS_INTERVAL_S if self.slice_axis is not None else VOLUME_PROGRESS_INTERVAL_S
        if now - self._progress_time < interval:
            return
        with self.resident.lock:
            window = self.resident.windows.get(level)
            if window is None or not window.key_regions or all(change.window is not window for change in changes):
                return
            if len(window.key_regions) >= self._desired_counts.get(level, 0):
                # Fully loaded: phase completion publishes the final window.
                return
            array, region = self._bounded_snapshot(window)
            transform = np.array(window.transform, copy=True)
        transform.setflags(write=False)
        self._progress_time = now
        resource = self.resources.get(window)
        previous = None if resource is None else self._publication_context.get(resource[2])
        if previous is not None and not resource[2].deleted and previous.region == region:
            # Same window and extent as the last publication: refresh the
            # texture in place instead of building another volume.
            _array, grid, volume = resource
            grid.array = array
            _grid_values_changed(grid, volume)
            self.resources[window] = (array, grid, volume)
            self._publication_context[volume] = replace(previous, array=array, bytes=array.nbytes)
            if self._display_state is None and self.slice_axis is None:
                # Default levels follow the data while it loads.
                self._update_thresholds(window, None, final=False)
            self.redraw()
            return
        publication = PreparedPublication(
            request_epoch=self._current_request_epoch,
            channel=self.channel_index,
            level=level,
            region=region,
            array=array,
            transform=transform,
            coverage=None,
            bytes=array.nbytes,
            value_range=self._value_range(array),
            reason="progress",
        )
        self.phase_complete(None, None, None, (publication,))

    def phase_complete(self, view, plan, phase: int, publications) -> None:
        if self._closed:
            return
        for publication in publications:
            if publication.request_epoch != self._current_request_epoch or getattr(self.owner, "deleted", False):
                continue
            started = perf_counter()
            window = self._publication_window(publication.level)
            if window is None:
                continue
            old_resource = self.resources.get(window)
            _snapshot, grid, volume = self._create_volume(
                publication.array,
                publication.level,
                tuple(publication.region.start[axis] for axis in self.displayed_axes),
                request_epoch=publication.request_epoch,
                reason=publication.reason,
            )
            self.resources[window] = (publication.array, grid, volume)
            if old_resource is not None and not self._is_front_volume(old_resource[2]):
                self._timed_delete(old_resource[2], publication)
            self._link_channel_volumes(publication.level)
            self._update_thresholds(window, publication.value_range, final=publication.reason != "progress")
            self._schedule_snapshot_publish(window, volume, publication)
            self._record_timing(
                "phase_complete",
                started,
                publication.bytes,
                publication.request_epoch,
                publication.level,
                publication.region.shape,
                publication.reason,
                "graphics",
            )

    def _maximum_texture_extent(self):
        render = getattr(getattr(self.session, "main_view", None), "render", None)
        if render is None:
            return None
        try:
            render.make_current()
            return int(render.max_3d_texture_size())
        except (AttributeError, RuntimeError, ValueError):
            return None

    def _context(self, plan) -> tuple[int, str]:
        with self._state_lock:
            return self._plan_context.get(id(plan), (self._current_request_epoch, "unspecified"))

    @staticmethod
    def _plan_shape(plan) -> tuple[int, ...]:
        tiles = plan.desired or plan.wanted
        if not tiles:
            return ()
        start = [min(tile.region.start[axis] for tile in tiles) for axis in range(tiles[0].region.ndim)]
        stop = [max(tile.region.stop[axis] for tile in tiles) for axis in range(tiles[0].region.ndim)]
        return tuple(end - begin for begin, end in zip(start, stop, strict=True))

    def _resident_timing(
        self,
        operation: str,
        duration: float,
        bytes_processed: int,
        level: int,
        region: Region,
    ) -> None:
        request_epoch = self._current_request_epoch
        self._record_duration(
            operation,
            duration,
            bytes_processed,
            request_epoch,
            level,
            region.shape,
            "resident",
            "cpu",
        )

    def _record_timing(
        self,
        operation: str,
        started: float,
        bytes_processed: int,
        request_epoch: int,
        level: int | None,
        roi_shape: tuple[int, ...],
        reason: str,
        thread: str,
    ) -> None:
        self._record_duration(
            operation,
            perf_counter() - started,
            bytes_processed,
            request_epoch,
            level,
            roi_shape,
            reason,
            thread,
        )

    def _record_duration(
        self,
        operation: str,
        duration: float,
        bytes_processed: int,
        request_epoch: int,
        level: int | None,
        roi_shape: tuple[int, ...],
        reason: str,
        thread: str,
    ) -> None:
        record = TimingRecord(
            perf_counter(),
            operation,
            duration * 1000.0,
            int(bytes_processed),
            request_epoch,
            level,
            tuple(int(value) for value in roi_shape),
            self.channel_index,
            reason,
            thread,
        )
        with self._state_lock:
            self.timeline.append(record)
            crossed = [threshold for threshold in SLOW_CALLBACK_THRESHOLDS_MS if record.duration_ms >= threshold]
            threshold = crossed[-1] if crossed else None
            now = perf_counter()
            warning_key = (operation, threshold)
            last_warning = self._warning_times.get(warning_key, 0.0)
            should_warn = thread == "graphics" and threshold is not None and now - last_warning >= 5.0
            if should_warn:
                self._warning_times[warning_key] = now
        if should_warn:
            self.session.logger.warning(
                f"Lodstone slow graphics callback: {operation} "  # noqa: G004
                f"{record.duration_ms:.1f} ms, {record.bytes_processed / 1024**2:.1f} MiB, "
                f"epoch {request_epoch}, level {level}, roi {record.roi_shape}, "
                f"channel {self.channel_index}, reason {reason}",
            )

    def _slice_plane(self, level: int) -> int:
        """Index at ``level`` of the plane nearest the finest-level slice."""
        finest = np.asarray(self.source.pyramid.levels[0].voxel_to_world, dtype=np.float64)
        coarse = np.asarray(self.source.pyramid.levels[level].voxel_to_world, dtype=np.float64)
        point = np.zeros(finest.shape[0], dtype=np.float64)
        point[self.slice_axis] = self.slice_index
        point[-1] = 1.0
        mapped = np.linalg.solve(coarse, finest @ point)[self.slice_axis]
        size = self.source.pyramid.levels[level].shape[self.slice_axis]
        return min(max(math.floor(float(mapped) + 0.5), 0), size - 1)

    def _place_slice_volume(self, volume, level: int) -> None:
        """Set a slice volume slightly behind finer levels, as seen by the camera.

        Coplanar planes would fight over depth: the coarse context's masked,
        transparent samples still claim depth and hide the detail plane. Half
        a finest voxel per level, away from the camera, orders the levels
        without visibly changing their scale.
        """
        from chimerax.geometry import translation

        finest = np.asarray(self.source.pyramid.levels[0].voxel_to_world, dtype=np.float64)
        step = abs(float(finest[self.slice_axis, self.slice_axis]))
        if self.parent is None:
            planes = -level  # finer levels in front
        elif level == self._context_level:
            planes = -1  # behind the proxy, which shows the same overview
        else:
            planes = self._context_level - level  # in front of the proxy, finer nearer
        # Volumes are built at the slice depth of their time; follow the
        # current slice so every level stays ordered around the proxy plane.
        shift = self._slice_depth() - getattr(volume, "_lodstone_depth", self._slice_depth())
        offset = [0.0, 0.0, 0.0]
        offset[len(self.displayed_axes) - 1 - self.displayed_axes.index(self.slice_axis)] = (
            shift + self._slice_facing * planes * 0.5 * step
        )
        volume.position = translation(offset)

    def plane_changed(self) -> None:
        """Follow a new slice index at once: move every level to the new depth
        and hide levels whose streamed plane no longer matches the slice.

        Without this the proxy jumped to the new plane while streamed levels
        stayed at the old one, so depending on the direction of travel the
        overview covered the detail or the detail froze over the overview.
        """
        resliced_context = False
        seen = set()
        # Front (displayed) volumes and newer back buffers are separate
        # volumes; both must follow the plane.
        entries = [*self._front_resources.values(), *self.resources.items()]
        for window, resource in entries:
            volume = resource[2]
            if id(volume) in seen or volume.deleted:
                continue
            seen.add(id(volume))
            self._place_slice_volume(volume, window.level)
            publication = self._publication_context.get(volume)
            if publication is None:
                continue
            if publication.region.start[self.slice_axis] == self._slice_plane(window.level):
                continue
            if self._reslice_resident(window, volume):
                resliced_context = resliced_context or window.level == self._context_level
                continue
            if window.level != self._context_level:
                volume.display = False
        if resliced_context:
            self._masked_focus = None
            focus = self._active_focus_publication()
            if focus is not None and focus.region.start[self.slice_axis] == self._slice_plane(focus.level):
                self._mask_context(focus)
            self._refresh_proxy()
        self.redraw()

    def _reslice_resident(self, window: ResidentWindow, volume) -> bool:
        """Show the new slice plane from data already resident for ``window``.

        Resident windows (notably the coarse context, which spans whole native
        chunks) often hold many planes, so the image can follow the slice at
        once instead of sliding the old plane along until the next publication.
        Returns ``False`` when the plane is outside the window or the in-plane
        extent would change.
        """
        grid = volume.data
        previous = self._publication_context.get(volume)
        plane = self._slice_plane(window.level)
        with self.resident.lock:
            if not window.region.start[self.slice_axis] <= plane < window.region.stop[self.slice_axis]:
                return False
            array, region = self._bounded_snapshot(window)
        in_plane = [axis for axis in self.displayed_axes if axis != self.slice_axis]
        if previous is None or any(
            region.start[axis] != previous.region.start[axis] or region.stop[axis] != previous.region.stop[axis]
            for axis in in_plane
        ):
            return False
        buffer = np.expand_dims(array, axis=0) if len(self.displayed_axes) == 2 else array
        grid.array = buffer
        _grid_values_changed(grid, volume)
        resource = (buffer, grid, volume)
        if window in self.resources and self.resources[window][2] is volume:
            self.resources[window] = resource
        for table in (self._front_resources, self._back_resources):
            for level, candidate in tuple(table.items()):
                if candidate[1][2] is volume:
                    table[level] = (candidate[0], resource)
        if self._front_resource is not None and self._front_resource[1][2] is volume:
            self._front_resource = (self._front_resource[0], resource)
        self._publication_context[volume] = replace(previous, array=array, region=region, bytes=array.nbytes)
        if self._is_front_volume(volume):
            volume.display = self._channel_active()
        return True

    def set_slice_facing(self, facing: int) -> None:
        """Record which side of the slice the camera is on (+1 or -1) and reorder."""
        if facing == self._slice_facing:
            return
        self._slice_facing = facing
        for window, (_array, _grid, volume) in tuple(self.resources.items()):
            if not volume.deleted:
                self._place_slice_volume(volume, window.level)

    def close(self) -> None:
        """Delete this target's drawings and stop following its parent."""
        self._closed = True
        if self.parent is not None:
            remove = getattr(self.parent, "remove_volume_change_callback", None)
            if remove is not None:
                with contextlib.suppress(ValueError):
                    remove(self._volume_changed)
        volumes = [resource[2] for resource in self.resources.values()]
        for table in (self._front_resources, self._back_resources):
            volumes.extend(candidate[1][2] for candidate in table.values())
        if self._pending_publication is not None:
            volumes.append(self._pending_publication[1])
        if self._bounds_resource is not None:
            volumes.append(self._bounds_resource[2])
        for volume in volumes:
            self._delete_volume(volume)
        self.resources.clear()
        self._front_resources.clear()
        self._back_resources.clear()
        self._publication_context.clear()
        self._pending_publication = self._bounds_resource = self._front_resource = None
        self.current_window = None

    def sample_overview(self, ijk_origin, ijk_size, ijk_step):
        """The proxy's image: the streamed context level, resampled to its grid.

        Indices are finest-level x, y, z. Returns ``None`` until a context
        level has been published.
        """
        candidate = self._front_resources.get(self._context_level)
        if candidate is None:
            return None
        context = self._publication_context.get(candidate[1][2])
        if context is None:
            return None
        finest = np.asarray(self.source.pyramid.levels[0].voxel_to_world, dtype=np.float64)
        indices = []
        for spatial, data_axis in enumerate(self.displayed_axes):
            xyz_axis = len(self.displayed_axes) - 1 - spatial
            count = max(1, (int(ijk_size[xyz_axis]) + int(ijk_step[xyz_axis]) - 1) // int(ijk_step[xyz_axis]))
            fine = int(ijk_origin[xyz_axis]) + int(ijk_step[xyz_axis]) * np.arange(count)
            if data_axis == self.slice_axis:
                # The context holds one plane; use it for the requested plane.
                indices.append(np.zeros(count, dtype=np.int64))
                continue
            world = finest[data_axis, data_axis] * fine + finest[data_axis, -1]
            coarse = (world - context.transform[data_axis, -1]) / context.transform[data_axis, data_axis]
            local = np.floor(coarse + 0.5).astype(np.int64) - context.region.start[data_axis]
            indices.append(np.clip(local, 0, context.array.shape[spatial] - 1))
        return context.array[np.ix_(*indices)]

    def _refresh_proxy(self) -> None:
        data = getattr(self.parent, "data", None)
        if data is None or self.slice_axis is None:
            return
        clear = getattr(data, "clear_cache", None)
        if clear is not None:
            clear()
        data.values_changed()

    def _slice_depth(self) -> float:
        """World coordinate (Angstrom) of the finest-level slice plane."""
        finest = np.asarray(self.source.pyramid.levels[0].voxel_to_world, dtype=np.float64)
        point = np.zeros(finest.shape[0], dtype=np.float64)
        point[self.slice_axis] = self.slice_index
        point[-1] = 1.0
        return float((finest @ point)[self.slice_axis])

    def _spatial_window(self, window: ResidentWindow) -> tuple[np.ndarray, list[int]]:
        """Spatial view of a window and its start, cut to the plane in slice mode.

        Lodstone's overview tiles span whole native chunks along hidden axes,
        so a slice's coarse context window can be many planes thick. Drawn as
        an opaque stack, its near planes would hide the streamed detail plane.
        """
        selection = tuple(slice(None) if axis in self.displayed_axes else 0 for axis in range(window.region.ndim))
        spatial = window.data[selection]
        start = [window.region.start[axis] for axis in self.displayed_axes]
        if self.slice_axis is not None:
            position = self.displayed_axes.index(self.slice_axis)
            offset = self._slice_plane(window.level) - start[position]
            offset = min(max(offset, 0), spatial.shape[position] - 1)
            cut = [slice(None)] * spatial.ndim
            cut[position] = slice(offset, offset + 1)
            spatial = spatial[tuple(cut)]
            start[position] += offset
        return spatial, start

    def _bounded_snapshot(self, window: ResidentWindow) -> tuple[np.ndarray, Region]:
        spatial, spatial_start = self._spatial_window(window)
        shape = [min(int(size), self.max_focus_dimension) for size in spatial.shape]
        byte_limit = min(self.snapshot_budget, self.upload_budget)
        while int(np.prod(shape)) * spatial.dtype.itemsize > byte_limit:
            axis = int(np.argmax(shape))
            shape[axis] = max(1, shape[axis] // 2)
        starts = [(size - kept) // 2 for size, kept in zip(spatial.shape, shape, strict=True)]
        slices = tuple(slice(start, start + kept) for start, kept in zip(starts, shape, strict=True))
        snapshot = np.array(spatial[slices], copy=True)
        snapshot.setflags(write=False)
        region_start = list(window.region.start)
        region_stop = list(window.region.stop)
        for spatial_axis, data_axis in enumerate(self.displayed_axes):
            region_start[data_axis] = spatial_start[spatial_axis] + starts[spatial_axis]
            region_stop[data_axis] = region_start[data_axis] + shape[spatial_axis]
        return snapshot, Region(tuple(region_start), tuple(region_stop))

    def _publication_window(self, level: int):
        with self.resident.lock:
            return self.resident.windows.get(level)

    def _buffer_region(self, buffer, window: ResidentWindow, region):
        slices = tuple(
            slice(
                region.start[axis] - window.region.start[axis],
                region.stop[axis] - window.region.start[axis],
            )
            for axis in self.displayed_axes
        )
        return buffer[slices]

    def discard(self, keys: Collection[TileKey]) -> None:
        self.resident.discard(keys)

    def complete(self, view, plan) -> None:
        if self._closed:
            return
        started = perf_counter()
        transition = self.resident.complete(plan, retain_levels=True)
        for window in transition.retired:
            if self._is_front_window(window):
                # Keep what is on screen until a replacement is shown.
                self._deferred_retired.add(window)
            else:
                self._retire_window(window)
        with self.resident.lock:
            target = self.resident.active.get(plan.target_level)
        presenter = None
        if target is not None:
            presenter = getattr(self.owner, "present_lodstone_level", None)
            if presenter is None:
                self._show_window(target)
                self._flush_deferred_retired()
            else:
                presenter(target.level, self)
        if presenter is None:
            self._retain_clipmap_levels({self._context_level, plan.target_level})
        if plan.target_level == self._context_level:
            self._restore_context()
        if self._bounds_resource is not None:
            self._delete_volume(self._bounds_resource[2])
            self._bounds_resource = None
        request_epoch, reason = self._context(plan)
        self._record_timing(
            "target.complete",
            started,
            0,
            request_epoch,
            plan.target_level,
            self._plan_shape(plan),
            reason,
            "graphics",
        )

    def redraw(self) -> None:
        self.session.main_view.redraw_needed = True

    def _ensure_window(self, window: ResidentWindow):
        if window in self.resources:
            return self.resources[window]
        buffer, spatial_start = self._spatial_window(window)
        resource = self._create_volume(buffer, window.level, tuple(spatial_start))
        self.resources[window] = resource
        return resource

    def _create_bounds_volume(self, level: int):
        info = self.source.pyramid.levels[level]
        full_shape = tuple(1 if axis == self.slice_axis else info.shape[axis] for axis in self.displayed_axes)
        # The outline box encloses whole voxels, so few placeholder samples
        # would make it overshoot the data by half a (huge) sample per side.
        shape = tuple(min(size, BOUNDS_SAMPLES) for size in full_shape)
        step_scale = tuple(
            (full_size - 1) / (size - 1) if size > 1 else 1.0 for full_size, size in zip(full_shape, shape, strict=True)
        )
        # In slice mode the placeholder is the plane itself, so the camera
        # fits the slice instead of the whole volume.
        start = tuple(self.slice_index if axis == self.slice_axis else 0 for axis in self.displayed_axes)
        dtype = self.resident.dtypes[level]
        resource = self._create_volume(
            np.zeros(shape, dtype=dtype),
            level,
            start,
            step_scale=step_scale,
        )
        # Outline the data's extent until the first streamed level replaces
        # this placeholder, so the user sees where data is coming in. Its
        # zero samples lie below the image levels and stay invisible.
        # The guard keeps this from being captured as a user display change.
        set_parameters = getattr(resource[2], "set_parameters", None)
        if set_parameters is not None:
            self._synchronizing_display = True
            try:
                set_parameters(show_outline_box=True, image_levels=((1.0, 0.0), (2.0, 0.0)))
            finally:
                self._synchronizing_display = False
        resource[2].update_drawings()
        return resource

    def _create_volume(
        self,
        buffer,
        level: int,
        spatial_start,
        *,
        step_scale=None,
        request_epoch: int = 0,
        reason: str = "bounds",
    ):
        started = perf_counter()
        dataset = self.metadata.multiscales.datasets[level]
        step, origin = spatial_transform_angstrom(self.metadata.multiscales, dataset)
        if step_scale is not None:
            step = tuple(value * factor for value, factor in zip(step, step_scale, strict=True))
        origin = tuple(value + spatial_start[axis] * step[axis] for axis, value in enumerate(origin))
        if self.slice_axis is not None:
            # Draw every level at the slice's own depth (then nudged by
            # _place_slice_volume). Coarse voxel centers sit up to half a coarse
            # voxel away, and with a perspective camera planes at different
            # depths render at different scales.
            position = self.displayed_axes.index(self.slice_axis)
            origin = tuple(self._slice_depth() if axis == position else value for axis, value in enumerate(origin))
        if len(self.displayed_axes) == 2:
            buffer = np.expand_dims(buffer, axis=0)
            step_xyz = (step[1], step[0], 1.0)
            origin_xyz = (origin[1], origin[0], 0.0)
        else:
            step_xyz = tuple(reversed(step))
            origin_xyz = tuple(reversed(origin))

        grid = ArrayGridData(buffer, origin=origin_xyz, step=step_xyz, name=f"{self.name} L{level}")
        grid.channel = self.channel_index
        grid.time = self.time_index
        volume = volume_from_grid_data(
            grid,
            self.session,
            style="image",
            open_model=False,
            show_dialog=False,
        )
        volume.name = f"{self.name} L{level}"
        # Streamed volumes follow the model's current time; show them by
        # channel only, and leave the time out of their names.
        _apply_omero_display(
            volume,
            self.metadata.omero,
            self.channel_index,
            0,
            "channel" in [axis.type for axis in self.metadata.multiscales.axes],
            False,
            self.name,
        )
        palette = palette_channel_rgba(
            self.metadata.omero,
            getattr(self.owner, "_channel_count", 1),
            self.channel_index,
        )
        if palette is not None:
            volume.set_parameters(default_rgba=palette)
        volume.display = False
        if self.slice_axis is not None:
            volume._lodstone_depth = self._slice_depth()
            self._place_slice_volume(volume, level)
        if self.parent is None:
            self.owner.add([volume])
        else:
            # A drawing, not a model: streamed levels come and go without
            # appearing in the model and Volume Viewer panels.
            self.parent.add_drawing(volume)
        add_callback = getattr(volume, "add_volume_change_callback", None)
        if add_callback is not None:
            add_callback(self._volume_changed)
        if self._display_state is not None:
            self._apply_display_state(volume, self._display_state)
        self.sync_projection_mode(volume)
        self._record_timing(
            "_create_volume",
            started,
            buffer.nbytes,
            request_epoch,
            level,
            buffer.shape,
            reason,
            "graphics",
        )
        return buffer, grid, volume

    def _link_channel_volumes(self, level: int) -> None:
        if self.parent is not None:
            return  # The proxy volumes carry the channel grouping.
        volumes = []
        for controller in getattr(self.owner, "controllers", ()):
            for window, (_buffer, _grid, volume) in controller.target.resources.items():
                if window.level == level and not volume.deleted:
                    volumes.append(volume)
                    break
        if len(volumes) > 1:
            from chimerax.map.volume import MapChannels

            MapChannels(sorted(volumes, key=lambda volume: volume.data.channel))

    def _schedule_snapshot_publish(
        self,
        window: ResidentWindow,
        volume,
        publication: PreparedPublication,
    ) -> None:
        previous_pending = self._pending_publication
        if previous_pending is not None and previous_pending[1] is not volume:
            self._delete_volume(previous_pending[1])
        token = object()
        self._pending_publication = (token, volume)
        self._publication_context[volume] = publication

        def publish() -> None:
            if self._pending_publication != (token, volume):
                return
            self._pending_publication = None
            if self._closed:
                self._delete_volume(volume)
                return
            if publication.request_epoch != self._current_request_epoch:
                if not volume.deleted:
                    self._timed_delete(volume, publication)
                return
            resource = self.resources.get(window)
            if volume.deleted or resource is None or resource[2] is not volume:
                return
            # Texture creation during a graphics-update trigger can disturb
            # that frame on older ChimeraX Dailies. Run between frames instead.
            started = perf_counter()
            volume.update_drawings()
            self._record_timing(
                "volume.update_drawings",
                started,
                publication.bytes,
                publication.request_epoch,
                publication.level,
                publication.region.shape,
                publication.reason,
                "graphics",
            )
            previous = self._back_resources.get(window.level)
            if previous is not None and previous[1][2] is not volume:
                self._timed_delete(previous[1][2], publication)
            self._back_resources[window.level] = (window, resource)
            self._published_windows.add(window)
            presenter = getattr(self.owner, "present_lodstone_level", None)
            if presenter is None:
                retired = self._activate_back_timed(window.level)
                if retired is not None:
                    self._timed_delete(
                        retired[2],
                        self._publication_context.get(retired[2], publication),
                    )
            else:
                presenter(window.level, self)
            self.session.main_view.redraw_needed = True

        ui = getattr(self.session, "ui", None)
        if ui is None or not ui.is_gui:
            publish()
            return
        timers = getattr(self.session, "_lodstone_publish_timers", [])
        timers.append(ui.timer(0, publish))
        self.session._lodstone_publish_timers = timers

    def _timed_delete(self, volume, publication: PreparedPublication) -> None:
        started = perf_counter()
        self._delete_volume(volume)
        self._publication_context.pop(volume, None)
        self._record_timing(
            "old_volume_deletion",
            started,
            publication.bytes,
            publication.request_epoch,
            publication.level,
            publication.region.shape,
            publication.reason,
            "graphics",
        )

    def _activate_back_timed(self, level: int):
        candidate = self._back_resources.get(level)
        publication = None if candidate is None else self._publication_context.get(candidate[1][2])
        started = perf_counter()
        retired = self._activate_back(level)
        if publication is not None:
            self._record_timing(
                "front_back_activation",
                started,
                publication.bytes,
                publication.request_epoch,
                publication.level,
                publication.region.shape,
                publication.reason,
                "graphics",
            )
        return retired

    def _show_window(self, window: ResidentWindow) -> None:
        retired = self._activate_back_timed(window.level)
        if retired is not None:
            self._delete_volume(retired[2])
            return
        resource = self.resources.get(window)
        if resource is None or self._front_resource == (window, resource):
            return
        active = self._channel_active()
        if self._bounds_resource is not None:
            # The proxy has done its job once a completed resident volume can
            # supply real bounds. Removing it also makes ChimeraX recompute
            # clipping/drawings for the newly visible child on older Dailies.
            self._delete_volume(self._bounds_resource[2])
            self._bounds_resource = None
        keep = {self._context_level, window.level}
        for existing, (_buffer, _grid, volume) in self.resources.items():
            volume.display = active and existing.level in keep
        self.current_window = window
        self._front_resource = (window, resource)
        self._front_resources[window.level] = (window, resource)

    def _activate_back(self, level: int):
        """Atomically select an initialized back buffer, returning the old front."""

        candidate = self._back_resources.pop(level, None)
        if candidate is None:
            return None
        window, resource = candidate
        if getattr(resource[2], "deleted", False):
            # Retired (for example by a newer plan) after it was staged.
            return None
        previous = self._front_resources.get(level)
        old = None if previous is None else previous[1]
        active = self._channel_active()
        resource[2].display = active
        if old is not None and old is not resource and not getattr(old[2], "deleted", False):
            old[2].display = False
        if self._bounds_resource is not None:
            self._delete_volume(self._bounds_resource[2])
            self._bounds_resource = None
        self.current_window = window
        self._front_resource = candidate
        self._front_resources[level] = candidate
        self._hide_stale_times(resource[2])
        if level == self._context_level:
            self._refresh_proxy()
            self._masked_focus = None
            focus = self._active_focus_publication()
            if focus is not None:
                self._mask_context(focus)
        else:
            publication = self._publication_context.get(resource[2])
            if publication is not None:
                self._mask_context(publication)
        return old if old is not resource else None

    def set_time(self, time_index: int) -> None:
        """Follow the model to another timepoint; levels already shown stay until replaced."""
        self.time_index = int(time_index)

    def _publication_time(self, publication: PreparedPublication | None) -> int | None:
        if publication is None or self._time_axis is None:
            return None
        return int(publication.region.start[self._time_axis])

    def _is_current_time(self, publication: PreparedPublication | None) -> bool:
        time = self._publication_time(publication)
        return time is None or time == self.time_index

    def _hide_stale_times(self, shown_volume) -> None:
        """Once ``shown_volume`` shows the current time, hide levels of other times.

        Until then, the previous timepoint stays on screen rather than nothing;
        afterwards, older detail would mix timepoints.
        """
        if not self._is_current_time(self._publication_context.get(shown_volume)):
            return
        for _level, (_window, resource) in tuple(self._front_resources.items()):
            volume = resource[2]
            if volume is shown_volume or volume.deleted:
                continue
            if not self._is_current_time(self._publication_context.get(volume)):
                volume.display = False

    def _is_front_window(self, window: ResidentWindow) -> bool:
        return window is self.current_window or any(
            candidate[0] is window for candidate in self._front_resources.values()
        )

    def _is_front_volume(self, volume) -> bool:
        return any(resource[1][2] is volume for resource in self._front_resources.values())

    def _retain_clipmap_levels(self, keep: set[int]) -> None:
        """Retire renderer resources outside the context/focus clipmap pair."""
        for window in tuple(self.resources):
            if window.level not in keep and window is not self.current_window:
                self._retire_window(window)

    def _hide_other_focus_levels(self, level: int) -> None:
        keep = {self._context_level, level}
        for existing_level, (_window, resource) in self._front_resources.items():
            if existing_level not in keep:
                resource[2].display = False

    def _active_focus_publication(self) -> PreparedPublication | None:
        candidates = [
            (level, candidate)
            for level, candidate in self._front_resources.items()
            if level != self._context_level and self._is_current_time(self._publication_context.get(candidate[1][2]))
        ]
        if not candidates:
            return None
        _level, (_window, resource) = min(candidates, key=lambda item: item[0])
        return self._publication_context.get(resource[2])

    def _restore_context(self) -> None:
        candidate = self._front_resources.get(self._context_level)
        if candidate is None or self._masked_focus is None:
            return
        _window, (base, grid, volume) = candidate
        grid.array = base
        _grid_values_changed(grid, volume)
        self._masked_focus = None

    def _mask_context(self, focus: PreparedPublication) -> None:
        """Keep coarse context outside occupied fine focus samples."""
        candidate = self._front_resources.get(self._context_level)
        identity = (focus.level, focus.region)
        if candidate is None or self._masked_focus == identity:
            return
        _window, (base, grid, volume) = candidate
        context = self._publication_context.get(volume)
        if context is None:
            return
        if self._publication_time(context) != self._publication_time(focus):
            # Masking with another timepoint's detail would cut holes in the wrong places.
            return
        mapped = _region_in_level(focus.region, focus.transform, context.transform)
        if self.slice_axis is not None:
            # Context and focus are both the slice, but their planes sit at
            # different depths (coarse voxel centers); compare in-plane only.
            start, stop = list(mapped.start), list(mapped.stop)
            start[self.slice_axis] = context.region.start[self.slice_axis]
            stop[self.slice_axis] = context.region.stop[self.slice_axis]
            mapped = Region(tuple(start), tuple(stop))
        overlap = mapped.intersection(context.region)
        masked = base.copy()
        if overlap is not None:
            masked[_hidden_context(base.shape, context, focus, self.displayed_axes, self.slice_axis)] = 0
        grid.array = masked
        _grid_values_changed(grid, volume)
        self._masked_focus = identity

    def _retire_window(self, window: ResidentWindow) -> None:
        resource = self.resources.pop(window, None)
        for level, candidate in tuple(self._back_resources.items()):
            if candidate[0] is window:
                self._back_resources.pop(level, None)
        self._published_windows.discard(window)
        front = self._front_resources.get(window.level)
        if front is not None and front[0] is window:
            self._front_resources.pop(window.level, None)
        masked_by = None
        if resource is not None:
            masked_by = self._publication_context.pop(resource[2], None)
            self._delete_volume(resource[2])
        if (
            masked_by is not None
            and window.level != self._context_level
            and self._masked_focus == (masked_by.level, masked_by.region)
        ):
            # The context was masked for this focus; mask it for the
            # remaining one, or show it whole, instead of leaving a hole.
            focus = self._active_focus_publication()
            if focus is None:
                self._restore_context()
            else:
                self._masked_focus = None
                self._mask_context(focus)
        if self.current_window is window:
            self.current_window = None
            self._front_resource = None

    def _flush_deferred_retired(self) -> None:
        for window in tuple(self._deferred_retired):
            if window is not self.current_window and not self._is_front_window(window):
                self._deferred_retired.discard(window)
                self._retire_window(window)

    @staticmethod
    def _delete_volume(volume) -> None:
        # A front buffer can also remain referenced by a deferred resident
        # window after the multichannel coordinator has retired it.  ChimeraX
        # treats a repeated Model.delete() as an error, so deletion is the
        # idempotent ownership boundary for all of those retirement paths.
        if volume.deleted:
            return
        volume.display = False
        manager = getattr(volume.session, "_volume_update_manager", None)
        if manager is not None:
            # ChimeraX Daily builds before 2026-08-17 can retain a hidden or
            # deleted volume in only one of these two companion sets, then
            # raise KeyError on the next graphics update.
            manager._volumes_to_update.discard(volume)
            manager._displayed_volumes_to_update.discard(volume)
        volume.delete()

    def _channel_active(self) -> bool:
        omero = self.metadata.omero
        if omero and self.channel_index < len(omero.channels):
            return omero.channels[self.channel_index].active
        return True

    def _update_thresholds(
        self,
        window: ResidentWindow,
        value_range: tuple[float, float] | None,
        *,
        final: bool = True,
    ) -> None:
        volume = self.resources[window][2]
        if self._display_state is not None:
            self._apply_display_state(volume, self._display_state)
            return
        if self.slice_axis is None and hasattr(volume, "default_rgba"):
            # Rendered in depth, a ramp from zero (OMERO windows usually start
            # there) lets dim background add up to an opaque box. Use
            # ChimeraX's histogram-based default levels, as non-streamed
            # images do, from loaded (nonzero) samples only: a partly loaded
            # window is mostly zeros.
            levels = _initial_image_levels(window.data)
            if levels is None:
                return
            from chimerax.map.volume import saturate_rgba

            colors = [saturate_rgba(volume.default_rgba)] * len(levels)
            guarded = self._synchronizing_display
            self._synchronizing_display = True
            try:
                volume.set_parameters(image_levels=levels, image_colors=colors)
            finally:
                self._synchronizing_display = guarded
            if self._pending_appearance is not None:
                self._apply_appearance(volume, self._pending_appearance)
            if final:
                self._remember_display_state(volume)
            return
        omero = self.metadata.omero
        display_window = None
        if omero and self.channel_index < len(omero.channels):
            display_window = omero.channels[self.channel_index].window
        if usable_display_window(display_window, window.data.dtype, value_range):
            volume.set_parameters(
                image_levels=[
                    (display_window.start, 0.0),
                    (display_window.end, 1.0),
                ],
            )
        elif value_range is not None and value_range[1] > value_range[0]:
            if self.slice_axis is None:
                volume.set_parameters(image_levels=[(value_range[0], 0.0), (value_range[1], 1.0)])
            elif getattr(self.owner, "_channel_count", 1) > 1:
                # Channels on one plane are blended by ChimeraX, which draws
                # nothing for opaque colormaps: ramp each channel's colour up
                # from transparent instead, the usual fluorescence composite.
                from chimerax.map.volume import saturate_rgba

                low, high = value_range
                color = saturate_rgba(volume.default_rgba)
                volume.set_parameters(image_levels=[(low, 0.0), (high, 1.0)], image_colors=[color, color])
                if self._pending_appearance is not None:
                    # A colour chosen before data arrived, as with 'volume color'.
                    self._apply_appearance(volume, self._pending_appearance)
            else:
                # Constant full brightness with a black-to-white ramp keeps the
                # plane opaque, like a conventional electron micrograph. Zero
                # stays below the first level, so masked context samples are
                # transparent and never cover the detail plane.
                low, high = value_range
                black, white = (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)
                floor = 0.5 if np.issubdtype(window.data.dtype, np.integer) else low * 1e-3
                if 0 < floor < low:
                    levels, colors = [(floor, 1.0), (low, 1.0), (high, 1.0)], [black, black, white]
                else:
                    levels, colors = [(low, 1.0), (high, 1.0)], [black, white]
                volume.set_parameters(image_levels=levels, image_colors=colors)
        self._remember_display_state(volume)

    def _remember_display_state(self, volume) -> None:
        """Keep ``volume``'s display for every level and show it on the proxy."""
        state = self._capture_display_state(volume)
        if state is not None:
            self._display_state = state
            if self.parent is not None and hasattr(self.parent, "set_parameters"):
                self._apply_display_state(self.parent, state)

    def _volume_changed(self, volume, change: str) -> None:
        if self._synchronizing_display or change not in {
            "thresholds changed",
            "colors changed",
        }:
            return
        state = self._capture_display_state(volume)
        if state is None:
            return
        if volume is self.parent and state.image_levels == PROXY_PLACEHOLDER_LEVELS:
            # The proxy has no real levels yet (for example a colour set right
            # after opening): pass on its colour and lighting, not its levels.
            self._pending_appearance = state
            self._synchronizing_display = True
            try:
                for other in self._level_volumes():
                    self._apply_appearance(other, state)
            finally:
                self._synchronizing_display = False
            return
        self._display_state = state
        self._synchronizing_display = True
        try:
            for other in self._level_volumes():
                if other is not volume:
                    self._apply_display_state(other, state)
        finally:
            self._synchronizing_display = False

    def _level_volumes(self) -> list:
        """Every live streamed volume: current, displayed and pending."""
        volumes = {id(resource[2]): resource[2] for resource in self.resources.values()}
        for table in (self._front_resources, self._back_resources):
            volumes.update((id(candidate[1][2]), candidate[1][2]) for candidate in table.values())
        return [volume for volume in volumes.values() if not volume.deleted]

    @staticmethod
    def _appearance_color(state: VolumeDisplayState) -> tuple[float, ...]:
        return tuple(state.image_colors[-1]) if state.image_colors else tuple(state.default_rgba)

    def _apply_appearance(self, volume, state: VolumeDisplayState) -> None:
        """Apply ``state``'s colour and lighting, keeping ``volume``'s own levels."""
        color = self._appearance_color(state)
        guarded = self._synchronizing_display
        self._synchronizing_display = True
        try:
            volume.set_parameters(
                image_colors=[color] * len(volume.image_levels),
                image_brightness_factor=state.image_brightness_factor,
                transparency_depth=state.transparency_depth * self._depth_scale(volume),
                default_rgba=state.default_rgba,
            )
        finally:
            self._synchronizing_display = guarded

    def _capture_display_state(self, volume) -> VolumeDisplayState | None:
        attributes = (
            "image_levels",
            "image_colors",
            "image_brightness_factor",
            "transparency_depth",
            "default_rgba",
        )
        if any(not hasattr(volume, attribute) for attribute in attributes):
            return None
        return VolumeDisplayState(
            tuple(tuple(value) for value in volume.image_levels),
            tuple(tuple(value) for value in volume.image_colors),
            float(volume.image_brightness_factor),
            float(volume.transparency_depth) / self._depth_scale(volume),
            tuple(float(value) for value in volume.default_rgba),
        )

    def _apply_display_state(self, volume, state: VolumeDisplayState) -> None:
        guarded = self._synchronizing_display
        self._synchronizing_display = True
        try:
            volume.set_parameters(
                image_levels=state.image_levels,
                image_colors=state.image_colors,
                image_brightness_factor=state.image_brightness_factor,
                transparency_depth=state.transparency_depth * self._depth_scale(volume),
                default_rgba=state.default_rgba,
            )
        finally:
            self._synchronizing_display = guarded

    def _depth_scale(self, volume) -> float:
        """Factor giving ``volume`` the opacity depth of the whole image.

        ChimeraX scales an image's ``transparency_depth`` by its own smallest
        box extent, so a small detail window would otherwise be more
        transparent than the coarse context around it.
        """
        if self.slice_axis is not None or volume is self.parent:
            return 1.0
        data = getattr(volume, "data", None)
        if data is None or not hasattr(data, "size"):
            return 1.0
        extent = min((size - 1) * step for size, step in zip(data.size, data.step, strict=True))
        full = self._full_min_extent()
        if extent <= 0 or full <= 0:
            return 1.0
        return full / extent

    def _full_min_extent(self) -> float:
        cached = getattr(self, "_full_min_extent_value", None)
        if cached is None:
            dataset = self.metadata.multiscales.datasets[0]
            step, _origin = spatial_transform_angstrom(self.metadata.multiscales, dataset)
            shape = self.source.pyramid.levels[0].shape
            cached = min((shape[axis] - 1) * step[index] for index, axis in enumerate(self.displayed_axes))
            self._full_min_extent_value = cached
        return cached

    def projection_mode(self) -> str:
        """The image projection mode for every level: the one the whole image gets.

        ChimeraX's "auto" mode depends on a volume's box shape, so a flat
        coarse context and a cubic detail window would render with different
        blending (2-D planes versus 3-D) and visibly different brightness.
        """
        proxy = self.parent
        rendering = getattr(proxy, "rendering_options", None)
        if rendering is not None and rendering.projection_mode != "auto":
            return rendering.projection_mode
        dataset = self.metadata.multiscales.datasets[0]
        step, _origin = spatial_transform_angstrom(self.metadata.multiscales, dataset)
        shape = self.source.pyramid.levels[0].shape
        sizes = [shape[axis] * step[index] for index, axis in enumerate(self.displayed_axes)]
        sizes_xyz = list(reversed(sizes))
        smallest, middle = sorted(sizes_xyz)[:2]
        if smallest > 0 and 4 * smallest <= middle:
            # ChimeraX's own "auto" rule for slab-shaped images.
            return ("2d-x", "2d-y", "2d-z")[sizes_xyz.index(smallest)]
        return "3d"

    def sync_projection_mode(self, volume=None) -> None:
        if self.slice_axis is not None:
            return
        mode = self.projection_mode()
        for other in [volume] if volume is not None else self._level_volumes():
            rendering = getattr(other, "rendering_options", None)
            if rendering is None or rendering.projection_mode == mode:
                continue
            guarded = self._synchronizing_display
            self._synchronizing_display = True
            try:
                other.set_parameters(projection_mode=mode)
            finally:
                self._synchronizing_display = guarded


# Channel colours when OMERO metadata does not tell channels apart.
CHANNEL_PALETTE = (
    (0.0, 1.0, 0.0, 1.0),
    (1.0, 0.0, 1.0, 1.0),
    (0.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 1.0),
    (1.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 1.0, 1.0),
)


def palette_channel_rgba(omero, channel_count: int, channel_index: int) -> tuple[float, ...] | None:
    """A distinct default colour for a channel, or None to keep its OMERO colour.

    Writers often give every channel the same colour (white, say), which
    blends several channels into one grey image; such channels, and those
    without OMERO colours, take colours from ``CHANNEL_PALETTE``.
    """
    if channel_count < 2:
        return None
    channels = getattr(omero, "channels", None) or ()
    colors = {str(getattr(channel, "color", "") or "").lower().lstrip("#") for channel in channels[:channel_count]}
    if len(channels) >= channel_count and len(colors) == channel_count:
        return None
    return CHANNEL_PALETTE[channel_index % len(CHANNEL_PALETTE)]


def usable_display_window(display_window, dtype, value_range=None) -> bool:
    """Whether an OMERO channel window can set a streamed image's levels.

    Writers often store a placeholder window (0 to 1 for 16-bit data, say);
    used as levels it turns every sample white. Windows that miss the loaded
    values, or a 0-1 window for integer data, are ignored.
    """
    if display_window is None or not display_window.end > display_window.start:
        return False
    if np.issubdtype(np.dtype(dtype), np.integer) and display_window.end <= 1:
        return False
    return value_range is None or (display_window.end > value_range[0] and display_window.start < value_range[1])


def _initial_image_levels(array: np.ndarray):
    """ChimeraX's default image levels (``Volume.initial_image_levels``) over nonzero samples.

    Brightness ramps from 0 at the 10th percentile to 0.8 at the 99th and 1 at
    the maximum. Returns ``None`` when nothing is loaded yet.
    """
    values = np.asarray(array)
    values = values[values != 0]
    if values.size == 0:
        return None
    if values.size > 1_000_000:
        values = values[:: values.size // 1_000_000]
    low, mid = (float(value) for value in np.quantile(values, (0.10, 0.99)))
    high = float(values.max())
    if not high > low:
        return [(low, 1.0), (low + 1.0, 1.0)]
    return [(low, 0.0), (max(mid, low), 0.8), (high, 1.0)]


def _block_fetch_bytes(block, chunks, extent, chunk_scale: int) -> int:
    """Bytes of the whole chunks a block touches (``chunk_scale``: hidden-axis chunk extent times item size)."""
    return chunk_scale * math.prod(
        min(math.ceil(size / chunk) * chunk, math.ceil(full / chunk) * chunk)
        for size, chunk, full in zip(block, chunks, extent, strict=True)
    )


def level_block_shapes(
    pyramid,
    displayed_axes: tuple[int, ...],
    block_shape: tuple[int, ...],
    *,
    max_fetch_bytes: int = MAX_BLOCK_FETCH_BYTES,
) -> tuple[tuple[int, ...] | None, ...] | None:
    """Per-level block shapes that keep each block's chunk reads small.

    A block needs every chunk it touches in full. Where a level's chunks are
    thin (one plane per chunk, say), a default block spans many whole chunks
    and waits on hundreds of megabytes before it can be shown. Shrink such
    blocks along the axis spanning the most chunks, then let them grow
    within a chunk (free: those bytes are read anyway) back towards the
    default block volume. Levels whose default blocks are fine get ``None``.
    """
    shapes = []
    for level in pyramid.levels:
        chunks, shape = level.chunks, level.shape
        hidden_axes = [axis for axis in range(len(shape)) if axis not in displayed_axes]
        hidden = math.prod(int(chunks[axis]) for axis in hidden_axes)
        native = [int(chunks[axis]) for axis in displayed_axes]
        extent = [int(shape[axis]) for axis in displayed_axes]
        itemsize = np.dtype(level.dtype).itemsize

        def fetch(block, hidden=hidden, itemsize=itemsize, native=native, extent=extent):
            return _block_fetch_bytes(block, native, extent, hidden * itemsize)

        default = [min(size, full) for size, full in zip(block_shape, extent, strict=True)]
        block = list(default)
        while fetch(block) > max_fetch_bytes:
            spans = [math.ceil(size / chunk) for size, chunk in zip(block, native, strict=True)]
            axis = max(range(len(block)), key=lambda index: spans[index])
            if spans[axis] <= 1:
                break  # Every axis already sits within one chunk.
            block[axis] = max(native[axis], block[axis] // 2)
        if block != default:
            target = math.prod(default)
            while math.prod(block) < target:
                grow = [
                    index
                    for index in range(len(block))
                    if block[index] * 2 <= min(native[index], extent[index], 4 * block_shape[index])
                ]
                if not grow:
                    break
                axis = min(grow, key=lambda index: block[index] / native[index])
                block[axis] *= 2
        shapes.append(None if block == default else tuple(block))
    return tuple(shapes) if any(shape is not None for shape in shapes) else None


def _chunk_selections(selection: tuple[slice, ...], chunks: tuple[int, ...]):
    """Split a box selection into pieces aligned to the array's chunks."""
    ranges = []
    for part, chunk in zip(selection, chunks, strict=True):
        edges = [part.start, *range((part.start // chunk + 1) * chunk, part.stop, chunk), part.stop]
        ranges.append([slice(low, high) for low, high in zip(edges[:-1], edges[1:], strict=True)])
    yield from itertools.product(*ranges)


class ThroughputMeter:
    """Bytes per second the streams deliver while loading, over recent loading time.

    Samples from parallel streams (one per channel) overlap in time; their
    union counts as loading time, so the rate is the combined one.
    """

    def __init__(self, window_s: float = THROUGHPUT_WINDOW_S, min_busy_s: float = THROUGHPUT_MIN_BUSY_S) -> None:
        self.window_s = window_s
        self.min_busy_s = min_busy_s
        self._bytes = 0.0
        self._busy = 0.0
        self._last_end = None

    def record(self, nbytes: float, start: float, end: float) -> None:
        if nbytes < 0 or end <= start:
            return
        begin = start if self._last_end is None else max(start, self._last_end)
        self._busy += max(0.0, end - begin)
        self._last_end = end if self._last_end is None else max(self._last_end, end)
        self._bytes += nbytes
        if self._busy > self.window_s:
            # Forget older loading proportionally, keeping a sliding average.
            self._bytes *= self.window_s / self._busy
            self._busy = self.window_s

    def rate(self) -> float | None:
        """Bytes per second, or None until enough loading has been seen."""
        if self._busy < self.min_busy_s or self._bytes <= 0:
            return None
        return self._bytes / self._busy


def window_timepoint_bytes(levels, displayed_axes, paused_level: int, region, level: int) -> float:
    """Bytes of one timepoint and channel when ``region`` (at ``paused_level``) streams at ``level``."""
    shape, paused = levels[level].shape, levels[paused_level].shape
    full = float(np.prod([shape[axis] for axis in displayed_axes], dtype=np.float64))
    if region is None:
        voxels = full
    else:
        extent = float(np.prod([region.stop[axis] - region.start[axis] for axis in displayed_axes], dtype=np.float64))
        scale = float(np.prod([shape[axis] / paused[axis] for axis in displayed_axes], dtype=np.float64))
        voxels = min(extent * scale, full)
    return voxels * np.dtype(levels[level].dtype).itemsize


def playback_level(
    timepoint_bytes,
    rate: float | None,
    first: int,
    coarsest: int,
    step_s: float = PLAYBACK_STEP_S,
) -> int:
    """Finest level, from ``first``, whose timepoint loads within ``step_s`` at ``rate``.

    ``timepoint_bytes(level)`` is the cost of one timepoint at that level,
    asked finest first and only as far as needed; the coarsest level is the
    answer when none keeps up or the rate is unknown.
    """
    if rate is None or rate <= 0:
        return coarsest
    for level in range(first, coarsest):
        if timepoint_bytes(level) <= rate * step_s:
            return level
    return coarsest


def tiles_bytes(tiles, level: int, displayed_axes, itemsize: int) -> float:
    """Bytes of the ``tiles`` at ``level``."""
    voxels = sum(
        math.prod(tile.region.stop[axis] - tile.region.start[axis] for axis in displayed_axes)
        for tile in tiles
        if tile.key.level == level
    )
    return float(voxels * itemsize)


def level_lod_bias(levels, view, level: int) -> float:
    """A planner LOD bias that selects ``level`` for ``view``.

    The planner picks the coarsest level whose voxel footprint is within the
    bias, so a value between this level's and the next coarser one's
    footprints pins it (with margin for the camera moving).
    """
    if level >= len(levels) - 1 or view is None or _voxel_footprint_px is None:
        return PLAYBACK_LOD_BIAS
    fine = _voxel_footprint_px(levels[level].voxel_to_world, levels[level].shape, view)
    coarse = _voxel_footprint_px(levels[level + 1].voxel_to_world, levels[level + 1].shape, view)
    if not (math.isfinite(fine) and math.isfinite(coarse)) or fine <= 0 or coarse <= fine:
        return PLAYBACK_LOD_BIAS
    return math.sqrt(fine * coarse)


def _grid_values_changed(grid: object, volume: object) -> None:
    """Tell ChimeraX a streamed grid's values were replaced in place.

    ChimeraX drops the image's own textures, but a multichannel blend keeps
    its combined texture, so refresh the blend too.
    """
    values_changed = getattr(grid, "values_changed", None)
    if values_changed is not None:
        values_changed()
    image = getattr(volume, "_image", None)
    blend = getattr(image, "_blend_image", None) if image is not None else None
    if blend is not None:
        blend.map_values_changed()


def _region_in_level(
    region: Region,
    source_to_world: np.ndarray,
    destination_to_world: np.ndarray,
) -> Region:
    """Return a conservative destination-level box for ``region``."""
    ndim = region.ndim
    destination_from_source = np.linalg.solve(destination_to_world, source_to_world)
    corners = np.asarray(
        [(*corner, 1.0) for corner in product(*zip(region.start, region.stop, strict=True))],
        dtype=np.float64,
    )
    mapped = (destination_from_source @ corners.T).T[:, :ndim]
    start = tuple(max(0, int(np.floor(value))) for value in mapped.min(axis=0))
    stop = tuple(max(0, int(np.ceil(value))) for value in mapped.max(axis=0))
    return Region(start, stop)


def _hidden_context(
    shape: tuple[int, ...],
    context: PreparedPublication,
    focus: PreparedPublication,
    displayed_axes: tuple[int, ...],
    flatten_axis: int | None,
) -> np.ndarray:
    """Coarse context samples to hide beneath loaded detail.

    ChimeraX interpolates a coarse sample out to its neighbours' centers, so
    hiding one clears that whole span. A sample is hidden only when loaded
    (nonzero) detail covers its span; hiding samples the detail only partly
    covers leaves empty seams between levels.
    """
    context_from_focus = np.linalg.solve(context.transform, focus.transform)
    hidden = _hidden_context_separable(shape, context, focus, displayed_axes, context_from_focus, flatten_axis)
    if hidden is not None:
        return hidden
    # Rotated or flipped level transforms: hide samples holding any loaded
    # detail sample, then keep a one-sample rim to avoid seams.
    keep = np.ones(shape, dtype=bool)
    _mask_occupied_context(keep, context, focus, displayed_axes, flatten_axis=flatten_axis)
    return _erode_hidden_context(
        ~keep,
        [index for index, axis in enumerate(displayed_axes) if axis != flatten_axis],
    )


def _hidden_context_separable(
    shape: tuple[int, ...],
    context: PreparedPublication,
    focus: PreparedPublication,
    displayed_axes: tuple[int, ...],
    context_from_focus: np.ndarray,
    flatten_axis: int | None,
) -> np.ndarray | None:
    """``_hidden_context`` for axis-aligned level transforms, one axis at a time.

    Along each axis, coarse sample ``c`` (cell ``[c, c + 1]`` in context
    coordinates) is drawn over ``[c - 0.5, c + 1.5]``, clipped to the
    context's first and last centers. Detail is drawn between its own sample
    centers, so hiding ``c`` needs loaded detail centers at or beyond both
    ends and none missing between them. The per-axis tests combine into a box
    test by applying them axis after axis. Returns None for other transforms.
    """
    ndim = focus.region.ndim
    data = focus.array
    if data.ndim != len(displayed_axes):
        return None
    displayed = list(displayed_axes)
    for axis in displayed:
        others = [column for column in displayed if column != axis]
        if np.any(context_from_focus[axis, others] != 0) or context_from_focus[axis, axis] <= 0:
            return None
    base = np.asarray(focus.region.start, dtype=np.float64) + 0.5
    constant = base.copy()
    constant[displayed] = 0.0
    covered = data != 0
    tests = []
    for local_axis, axis in enumerate(displayed):
        count = shape[local_axis]
        fine = data.shape[local_axis]
        if axis == flatten_axis:
            # Both levels hold the one slice plane along this axis.
            tests.append((np.zeros(count, dtype=np.int64), np.zeros(count, dtype=np.int64), np.ones(count, bool)))
            continue
        offset = float(context_from_focus[axis, :ndim] @ constant + context_from_focus[axis, ndim])
        centers = context_from_focus[axis, axis] * (base[axis] + np.arange(fine, dtype=np.float64)) + offset
        centers -= context.region.start[axis]
        cells = np.arange(count, dtype=np.float64)
        lower = np.maximum(cells - 0.5, 0.5)
        upper = np.minimum(cells + 1.5, count - 0.5)
        first = np.searchsorted(centers, lower, side="right") - 1
        last = np.searchsorted(centers, upper, side="left")
        valid = (first >= 0) & (last < fine)
        tests.append((np.clip(first, 0, fine - 1), np.clip(last, 0, fine - 1), valid))
    # Only the samples beneath the detail can be hidden: a contiguous run per axis.
    spans = []
    for local_axis, (first, last, valid) in enumerate(tests):
        indices = np.flatnonzero(valid)
        if not len(indices):
            return np.zeros(shape, dtype=bool)
        span = slice(int(indices[0]), int(indices[-1]) + 1)
        spans.append(span)
        tests[local_axis] = (first[span], last[span], valid[span])
    # Shrink the most-reducing axes first.
    order = sorted(range(len(tests)), key=lambda local_axis: len(tests[local_axis][2]) / data.shape[local_axis])
    for local_axis in order:
        first, last, valid = tests[local_axis]
        mask_shape = [1] * covered.ndim
        mask_shape[local_axis] = len(valid)
        reduced_shape = list(covered.shape)
        reduced_shape[local_axis] = len(valid)
        if covered.all():
            covered = np.broadcast_to(valid.reshape(mask_shape), reduced_shape).copy()
            continue
        # AND over runs between window ends, then over each window's few runs.
        breaks = np.unique(np.concatenate((first, last + 1)))
        breaks = breaks[breaks < covered.shape[local_axis]]
        runs = np.logical_and.reduceat(covered, breaks, axis=local_axis)
        run_first = np.searchsorted(breaks, first)
        run_stop = np.searchsorted(breaks, last + 1)
        result = np.take(runs, run_first, axis=local_axis)
        for step in range(1, int((run_stop - run_first).max())):
            result &= np.take(runs, np.minimum(run_first + step, run_stop - 1), axis=local_axis)
        covered = result & valid.reshape(mask_shape)
    hidden = np.zeros(shape, dtype=bool)
    hidden[tuple(spans)] = covered
    return hidden


def _erode_hidden_context(hidden: np.ndarray, axes) -> np.ndarray:
    """Shrink the hidden coarse samples by one along ``axes``.

    Keeps a one-sample rim beneath the detail edge so the context fades out
    under the detail instead of beside it. The array's edges are image edges.
    """
    eroded = hidden.copy()
    for axis in axes:
        if hidden.shape[axis] < 3:
            continue
        lower = [slice(None)] * hidden.ndim
        upper = [slice(None)] * hidden.ndim
        inner = [slice(None)] * hidden.ndim
        lower[axis], upper[axis], inner[axis] = slice(None, -2), slice(2, None), slice(1, -1)
        current = eroded.copy()
        eroded[tuple(inner)] &= current[tuple(lower)] & current[tuple(upper)]
    return eroded


def _mask_occupied_context(
    masked: np.ndarray,
    context: PreparedPublication,
    focus: PreparedPublication,
    displayed_axes: tuple[int, ...],
    *,
    flatten_axis: int | None = None,
) -> None:
    """Mask coarse samples covered by nonzero fine focus samples.

    ``flatten_axis`` names a slice axis along which both arrays hold one
    plane; samples are matched in-plane regardless of the planes' depths.
    """
    context_from_focus = np.linalg.solve(context.transform, focus.transform)
    ndim = focus.region.ndim
    base = np.asarray(focus.region.start, dtype=np.float64) + 0.5
    data = focus.array
    for leading in range(data.shape[0]):
        occupied = np.argwhere(data[leading] != 0)
        if not len(occupied):
            continue
        local = np.column_stack(
            (np.full(len(occupied), leading, dtype=np.int64), occupied),
        )
        points = np.broadcast_to(base, (len(local), ndim)).copy()
        for local_axis, data_axis in enumerate(displayed_axes):
            points[:, data_axis] += local[:, local_axis]
        homogeneous = np.column_stack((points, np.ones(len(points))))
        mapped = (context_from_focus @ homogeneous.T).T[:, :ndim]
        indices = np.floor(mapped).astype(np.int64)
        if flatten_axis is not None:
            indices[:, flatten_axis] = context.region.start[flatten_axis]
        context_indices = np.column_stack(
            [indices[:, axis] - context.region.start[axis] for axis in displayed_axes],
        )
        valid = np.ones(len(context_indices), dtype=bool)
        for axis, size in enumerate(masked.shape):
            valid &= (context_indices[:, axis] >= 0) & (context_indices[:, axis] < size)
        if np.any(valid):
            masked[tuple(context_indices[valid].T)] = 0


class LodstoneVolumeController:
    """Translate the active ChimeraX camera into Lodstone view snapshots."""

    _index_changed = False

    def __init__(
        self,
        owner,
        source,
        target,
        index,
        displayed_axes,
        dispatcher,
    ) -> None:
        self.owner = owner
        self.session = owner.session
        self.source = source
        self.target = target
        self.index = tuple(index)
        self.displayed_axes = tuple(displayed_axes)
        self.dispatcher = dispatcher
        self._signature = None
        self._target_level = None
        self._active_coverage = None
        self._index_changed = False
        self._pending_view = None
        self._debounce_timer = None
        self._request_epoch = 0
        self._planning_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="lodstone-plan",
        )
        self.stream = Stream(
            source,
            target,
            planner=Planner(
                progressive=True,
                max_intermediate_levels=0,
                max_initial_voxel_footprint=MAX_INITIAL_VOXEL_FOOTPRINT,
            ),
            dispatch=dispatcher,
            workers=8,
            cpu_cache=max(2 * target.gpu_budget, 256 * 1024**2),
            inflight=min(target.gpu_budget, 128 * 1024**2),
            batch_size=8,
            runtime=owner.runtime,
        )
        # User-facing progress: "starting" until the first plan is submitted,
        # then "planning", "loading", "complete", "failed" or "out of view".
        self.phase = "starting"
        self.planned_level = None
        self.last_status = None
        self.last_view = None
        self._last_plan = None
        # Download-rate bookkeeping: (generation, time, bytes) of the last sample.
        self._meter_mark = None
        self._disconnect_status = self.stream.on_status_changed(self._status_changed)
        self._handler = self.session.triggers.add_handler("graphics update", self._graphics_update)

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        report = getattr(self.owner, "report_stream_status", None)
        if report is not None:
            report()

    def _graphics_update(self, *_args) -> None:
        # The open command constructs the model before adding it to the
        # session and fitting the camera to its bounds. Planning against that
        # transient camera can request an unnecessarily fine full volume and
        # delay creation of the main window.
        if self.owner.id is None:
            return
        view, signature = self._view()
        if self._signature is not None and np.allclose(signature, self._signature, rtol=1e-7, atol=1e-7):
            return
        self._signature = signature
        if self.target.slice_axis is not None and view.eye is not None:
            position = self.target.displayed_axes.index(self.target.slice_axis)
            self.target.set_slice_facing(1 if view.eye[position] >= self.target._slice_depth() else -1)
        # Lodstone's planner searches every block of a level for visible
        # tiles, so planning a view that cannot see the data walks the whole
        # pyramid (over a minute for a 14-level, terabyte-scale image). This
        # also covers the transient camera ChimeraX uses before the open
        # command fits the view to the new model.
        if not _pyramid_in_view(self.source.pyramid, view):
            if self._target_level is not None:
                self._set_phase("out of view")
            return
        self._request_epoch += 1
        self.target.invalidate_request(self._request_epoch)
        if self._target_level is None:
            self._submit_view(view, reason="initial")
            return
        if self._index_changed:
            # An explicit plane or index change, not camera motion: plan now.
            self._index_changed = False
            self._pending_view = None
            if self._debounce_timer is not None:
                self._debounce_timer.stop()
                self._debounce_timer = None
            self._submit_view(view, reason="index")
            return

        self._pending_view = view
        timer = self._debounce_timer
        if timer is not None:
            timer.stop()
        ui = getattr(self.session, "ui", None)
        if ui is None or not ui.is_gui:
            self._submit_pending_view()
        else:
            self._debounce_timer = ui.timer(CAMERA_DEBOUNCE_MS, self._submit_pending_view)

    def _submit_pending_view(self) -> None:
        view = self._pending_view
        self._pending_view = None
        self._debounce_timer = None
        if view is not None and not self.owner.deleted:
            self._submit_view(view, reason="settled")

    def _submit_view(self, view: View, *, reason: str) -> None:
        self._request_epoch += 1
        request_epoch = self._request_epoch
        previous_target_level = self._target_level
        self._set_phase("planning")

        def calculate():
            # The planning thread runs one plan at a time. Skip views that a
            # newer camera position has superseded while they were queued.
            if request_epoch != self._request_epoch or self.owner.deleted:
                return None
            started = perf_counter()
            plan = self._plan_view(view, previous_target_level)
            self.target._record_timing(
                "stream.plan",
                started,
                0,
                request_epoch,
                plan.target_level,
                self.target._plan_shape(plan),
                reason,
                "cpu",
            )
            return plan

        future = self._planning_executor.submit(calculate)

        def planned(done) -> None:
            try:
                plan = done.result()
            except Exception as error:  # noqa: BLE001
                self.dispatcher(
                    lambda error=error: self.session.logger.warning(
                        f"Lodstone {self.target.name} planning failed: {error}",  # noqa: G004
                    ),
                )
                return
            if plan is None:
                return

            def submit() -> None:
                self._submit_planned(view, plan, request_epoch, reason)

            self.dispatcher(submit)

        future.add_done_callback(planned)

    def _plan_view(self, view: View, previous_target_level: int | None):
        plan = self.stream.plan(
            view,
            previous_target_level=previous_target_level,
            lod_hysteresis=LOD_HYSTERESIS,
        )
        context = self.source.pyramid.levels[-1]
        context_shape = tuple(context.shape[axis] for axis in self.displayed_axes)
        max_extent = self.target.layout(view, self.source.pyramid).max_axis_extent
        if all(size <= max_extent for size in context_shape):
            overview = self.stream.planner.plan_overview(
                self.source.pyramid,
                view,
                memory_limit=self.target.context_budget,
                available=self.stream.available,
            )
            if overview.desired:
                plan = merge_plans(plan, overview)
        return plan

    def _submit_planned(self, view, plan, request_epoch: int, reason: str) -> None:
        if request_epoch != self._request_epoch or self.owner.deleted:
            return
        if not plan.desired:
            self._set_phase("out of view")
            return
        if plan.coverage == self._active_coverage:
            # Same coverage as the running or finished stream: nothing new to load.
            self._set_phase(self._phase_from_status())
            return
        self.target.register_plan(plan, request_epoch, reason)
        self._target_level = plan.target_level
        self.planned_level = plan.target_level
        self.last_status = None
        self.last_view = view
        self._last_plan = plan
        self._meter_mark = (None, perf_counter(), 0)
        self.stream.submit(view, plan)
        self._active_coverage = plan.coverage
        self._set_phase("loading")

    def _phase_from_status(self) -> str:
        status = self.last_status
        if status is None:
            return "loading" if self._active_coverage is not None else "starting"
        return {"complete": "complete", "failed": "failed"}.get(status.state, "loading")

    def _status_changed(self, status) -> None:
        self.last_status = status
        self._measure(status)
        if status.state == "failed":
            self.session.logger.warning(
                f"Lodstone {self.target.name} failed: {status.error}",  # noqa: G004
            )
            self._set_phase("failed")
        elif status.state == "complete":
            mib = status.bytes_read / 1024**2
            active = None if self.target.current_window is None else self.target.current_window.level
            label = getattr(self.owner, "level_label", lambda level: f"L{level}")
            self.session.logger.info(
                f"Streaming {self.target.name}: showing {label(active)} "  # noqa: G004
                f"({status.resident} blocks, {mib:.1f} MiB read)",
            )
            self._set_phase("complete")
        elif status.state == "loading":
            self._set_phase("loading")

    def _view(self):
        main_view = self.session.main_view
        camera = main_view.camera
        window_size = tuple(int(value) for value in main_view.window_size)
        near_far = main_view.near_far_distances(camera, 0)
        projection = np.asarray(camera.projection_matrix(near_far, 0, window_size), dtype=np.float64)
        scene_to_camera = np.asarray(camera.position.inverse().opengl_matrix(), dtype=np.float64).T
        clip_from_scene = projection.T @ scene_to_camera

        # Lodstone coordinates are ordered like displayed OME axes (normally
        # Z,Y,X), whereas ChimeraX scene coordinates are X,Y,Z. A slice view
        # displays two of the target's spatial axes; its third Lodstone
        # coordinate is zero, which maps to the plane's depth.
        spatial = self.target.displayed_axes
        xyz_from_local = np.eye(4, dtype=np.float64)
        xyz_from_local[:3, :3] = 0
        for local_axis, data_axis in enumerate(self.displayed_axes):
            xyz_axis = len(spatial) - 1 - spatial.index(data_axis)
            xyz_from_local[xyz_axis, local_axis] = 1
        for xyz_axis, data_axis in enumerate(reversed(spatial)):
            if data_axis not in self.displayed_axes:
                xyz_from_local[xyz_axis, 3] = self._plane_world_position(data_axis)

        scene_from_xyz = _homogeneous_place(self.owner.scene_position)
        world_to_clip = clip_from_scene @ scene_from_xyz @ xyz_from_local

        eye_scene = np.asarray(camera.position.origin(), dtype=np.float64)
        eye_xyz = np.linalg.solve(scene_from_xyz, np.append(eye_scene, 1.0))[:3]
        eye_local = tuple(reversed(eye_xyz))
        view = View(
            displayed_axes=self.displayed_axes,
            index=self.index,
            viewport=window_size,
            world_to_clip=world_to_clip,
            eye=eye_local,
        )
        # ChimeraX recomputes near/far clipping distances as streamed child
        # volumes are shown. Those values affect world_to_clip but are not a
        # user view change; including them here caused an endless sequence of
        # canceled generations. Track camera/model transforms and projection
        # intrinsics instead.
        intrinsics = [
            float(getattr(camera, name)) for name in ("field_of_view", "field_width") if hasattr(camera, name)
        ]
        signature = np.concatenate(
            [
                np.asarray(camera.position.matrix, dtype=np.float64).ravel(),
                np.asarray(self.owner.scene_position.matrix, dtype=np.float64).ravel(),
                np.asarray(window_size, dtype=np.float64),
                np.asarray(intrinsics, dtype=np.float64),
            ],
        )
        return view, signature

    def _plane_world_position(self, data_axis: int) -> float:
        """World coordinate of the finest-level voxel center at the hidden index."""
        finest = self.source.pyramid.levels[0]
        point = np.array([0.0 if value is None else float(value) for value in self.index] + [1.0])
        return float((np.asarray(finest.voxel_to_world, dtype=np.float64) @ point)[data_axis])

    def timepoint_bytes(self, level: int) -> float | None:
        """Bytes of one timepoint of the current view at ``level``, block by block as planned.

        None if the view is unknown or no LOD bias selects that level for it.
        """
        view = self.last_view
        if view is None:
            return None
        pyramid = self.source.pyramid
        plan = self._last_plan
        if plan is None or level != plan.target_level:
            planner = Planner(lod_bias=level_lod_bias(pyramid.levels, view, level), progressive=False)
            try:
                plan = planner.plan(pyramid, view, self.target.layout(view, pyramid))
            except Exception:  # noqa: BLE001 - an estimate only
                return None
            if plan.target_level != level:
                return None
        itemsize = np.dtype(pyramid.levels[level].dtype).itemsize
        return tiles_bytes(plan.desired or plan.wanted, level, self.displayed_axes, itemsize)

    def _measure(self, status) -> None:
        """Report the bytes read since the last status, and over what time, to the owner."""
        mark = self._meter_mark
        if mark is None or status.state not in {"loading", "complete"}:
            return
        generation, start, nbytes = mark
        if generation is not None and generation != status.generation:
            return  # A status of an earlier plan.
        now = perf_counter()
        record = getattr(self.owner, "record_throughput", None)
        if record is not None:
            record(status.bytes_read - nbytes, start, now)
        self._meter_mark = None if status.state == "complete" else (status.generation, now, status.bytes_read)

    def request_replan(self) -> None:
        """Plan again on the next frame, for example after changing the planner's LOD bias."""
        self._signature = None
        self._active_coverage = None
        self._index_changed = True

    def set_index(self, index) -> None:
        """Select other hidden-axis positions, such as a new slice plane."""
        index = tuple(index)
        if index == self.index:
            return
        self.index = index
        # Force a new plan on the next frame even though the camera is still.
        self._signature = None
        self._active_coverage = None
        self._index_changed = True

    def close(self) -> None:
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
            self._debounce_timer = None
        if self._handler is not None:
            self._handler.remove()
            self._handler = None
        self._disconnect_status()
        self.stream.close()
        self._planning_executor.shutdown(wait=False, cancel_futures=True)


def _streamed_series_slider(slider_class, model):
    """ChimeraX's Map Series slider, waiting for each streamed timepoint during playback."""

    class StreamedSeriesSlider(slider_class):
        def play(self):
            model.set_playing(True)
            super().play()

        def stop(self):
            super().stop()
            model.set_playing(False)

        def next_value_cb(self, *args):
            if model.time_loading():
                # Keep frames coming so this check runs again.
                self.session.main_view.redraw_needed = True
                return
            super().next_value_cb(*args)

    return StreamedSeriesSlider(model.session, series=model.time_series)


class StreamedTimeSeries:
    """One channel of a streamed time series, as ChimeraX's Map Series slider sees it.

    The slider and its player call ``show_time``; every timepoint is the same
    proxy volume, and showing one streams it.
    """

    def __init__(self, model, proxy) -> None:
        self.model = model
        self.proxy = proxy
        self.name = proxy.name
        self.shown_times = {model.time_index}
        self.last_shown_time = model.time_index

    @property
    def maps(self):
        return [self.proxy] * self.model.time_count

    def number_of_times(self) -> int:
        return self.model.time_count

    def grid_size(self):
        return self.proxy.data.size

    def is_volume_closed(self, _time) -> bool:
        return self.proxy.deleted

    def show_time(self, time, only=True) -> None:
        self.model.set_time(time)

    def unshow_time(self, time, cache_rendering=True) -> None:
        return None

    def time_shown(self, time) -> bool:
        return time == self.model.time_index and self.proxy.shown()

    def volume_model(self, _time):
        return self.proxy

    def copy_display_parameters(self, t1, t2, normalize_thresholds=False) -> None:
        return None


class LodstoneZarrModel(Model):
    """Camera-driven progressive OME-Zarr model backed by Lodstone."""

    _proxy_was_orthoplanes: dict | None = None

    def __init__(
        self,
        name: str,
        session,
        group,
        *,
        gpu_budget: int = DEFAULT_GPU_BUDGET,
        time_index: int | None = None,
        plane: str | None = None,
        plane_index: int | None = None,
    ) -> None:
        super().__init__(name, session)
        self.dispatcher = None
        self.runtime = None
        self.controllers = []
        self._status_message = None
        self._status_time = 0.0
        self.group = group
        self.ome_zarr_metadata = metadata = parse_ome_zarr_metadata(group)
        self.source = source_from_group(
            group,
            metadata,
            context_limits=(DEFAULT_MAX_FOCUS_DIMENSION, min(gpu_budget, DEFAULT_SNAPSHOT_BUDGET)),
        )
        multiscales = metadata.multiscales
        displayed_axes = multiscales.spatial_indices
        axes_types = [axis.type for axis in multiscales.axes]
        time_axis = axes_types.index("time") if "time" in axes_types else None
        channel_axis = axes_types.index("channel") if "channel" in axes_types else None
        finest_shape = self.source.pyramid.levels[0].shape
        time_count = finest_shape[time_axis] if time_axis is not None else 1
        channel_count = finest_shape[channel_axis] if channel_axis is not None else 1
        selected_time = 0 if time_index is None else time_index
        if not 0 <= selected_time < time_count:
            raise OMEZarrFormatError(
                f"time {selected_time} is outside the available range 0-{time_count - 1}.",
            )

        self.slice_axis = None
        self.slice_index = None
        stream_axes = displayed_axes
        if plane is None and plane_index is not None:
            raise OMEZarrFormatError("planeIndex requires the plane option, for example 'plane z'.")
        if plane is not None:
            names = [axis.name.lower() for axis in multiscales.axes]
            if plane.lower() not in names or names.index(plane.lower()) not in displayed_axes:
                spatial_names = ", ".join(names[axis] for axis in displayed_axes)
                raise OMEZarrFormatError(f"plane must name a spatial axis ({spatial_names}), not '{plane}'.")
            if len(displayed_axes) != 3:
                raise OMEZarrFormatError("the plane option needs a 3-D image.")
            self.slice_axis = names.index(plane.lower())
            size = finest_shape[self.slice_axis]
            self.slice_index = size // 2 if plane_index is None else plane_index
            if not 0 <= self.slice_index < size:
                raise OMEZarrFormatError(
                    f"planeIndex {self.slice_index} is outside the available range 0-{size - 1}.",
                )
            stream_axes = tuple(axis for axis in displayed_axes if axis != self.slice_axis)

        self.dispatcher = ChimeraXDispatcher(session)
        self.runtime = Runtime(compute_workers=2)
        self.proxies = []
        self._syncing_region = False
        self._proxy_was_orthoplanes = {}
        self._gpu_budget = gpu_budget
        self._time_axis, self._channel_axis = time_axis, channel_axis
        # Current timepoint; the Map Series slider and 'omezarr time' change it.
        self.time_index = selected_time
        self.time_count = time_count
        self.time_series = []
        self._time_slider = None
        self._playing = False
        self._time_changed_at = 0.0
        self._readahead = None
        self._paused_lod_bias: dict[int, float] = {}
        self._throughput = ThroughputMeter()
        # Level streamed while playing, and slow-step bookkeeping.
        self._playback_level = None
        self._slow_steps = 0
        self._step_noted = None
        self._read_ahead_keys = set()
        self._channel_count = channel_count
        # Streamed slice planes, data axis -> finest-level index. One stream
        # per axis (each with a controller per channel); orthoplanes stream
        # up to three. ``slice_axis`` names the primary plane.
        self.planes = {} if self.slice_axis is None else {self.slice_axis: self.slice_index}
        self.streams = {}
        if session_has_gui(session):
            for channel_index in range(channel_count):
                self._create_proxy(name, channel_index, selected_time)
            if time_count > 1:
                self.time_series = [StreamedTimeSeries(self, proxy) for proxy in self.proxies]
        if self.slice_axis is None:
            self.streams[None] = self._create_stream(None, None, stream_axes)
        else:
            self.streams[self.slice_axis] = self._create_stream(self.slice_axis, self.slice_index)
        self._update_controllers()
        if len(self.proxies) > 1:
            from chimerax.map.volume import MapChannels

            MapChannels(self.proxies)
        for proxy in self.proxies:
            proxy.add_volume_change_callback(self._proxy_changed)
        self._build_proxy_images()
        self.report_stream_status()

    def _build_proxy_images(self) -> None:
        """Create the proxies' image drawings now, before the model joins the session.

        Adding a model fires a graphics update; with two or more pending image
        volumes, ChimeraX's volume update manager re-enters itself while
        adding the first one's image model and raises KeyError for the next.
        The non-streaming opener avoids this the same way.
        """
        for proxy in self.proxies:
            if proxy.display:
                proxy.update_drawings()
        manager = getattr(self.session, "_volume_update_manager", None)
        if manager is not None:
            for proxy in self.proxies:
                manager._volumes_to_update.discard(proxy)
                manager._displayed_volumes_to_update.discard(proxy)

    def _create_stream(self, axis, index, stream_axes=None, display_states=None) -> list:
        """Controllers, one per channel, streaming the plane ``index`` along data ``axis``.

        ``axis`` ``None`` streams the whole 3-D image.
        """
        displayed_axes = self.ome_zarr_metadata.multiscales.spatial_indices
        if stream_axes is None:
            stream_axes = tuple(other for other in displayed_axes if other != axis)
        controllers = []
        for channel_index in range(self._channel_count):
            selection = [None] * len(self.ome_zarr_metadata.multiscales.axes)
            if self._time_axis is not None:
                selection[self._time_axis] = self.time_index
            if self._channel_axis is not None:
                selection[self._channel_axis] = channel_index
            if axis is not None:
                selection[axis] = index
            proxy = self.proxies[channel_index] if channel_index < len(self.proxies) else None
            target = ChimeraXVolumeTarget(
                self,
                self.source,
                self.ome_zarr_metadata,
                displayed_axes,
                name=self.name,
                channel_index=channel_index,
                time_index=self.time_index,
                gpu_budget=self._gpu_budget,
                slice_axis=axis,
                slice_index=index,
                parent=proxy,
            )
            state = None if display_states is None else display_states.get(channel_index)
            if state is not None:
                # Keep the contrast users set instead of re-deriving it.
                target._display_state = state
            controllers.append(
                LodstoneVolumeController(self, self.source, target, selection, stream_axes, self.dispatcher),
            )
        return controllers

    def _update_controllers(self) -> None:
        self.controllers = [controller for stream in self.streams.values() for controller in stream]

    def _sample_proxy(self, channel_index: int, ijk_origin, ijk_size, ijk_step):
        """Serve a proxy plane from the stream along that plane's axis."""
        spatial = self.ome_zarr_metadata.multiscales.spatial_indices
        chosen = None
        for axis in self.streams:
            if axis is None:
                continue
            xyz = len(spatial) - 1 - spatial.index(axis)
            if int(ijk_size[xyz]) == 1 and (chosen is None or int(ijk_origin[xyz]) == self.planes.get(axis)):
                chosen = axis
        if chosen is None:
            chosen = self.slice_axis if self.slice_axis in self.streams else next(iter(self.streams), None)
        if chosen is None:
            # A 3-D image draws only its streamed levels; the proxy stays empty.
            return None
        stream = self.streams.get(chosen)
        if not stream or channel_index >= len(stream):
            return None
        return stream[channel_index].target.sample_overview(ijk_origin, ijk_size, ijk_step)

    def _create_proxy(self, name: str, channel_index: int, time_index: int):
        """Build the volume users interact with; streamed levels draw as its children."""
        multiscales = self.ome_zarr_metadata.multiscales
        spatial = multiscales.spatial_indices
        finest = self.source.pyramid.levels[0]
        step, origin = spatial_transform_angstrom(multiscales, multiscales.datasets[0])
        size_xyz = tuple(int(finest.shape[axis]) for axis in reversed(spatial))
        if len(spatial) == 2:
            size_xyz, step, origin = (*size_xyz, 1), (*step[::-1], 1.0), (*origin[::-1], 0.0)
        else:
            step, origin = tuple(reversed(step)), tuple(reversed(origin))
        value_type = np.dtype(
            np.float32 if finest.dtype in (np.dtype(np.float16), np.dtype(np.uint64)) else finest.dtype,
        )

        def sample(ijk_origin, ijk_size, ijk_step):
            if not self.streams:
                return None
            return self._sample_proxy(channel_index, ijk_origin, ijk_size, ijk_step)

        grid = StreamedGridData(size_xyz, value_type=value_type, origin=origin, step=step, name=name, sample=sample)
        grid.channel = channel_index
        grid.time = time_index
        proxy = volume_from_grid_data(grid, self.session, style="image", open_model=False, show_dialog=False)
        axes_types = [axis.type for axis in multiscales.axes]
        _apply_omero_display(
            proxy,
            self.ome_zarr_metadata.omero,
            channel_index,
            0,
            "channel" in axes_types,
            False,
            name,
        )
        palette = palette_channel_rgba(self.ome_zarr_metadata.omero, self._channel_count, channel_index)
        if palette is not None:
            proxy.set_parameters(default_rgba=palette)
        if not proxy.image_levels:
            # Until streamed data sets real levels, keep the empty proxy's
            # zeros below the first level so it draws nothing; ChimeraX's
            # defaults from all-zero data draw an opaque box. Set before any
            # stream listens to the proxy, so it is not taken as a user choice.
            proxy.set_parameters(image_levels=list(PROXY_PLACEHOLDER_LEVELS))
        ijk_min, ijk_max = [0, 0, 0], [size - 1 for size in size_xyz]
        sample_step = max(1, -(-max(size_xyz[:2]) // PROXY_PLANE_SAMPLES))
        ijk_step = [sample_step, sample_step, sample_step]
        if self.slice_axis is not None:
            axis = len(spatial) - 1 - spatial.index(self.slice_axis)
            ijk_min[axis] = ijk_max[axis] = self.slice_index
            ijk_step[axis] = 1
        proxy.new_region(ijk_min, ijk_max, ijk_step, adjust_step=False, adjust_voxel_limit=False)
        self.add([proxy])
        self.proxies.append(proxy)
        return proxy

    def _xyz_axis(self, data_axis: int) -> int:
        spatial = self.ome_zarr_metadata.multiscales.spatial_indices
        return len(spatial) - 1 - spatial.index(data_axis)

    def _data_axis(self, xyz_axis: int) -> int:
        spatial = self.ome_zarr_metadata.multiscales.spatial_indices
        return spatial[len(spatial) - 1 - xyz_axis]

    def _proxy_planes(self, proxy) -> dict[int, int] | None:
        """The planes a proxy shows natively: orthoplanes or a one-plane region."""
        rendering = proxy.rendering_options
        if rendering.image_mode == "orthoplanes" and any(rendering.orthoplanes_shown):
            return {
                self._data_axis(xyz): int(position)
                for xyz, (shown, position) in enumerate(
                    zip(rendering.orthoplanes_shown, rendering.orthoplane_positions, strict=True),
                )
                if shown
            }
        ijk_min, ijk_max, _ijk_step = proxy.region
        flat = [xyz for xyz in range(3) if ijk_min[xyz] == ijk_max[xyz]]
        if len(flat) == 1:
            return {self._data_axis(flat[0]): int(ijk_min[flat[0]])}
        return None

    def _proxy_changed(self, proxy, change: str) -> None:
        """Translate native plane edits (Volume Viewer, move planes, orthoplanes) into streaming."""
        if self.slice_axis is None and change == "rendering options changed":
            # A projection mode chosen for the channel applies to all its levels.
            for controller in self.controllers:
                if controller.target.parent is proxy:
                    controller.target.sync_projection_mode()
        if self._syncing_region or self.slice_axis is None:
            return
        if change not in {"region changed", "rendering options changed", "display style changed"}:
            return
        if proxy.rendering_options.image_mode in UNSTREAMED_IMAGE_MODES:
            self._restore_proxy_mode(proxy)
            return
        planes = self._proxy_planes(proxy)
        if planes is None:
            if change == "region changed":
                self.session.logger.status(
                    f"{self.name}: streaming shows single planes or orthoplanes; use the plane slider to move them.",
                )
            return
        if self._proxy_was_orthoplanes is None:
            self._proxy_was_orthoplanes = {}
        self._proxy_was_orthoplanes[id(proxy)] = proxy.rendering_options.image_mode == "orthoplanes"
        self.set_planes(planes)

    def _restore_proxy_mode(self, proxy) -> None:
        """Undo a switch to an image mode streaming cannot show (tilted slab, box faces).

        Lodstone streams axis-aligned planes, so the proxy returns to the
        planes being streamed and the streamed levels stay as they are.
        """
        mode = proxy.rendering_options.image_mode
        self._syncing_region = True
        try:
            if len(self.planes) > 1 or (self._proxy_was_orthoplanes or {}).get(id(proxy), False):
                shown = [False, False, False]
                positions = list(proxy.rendering_options.orthoplane_positions)
                for axis, index in self.planes.items():
                    shown[self._xyz_axis(axis)] = True
                    positions[self._xyz_axis(axis)] = index
                proxy.set_parameters(
                    image_mode="orthoplanes",
                    orthoplanes_shown=tuple(shown),
                    orthoplane_positions=tuple(positions),
                )
            else:
                proxy.set_parameters(image_mode="full region")
                axis = self._xyz_axis(self.slice_axis)
                ijk_min, ijk_max, ijk_step = (list(values) for values in proxy.region)
                ijk_min[axis] = ijk_max[axis] = self.slice_index
                # The slab setup coarsened the step to fit a 3-D region.
                in_plane = max(size for xyz, size in enumerate(proxy.data.size) if xyz != axis)
                ijk_step = [max(1, -(-in_plane // PROXY_PLANE_SAMPLES))] * 3
                ijk_step[axis] = 1
                proxy.new_region(ijk_min, ijk_max, ijk_step, adjust_step=False, adjust_voxel_limit=False)
        finally:
            self._syncing_region = False
        self.session.logger.status(
            f"{self.name}: streamed images show single planes or orthoplanes; {mode} is not available.",
        )

    @property
    def plane_count(self) -> int | None:
        """Number of finest-level planes along the slice axis, if slicing."""
        if self.slice_axis is None:
            return None
        return int(self.source.pyramid.levels[0].shape[self.slice_axis])

    def set_plane(self, index: int) -> None:
        """Move the primary slice plane to another finest-level index and stream it."""
        if self.slice_axis is None:
            raise ValueError(f"{self.name} was not opened as a slice; open it with 'plane z'.")
        planes = dict(self.planes)
        planes[self.slice_axis] = index
        self.set_planes(planes)
        self._sync_proxies()

    def set_time(self, time_index: int) -> None:
        """Stream another timepoint; what is shown stays until the new data arrives."""
        if self._time_axis is None:
            raise ValueError(f"{self.name} has no time axis.")
        time_index = min(max(int(time_index), 0), self.time_count - 1)
        if time_index == self.time_index:
            return
        self.time_index = time_index
        self._time_changed_at = perf_counter()
        for controller in self.controllers:
            controller.target.set_time(time_index)
            selection = list(controller.index)
            selection[self._time_axis] = time_index
            controller.set_index(selection)
            # Loading until this timepoint's plan says otherwise.
            controller.phase = "planning"
        if self._playing:
            self._read_ahead()
        for series in self.time_series:
            series.last_shown_time = time_index
            series.shown_times = {time_index}
        self.report_stream_status()
        self.session.main_view.redraw_needed = True

    def added_to_session(self, session) -> None:
        super().added_to_session(session)
        if self.time_series and session_has_gui(session):
            from chimerax.map_series.slider import MapSeriesSlider

            # ChimeraX's own Map Series slider (play, step, record) drives the time.
            self._time_slider = _streamed_series_slider(MapSeriesSlider, self)
            self._time_slider.show()

    def time_loading(self) -> bool:
        """Whether the current timepoint is still loading (and not for too long).

        Playback waits for this so each timepoint is seen before the next.
        """
        elapsed = perf_counter() - self._time_changed_at
        if elapsed <= PLAYBACK_MAX_WAIT_S:
            for controller in self.controllers:
                if self._time_axis is not None and controller.index[self._time_axis] != self.time_index:
                    return True
                if controller.phase in {"starting", "planning", "loading"}:
                    return True
        if self._playing and self._step_noted != self.time_index:
            self._step_noted = self.time_index
            self._note_step(elapsed)
        return False

    def record_throughput(self, nbytes: float, start: float, end: float) -> None:
        """Count streamed bytes towards the download rate that picks the playback level.

        Only while paused: during playback the read-ahead has already fetched
        most chunks, which would overstate the rate.
        """
        if not self._playing:
            self._throughput.record(nbytes, start, end)

    def _choose_playback_level(self) -> int:
        """Finest level (no finer than any channel shows now) whose timepoint downloads in time."""
        levels = self.source.pyramid.levels
        coarsest = len(levels) - 1
        paused = [
            controller.planned_level if controller.planned_level is not None else coarsest
            for controller in self.controllers
        ]
        if not paused:
            return coarsest

        def cost(level: int) -> float:
            total = 0.0
            for controller, paused_level in zip(self.controllers, paused, strict=True):
                planned = controller.timepoint_bytes(max(level, paused_level))
                if planned is None:
                    window = controller.target._publication_window(paused_level)
                    region = None if window is None else window.region
                    planned = window_timepoint_bytes(
                        levels,
                        controller.displayed_axes,
                        paused_level,
                        region,
                        max(level, paused_level),
                    )
                total += planned
            return total

        return playback_level(cost, self._throughput.rate(), min(paused), coarsest)

    def _apply_playback_level(self) -> None:
        levels = self.source.pyramid.levels
        for controller in self.controllers:
            planner = controller.stream.planner
            paused_bias = self._paused_lod_bias.get(id(controller), planner.lod_bias)
            paused_level = controller.planned_level
            if paused_level is not None and self._playback_level <= paused_level:
                planner.lod_bias = paused_bias
            else:
                planner.lod_bias = max(paused_bias, level_lod_bias(levels, controller.last_view, self._playback_level))
            controller.request_replan()

    def _note_step(self, elapsed: float) -> None:
        """Step to a coarser playback level when timepoints keep loading too slowly."""
        self._slow_steps = self._slow_steps + 1 if elapsed > PLAYBACK_SLOW_STEP_S else 0
        coarsest = len(self.source.pyramid.levels) - 1
        if self._slow_steps < PLAYBACK_SLOW_STEPS or self._playback_level is None or self._playback_level >= coarsest:
            return
        self._slow_steps = 0
        self._playback_level += 1
        self._apply_playback_level()
        self._log_playback_level()

    def _log_playback_level(self) -> None:
        rate = self._throughput.rate()
        measured = "download rate not measured yet" if rate is None else f"{rate / 1024**2:.0f} MiB/s"
        self.session.logger.info(
            f"Streaming {self.name}: playing at L{self._playback_level} ({measured})",  # noqa: G004
        )

    def set_playing(self, playing: bool) -> None:
        """Trade detail for speed while a time series plays; refine once it stops."""
        playing = bool(playing)
        if playing == self._playing:
            return
        if playing:
            self._playback_level = self._choose_playback_level()
            self._slow_steps = 0
            self._step_noted = self.time_index
            for controller in self.controllers:
                self._paused_lod_bias[id(controller)] = controller.stream.planner.lod_bias
        self._playing = playing
        if playing:
            self._apply_playback_level()
            self._log_playback_level()
            self._read_ahead()
        else:
            for controller in self.controllers:
                controller.stream.planner.lod_bias = self._paused_lod_bias.pop(id(controller), 1.0)
                controller.request_replan()
            self._playback_level = None
            self._read_ahead_keys.clear()
        self.session.main_view.redraw_needed = True

    def _read_ahead(self) -> None:
        """Fetch the next timepoints' chunks into the store cache.

        Only the coarsest level and the playback level: those are what
        playback streams, and they were chosen to download in time.
        """
        if self._time_axis is None:
            return
        if self._readahead is None:
            self._readahead = ThreadPoolExecutor(max_workers=2, thread_name_prefix="omezarr-readahead")
        datasets = self.ome_zarr_metadata.multiscales.datasets
        upcoming = range(self.time_index + 1, min(self.time_count, self.time_index + 1 + READAHEAD_TIMEPOINTS))
        for time_index, controller in itertools.product(upcoming, self.controllers):
            target = controller.target
            levels = dict.fromkeys((target._context_level, self._playback_level))
            for level in levels:
                window = None if level is None else target._publication_window(level)
                if window is None:
                    continue
                start, stop = list(window.region.start), list(window.region.stop)
                start[self._time_axis], stop[self._time_axis] = time_index, time_index + 1
                key = (level, tuple(start), tuple(stop))
                if key in self._read_ahead_keys:
                    continue
                if len(self._read_ahead_keys) > 4096:
                    self._read_ahead_keys.clear()
                self._read_ahead_keys.add(key)
                selection = tuple(slice(low, high) for low, high in zip(start, stop, strict=True))
                self._readahead.submit(self._read_ahead_region, datasets[level].path, selection, time_index)

    def _read_ahead_region(self, path: str, selection, time_index: int) -> None:
        with contextlib.suppress(Exception):
            array = self.group[path]
            # Chunk by chunk, so stopping playback or passing the timepoint
            # frees the connection for the stream at once.
            for piece in _chunk_selections(selection, array.chunks):
                if self.deleted or not self._playing or time_index <= self.time_index:
                    return
                # Reading through the cached store keeps the encoded chunks for the stream.
                array[piece]

    def set_planes(self, planes: dict[int, int]) -> None:
        """Stream exactly ``planes`` (data axis -> finest index), reusing streams on unchanged axes."""
        if self.slice_axis is None or not planes:
            return
        finest = self.source.pyramid.levels[0].shape
        planes = {axis: min(max(int(index), 0), int(finest[axis]) - 1) for axis, index in planes.items()}
        if planes == self.planes:
            return
        display_states = {
            controller.target.channel_index: controller.target._display_state
            for controller in self.controllers
            if controller.target._display_state is not None
        }
        for axis in tuple(self.streams):
            if axis not in planes:
                for controller in self.streams.pop(axis):
                    controller.close()
                    controller.target.close()
        for axis, index in planes.items():
            stream = self.streams.get(axis)
            if stream is None:
                self.streams[axis] = self._create_stream(axis, index, display_states=display_states)
                continue
            for controller in stream:
                if controller.target.slice_index == index:
                    continue
                controller.target.slice_index = index
                controller.target.plane_changed()
                selection = list(controller.index)
                selection[axis] = index
                controller.set_index(selection)
        self.planes = planes
        if self.slice_axis not in planes:
            self.slice_axis = next(iter(planes))
        self.slice_index = planes[self.slice_axis]
        self._update_controllers()
        self.report_stream_status()
        self.session.main_view.redraw_needed = True

    def _sync_proxies(self) -> None:
        """Show the streamed planes in the proxies when a command moved them."""
        self._syncing_region = True
        try:
            for proxy in self.proxies:
                rendering = proxy.rendering_options
                if rendering.image_mode == "orthoplanes" and any(rendering.orthoplanes_shown):
                    positions = list(rendering.orthoplane_positions)
                    for axis, index in self.planes.items():
                        positions[self._xyz_axis(axis)] = index
                    if tuple(positions) != tuple(rendering.orthoplane_positions):
                        proxy.set_parameters(orthoplane_positions=tuple(positions))
                    continue
                axis = self._xyz_axis(self.slice_axis)
                ijk_min, ijk_max, ijk_step = (list(values) for values in proxy.region)
                if ijk_min[axis] != self.slice_index or ijk_max[axis] != self.slice_index:
                    ijk_min[axis] = ijk_max[axis] = self.slice_index
                    proxy.new_region(ijk_min, ijk_max, ijk_step, adjust_step=False, adjust_voxel_limit=False)
        finally:
            self._syncing_region = False

    @property
    def scales(self):
        return [dataset.path for dataset in self.ome_zarr_metadata.multiscales.datasets]

    @property
    def lodstone_timeline(self) -> tuple[TimingRecord, ...]:
        """Completed CPU and graphics boundaries in chronological order."""
        return tuple(
            sorted(
                (record for controller in self.controllers for record in controller.target.timeline),
                key=lambda record: record.completed_at,
            ),
        )

    @property
    def longest_graphics_callback(self) -> TimingRecord | None:
        """The slowest measured renderer-owned operation so far."""
        return max(
            (record for record in self.lodstone_timeline if record.thread == "graphics"),
            key=lambda record: record.duration_ms,
            default=None,
        )

    def level_label(self, level: int | None) -> str:
        """Name a pyramid level as users see it: dataset path and voxel size."""
        if level is None:
            return "no level"
        multiscales = self.ome_zarr_metadata.multiscales
        dataset = multiscales.datasets[level]
        step, _origin = spatial_transform_angstrom(multiscales, dataset)
        size = min(step)
        if size >= 10_000:
            voxel = f"{size / 10_000:.3g} µm"
        elif size >= 10:
            voxel = f"{size / 10:.3g} nm"
        else:
            voxel = f"{size:.3g} Å"
        return f"level {dataset.path} ({voxel} voxels)"

    @property
    def status_title(self) -> str:
        """Model name, plus the plane position for a slice."""
        title = self.name
        if getattr(self, "time_count", 1) > 1:
            title = f"{title} t={self.time_index}"
        if self.slice_axis is None:
            return title
        axes = self.ome_zarr_metadata.multiscales.axes
        planes = getattr(self, "planes", None) or {self.slice_axis: self.slice_index}
        positions = " ".join(f"{axes[axis].name}={index}" for axis, index in sorted(planes.items()))
        return f"{title} {positions}"

    def stream_status_message(self) -> str:
        """One status line covering every channel's stream."""
        name = self.status_title
        controllers = self.controllers
        phases = {controller.phase for controller in controllers}
        if "failed" in phases:
            return f"{name}: streaming failed, see the log"
        if not controllers or phases == {"starting"}:
            return f"{name}: fetching a coarse overview…"
        if "planning" in phases:
            return f"{name}: choosing the detail to load for this view…"
        loading = [controller for controller in controllers if controller.phase == "loading"]
        if loading:
            statuses = [controller.last_status for controller in loading if controller.last_status is not None]
            wanted = sum(status.wanted for status in statuses)
            # Status.resident counts every cached block, including ones kept from
            # the previous view; progress is the fraction of this view's blocks done.
            done = sum(round(status.progress * status.wanted) for status in statuses)
            mib = sum(status.bytes_read for status in statuses) / 1024**2
            levels = [controller.planned_level for controller in loading if controller.planned_level is not None]
            label = self.level_label(min(levels) if levels else None)
            if not wanted:
                return f"{name}: loading {label}…"
            return f"{name}: loading {label} — {done}/{wanted} blocks ({100 * done / wanted:.0f}%), {mib:.1f} MiB read"
        if phases == {"out of view"}:
            return f"{name}: not in view"
        shown = [
            controller.target.current_window.level
            for controller in controllers
            if controller.target.current_window is not None
        ]
        return f"{name}: showing {self.level_label(min(shown) if shown else None)}, loading complete"

    def report_stream_status(self) -> None:
        """Show streaming progress in the status line, at most a few times a second."""
        message = self.stream_status_message()
        now = perf_counter()
        if message == self._status_message:
            return
        busy = message.endswith("…") or " — " in message
        if busy and self._status_message is not None and now - self._status_time < 0.25:
            return
        self._status_message, self._status_time = message, now
        logger = getattr(self.session, "logger", None)
        if logger is not None:
            # Keep "in progress" messages up until replaced; let the final one fade.
            logger.status(message, blank_after=0 if busy else 15)

    def present_lodstone_level(self, level: int, target=None) -> None:
        """Show ``level`` once every channel of the presenting target's plane has it."""
        controllers = self.controllers
        if target is not None:
            axis = getattr(target, "slice_axis", None)
            controllers = [
                controller for controller in controllers if getattr(controller.target, "slice_axis", None) == axis
            ]
        candidates = []
        for controller in controllers:
            candidate = controller.target._back_resources.get(level)
            if candidate is None:
                return
            candidates.append((controller.target, candidate[0]))
        retired = []
        for target, _window in candidates:
            activate = getattr(target, "_activate_back_timed", None)
            old = target._activate_back(level) if activate is None else activate(level)
            if old is not None:
                retired.append((target, old))
        final_selection = all(
            getattr(target, "_planned_target_level", level) == level for target, _window in candidates
        )
        if final_selection:
            for target, _window in candidates:
                hide = getattr(target, "_hide_other_focus_levels", None)
                if hide is not None:
                    hide(level)

        # Every new channel is selected before any old front is destroyed.
        # ChimeraX has no public texture-upload completion fence. Retain the
        # old fronts through the next graphics update as a frame-ack
        # workaround, then retire them in one bounded dispatcher callback.
        def retire_previous_fronts() -> None:
            for target, resource in retired:
                publication = getattr(target, "_publication_context", {}).get(resource[2])
                if publication is None:
                    target._delete_volume(resource[2])
                else:
                    target._timed_delete(resource[2], publication)
            for target, _window in candidates:
                if final_selection:
                    retain = getattr(target, "_retain_clipmap_levels", None)
                    if retain is not None:
                        retain({target._context_level, level})
                    target._flush_deferred_retired()

        self.dispatcher(retire_previous_fronts)
        self.session.main_view.redraw_needed = True

    def delete(self) -> None:
        readahead = getattr(self, "_readahead", None)
        if readahead is not None:
            self._readahead = None
            readahead.shutdown(wait=False, cancel_futures=True)
        slider = getattr(self, "_time_slider", None)
        if slider is not None:
            self._time_slider = None
            with contextlib.suppress(Exception):
                slider.delete()
        for controller in self.controllers:
            controller.close()
            controller.target._closed = True
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if self.dispatcher is not None:
            self.dispatcher.close()
        super().delete()
