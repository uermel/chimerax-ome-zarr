# chimerax-ome-zarr
Plugin providing OME-Zarr 0.4 and 0.5 image support for ChimeraX.

**Currently supported:**
- OME-Zarr 0.4 stored as Zarr v2 and OME-Zarr 0.5 stored as Zarr v3.
- 2D and 3D images in YX/ZYX order, with optional leading time and channel axes.
- Time series, multichannel images, and combined multichannel time series.
- Bioformats2raw layout 3 image collections, using declared or consecutively numbered series paths.
- OMERO channel names, colors, and active state.
- OME-Zarr label collections and image-label metadata, including colors, properties, and source-image association.
- Lazy integer index maps for ChimeraX's `segmentation surfaces` / `segmentation colors` commands.
- Native, editable ChimeraX `Segmentation` models for declared nonzero label values.
- Local and remote Zarr stores supported by `fsspec`.
- Identity, scale, and translation transformations, converted to ChimeraX Angstrom coordinates.
- Loading specific resolution levels as separate volumes.
- Loading an integer-scaled, aligned pyramid as one Volume whose resolution follows ChimeraX's `step` setting.
- Adaptive decoded read-ahead for smoother first-pass playback of 3D time series.

**Currently not supported:**
- Plates and multi-image collection formats other than `bioformats2raw.layout`.
- More than one `multiscales` entry in an image group.
- Custom axes or spatial-axis reordering; spatial axes are interpreted positionally as YX or ZYX for CoPick compatibility.
- Non-integer pyramid scaling.
- Automatic switching between translated levels that do not align with the finest grid. Such levels can still be opened separately with `scales`.

Contributions are welcome.

## Installation

> [!IMPORTANT]
> The Copick-compatible 1.0 alpha requires ChimeraX Daily 1.13 from
> `2026-08-17` or newer. ChimeraX 1.12 is built against NumPy 1 and is not
> compatible with Copick's NumPy 2 runtime. This alpha matches Copick's Zarr
> range at `>=3.1.6,<4`.

### From the ChimeraX toolshed

Now available on the ChimeraX toolshed! To download and install run this in the ChimeraX command prompt:

```
toolshed reload available
toolshed install ome-zarr
```


### From GitHub release

1. Install [ChimeraX](https://www.cgl.ucsf.edu/chimerax/download.html)
2. Download the most recent build from the [releases page.](https://github.com/uermel/chimerax-ome-zarr/releases)
3. Run the following command in the ChimeraX command prompt to install the plugin:
```
toolshed install /path/to/ChimeraX_OME_Zarr-0.5.3-py3-none-any.whl
```
4. Restart ChimeraX


## Usage

This plugin integrates with the ChimeraX `open`-command.

**To open a local OME-Zarr file:**
```
open /path/to/file.zarr
```

**To open a remote OME-Zarr file:**
```
open ngff:s3://bucket-name/path/to/file.zarr
```

**To open a remote OME-Zarr file and load specific scales:**
```
open ngff:s3://bucket-name/path/to/file.zarr scales 1,2
```

**To stream camera-selected multiscale chunks with Lodstone:**

```bash
/Applications/ChimeraX_Daily.app/Contents/bin/pip install \
  lodstone==0.1.0a7
```

```chimerax
open ngff:https://example.org/image.zarr streaming true
```

Streaming progressively fills bounded ChimeraX array-backed volumes and keeps a full coarsest-level context volume
visible beneath the camera-focused detail window. The occupied detail footprint is masked from the coarse volume to
avoid double rendering. User-adjusted contrast, colors, brightness, and transparency are shared by both clipmap levels
and retained when snapshots are replaced. Camera changes trigger bounded replanning, while target-confirmed residency
and shared in-flight reads preserve overlap across replans.
Completed snapshots enter per-channel back buffers; all channels switch together before the previous immutable fronts
are retired. Camera replanning uses a short trailing debounce and LOD hysteresis, while refinement skips intermediate
pyramid levels to reach the camera-selected target sooner. Explicit `scales` and associated `labels` are not combined
with this mode yet.

Time series stream one timepoint at a time. Opening one shows ChimeraX's Map Series slider; moving or playing it
streams the new timepoint, keeping the previous one on screen until the new data arrives. `omezarr time #1 index 20`
or `step 1` does the same from the command line, and the open command's `time` option picks the first timepoint.
While playing, each timepoint is shown once it has loaded (or after a few seconds). Playback streams the finest
level whose timepoint the measured download rate fetches in about a second (the coarsest one before anything has
been measured), steps coarser when timepoints keep loading slowly, and reads the next timepoints of that level ahead.
Stopping refines the view to the full detail for the camera. The log names the level played.

Large 3D images, such as FIB-SEM stacks, can stream single planes instead of the whole volume:

```chimerax
open ngff:https://example.org/image.zarr streaming true plane z
```

The model's volume behaves like a regular ChimeraX plane: move it with the Volume Viewer plane slider, the
"move planes" mouse mode, or `omezarr plane #1 index 100` / `step -5`. Switching the volume to orthoplanes (Volume
Viewer, or `volume #1.1 region all orthoplanes xyz`) streams every shown plane, and moving an orthoplane streams it at
its new position. Plane streaming is chosen when opening: an image opened without `plane` keeps streaming the whole
volume. A single channel shows as an opaque grayscale plane; several channels blend in their colors. Channels whose
OMERO metadata gives them all the same color get distinct default colors.

For 3D time series, the plugin uses idle time after a frame is drawn to preload future timepoints at the same region,
sampling step, channel, and resolution level. By default it fills an adaptive, memory-bounded buffer. To limit the
buffer to a fixed number of future timepoints, or disable temporal read-ahead entirely:

```
open ngff:https://example.org/image.zarr readAhead 3
open ngff:https://example.org/image.zarr readAhead 0
```

Read-ahead is best-effort: ChimeraX's built-in Map Series widget continues playing normally and waits for an
unbuffered frame if playback catches the network. This decoded-data buffer is independent of the `vseries`
`cacheFrames` rendering cache. Plane display continues to use chunk-aligned spatial caching without temporal reads.

Associated label images are opt-in and opened hidden when requested. Each label image is available as an integer
index map, while label values declared in OME `colors` or `properties` metadata also appear as editable masks in
ChimeraX's **Segmentations** tool. To discover and open associated labels:

```
open /path/to/file.zarr labels true
```

Label edits are copy-on-write: they update the in-session index map and sibling masks, but never modify the opened
OME-Zarr store. Use ChimeraX's existing segmentation save formats to export an edited mask. If a label image does not
declare its label values, the plugin preserves the complete index map without scanning the finest-resolution array,
but does not create editable masks automatically. Value 0 is treated as background by the ChimeraX segmentation bridge.

**NOTE:** in order to open files from remote locations other than S3, you may have to install additional python
packages (e.g. `smbprotocol` for SAMBA shares).


### Zarr store backend authentication

Authentication to the Zarr storage backend (e.g. S3) may fail if ChimeraX is launched without the appropriate environment
variables present.

#### MacOS
To prevent auth problems, make sure necessary environment variables are set in `~/.zprofile`. This plugin will attempt to
set these variables automatically if they are not present.


Alternatively, launch ChimeraX from a shell that has the necessary environment variables set. Typically the executable
should exist in a location similar to:
```
/Applications/ChimeraX-1.7.1.app/Contents/bin/ChimeraX
```
