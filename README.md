# ChimeraX-NGFF

Open OME-Zarr (OME-NGFF) images, from a local folder or from an S3 bucket, in
[UCSF ChimeraX](https://www.cgl.ucsf.edu/chimerax/).

The bundle is pure Python. It reads zarr with the numpy and imagecodecs that ChimeraX
already ships, and imports its display contracts from [opym](https://github.com/bscott711/opym)
(`opym.display`: the channel palette with the legacy red remapped to magenta, and the sqrt 8-bit
codes; `opym.store`: the processed-store layout key), pinned by commit. opym's base install needs only numpy, so it is installed with `--no-deps`
and cannot shadow or upgrade ChimeraX's own packages. It needs ChimeraX 1.7 or later (Python 3.10 or
later) and is tested on ChimeraX 1.12 (Python 3.11, numpy 1.26.4, imagecodecs 2024.6.1).

## Install

Install opym first (before or with the bundle), into the ChimeraX's own python with `--no-deps` so
ChimeraX keeps its numpy 1.26.4; `toolshed install ... reinstall true` also passes `--no-deps`, so
this step is needed on every deploy. ChimeraX's own pip cannot build opym from the git URL (build isolation
fails with `Cannot import 'hatchling.build'`), so build a wheel of the pinned commit outside ChimeraX and install the wheel:

```
git clone https://github.com/bscott711/opym && git -C opym checkout 4f26b1adf55976d3c089cf2744e5805915a318ff
uv build --wheel -o dist-opym opym
chimerax -m pip install --no-deps --no-index --force-reinstall dist-opym/opym-*.whl
```

(cell-cinema's `./deploy` does exactly this and records the installed commit.)

To bump the pin, change the commit here and in `pyproject.toml` (`dependencies`) together
(cell-cinema's `pyproject.toml` pin must move with it), then
run the portable tests with `--with "opym @ git+https://github.com/bscott711/opym@<sha>"`.

From a wheel (GitHub release or `dist/` after a build):

```
chimerax --nogui --exit --cmd "toolshed install /path/to/chimerax_ngff-0.4.1-py3-none-any.whl"
```

or type `toolshed install /path/to/chimerax_ngff-0.4.1-py3-none-any.whl` in the ChimeraX
command line. Add `user false` to install for every user of a shared ChimeraX (needs
write access to its site-packages). The opym dependency is a git URL, which the ChimeraX
Toolshed's package index does not accept, so the bundle is installed from a wheel, not from the Toolshed.

From source: `chimerax --nogui --exit --cmd "devel install /path/to/chimerax-ngff user true"`.

## Use

```
open /data/cell.ome.zarr
open /data/cell.ome.zarr format ngff          # force this reader
open /data/plate.zarr series 1                # a series group of a bioformats2raw store
open s3://bucket/path/cell.ome.zarr           # a store on S3 (see "Opening from S3" below)
```

File ▸ Open Folder... (format "OME-Zarr (OME-NGFF) image") and dragging the folder onto
the ChimeraX window work as well. The format's name is **OME-Zarr (NGFF)** and its
nickname **ngff**; it is the default for `.zarr`, so `open x.zarr` picks it even when the
Toolshed's other "OME-Zarr" bundle is listed. A folder name ending in `/` has no suffix
for ChimeraX, so `open x.zarr/` needs `format ngff`.

What you get:

- **Time points** become a volume series (slider, `vseries` commands) and **channels**
  separate coloured volumes (a multi-channel series when there are both).
- **Colours** come from the OMERO metadata (`opym.display.normalize_color`: the legacy red
  `FF3D3D` of stores written before 2026-09-26 shows as magenta, and an alpha part is ignored);
  without it channels get opym's palette (green, magenta, `00B3FF`, `FFC400`), then gray (a
  single channel keeps ChimeraX's default colour).
- **Resolution levels**: ChimeraX reads a coarser level whenever it shows the data at a
  coarser step, so a 57 GB time series opens in a fraction of a second. Large images
  open showing the whole volume at the coarsest step that fits ChimeraX's voxel limit
  (ChimeraX would otherwise show only the middle plane); `volume #1 step 1` shows full
  resolution.
- **Units** are used as the store gives them (micrometres stay micrometres, as with
  ChimeraX's OME-TIFF reader); the log line reports the unit, size, levels, time points
  and channels.
- **Initial image levels** are a straight line from the background (10th percentile,
  black) to the maximum (full brightness), computed once per channel from the first time
  point at the coarsest level and shared by all time points.
- **Channel alignment**: a `<name>.align.json` saved by opym (`opym-register`, the aligner widget) in the store's own folder
  (else the private copy saved under `~/.local/share/chanalign/alignments/` when that folder is not writable, used only if it was
  made for this store) moves the channels it lists: each channel's volume origin is shifted by its (z, y, x) micrometres, the
  store is not touched, and the log says so. `open x.ome.zarr format ngff align false` (or `CHIMERAX_NGFF_ALIGN=0`) shows the
  data unshifted. A file made for a differently shaped store, or of another version, is ignored with a log line; so is an opym
  too old to have `opym.align`, and the store then opens unaligned. Finding and checking the file is `opym.align.sidecar`
  (opym's light base, numpy only); `src/alignment.py` keeps the ChimeraX mapping (units, xyz order). The contract is in
  argus-desktop's `CONTRACT.md` and opym's `opym.testing.align`.
- **Rendering defaults**: a maximum-intensity projection, coloured on the GPU (the 16-bit
  data is uploaded as it is and mapped through a colour table, not coloured plane by
  plane on the CPU). `volume #1 maximumIntensityProjection false` gives ChimeraX's
  blended image back for one volume; `CHIMERAX_NGFF_PROJECTION=blend` does it for every
  store.

### Opening from S3

```
open s3://bucket/path/cell.ome.zarr
open s3://bucket/path/cell.ome.zarr format ngff series 1 bits 16 homeview false align false
```

`s3:` is a ChimeraX fetch database provided by this bundle, so `format ngff` is not needed (the other
options are the same as for a folder). Everything after `s3://` is read as `bucket/key`; the store
is read with ranged requests (only the chunks a view needs), decoded exactly as a local one, and
shown, prefetched and played like it. Reads only: nothing is written or deleted on S3.

- **Credentials** come from the environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
  `AWS_SESSION_TOKEN` if you have one) or else from the shared credentials file
  `~/.aws/credentials` (profile `AWS_PROFILE`, default `default`; `AWS_SHARED_CREDENTIALS_FILE`
  names another file). The file must be mode 600 (`chmod 600 ~/.aws/credentials`); one that other users can read is
  refused. Failing both, the lab-wide read-only key file
  `/home/SDSMT.LOCAL/bscott/opt/endor/endor-readonly.credentials` (mode 640, group `sg.argus`; section `[default]`)
  is used, so every Argus user opens Endor stores with no setup; it is used only when neither the environment nor
  `~/.aws/credentials` has credentials. `CHIMERAX_NGFF_S3_SHARED_CREDENTIALS` names another such file, and an empty
  value turns it off. It may be group-readable but never world-readable or group-writable (otherwise it is refused);
  a file you may not read counts as absent. It is managed by the endor-s3 repo. Like any key it is sent only as a SigV4
  signature, never the secret, to whatever endpoint is configured. Credentials are never written to the log, to a session, to the mirror or to a file by this bundle. Start ChimeraX from a shell
  that has them (a desktop launcher does not see variables you set in a terminal).
- **Endpoint and region**: `https://endor.sdstate.edu:9000` by default; `AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`
  or `endpoint_url` in `~/.aws/config` override it (in that order). Requests are path-style
  (`https://host:port/bucket/key`). The region is `AWS_REGION`, else `AWS_DEFAULT_REGION`, else `us-east-1`.
- **Settings**: `CHIMERAX_NGFF_S3_CONNECTIONS` (connections kept open, default 16; 8 to 16 read fastest on Endor),
  `CHIMERAX_NGFF_S3_TIMEOUT` (socket timeout in seconds, default 20) and `CHIMERAX_NGFF_S3_CA_BUNDLE` (a CA file to verify
  the server's certificate with, for a server whose certificate your system does not know).
- **Errors** are ChimeraX errors (`UserError`) whose text names `s3://bucket/key`, the endpoint host, the HTTP status
  and the S3 error code, never a header or a secret. For example `access refused, check credentials (HTTP 403
  SignatureDoesNotMatch; endpoint endor.sdstate.edu:9000)`, `no S3 credentials: looked for AWS_ACCESS_KEY_ID and
  AWS_SECRET_ACCESS_KEY in the environment and for ~/.aws/credentials (not found), and for the lab file
  /home/SDSMT.LOCAL/bscott/opt/endor/endor-readonly.credentials (not found)`, or a missing key or bucket.
  A read that fails while you are looking at the image is logged once and tried again a few seconds later.
- **Channel alignment** (the `.align.json` of opym) is read from local folders only; over S3 the open logs one line saying
  so and shows the channels unshifted.
- **Sessions** store the `s3://` URL (never a credential). As for local stores, restoring the volumes from a session is not
  possible yet (see Known limitation).
- **Speed**: an S3 store you look at is also copied to the lab's shared scratch cache in the background, and every later
  look (by you or anyone else on Argus or Endor) reads from there: see "Shared cache" below.

### Shared cache (S3 stores)

One cache for the whole lab, on by default: an S3 store you open is copied to
`/mmfs1/scratch/jacks.local/microscopy/ngff-cache` while you look at it, and everyone on Argus or Endor sees all of it.
Every object read is kept on disk and a background fill copies the rest of the store at full speed, so the second look
(yours or anyone's, in any later session) reads from scratch. Nothing to set. `NGFF_CACHE_DIR` names another folder (it is
made, with mode 2770, if it does not exist); set to an empty value it turns the cache off. The folder must be dedicated to
the cache: empty, or already an ngff cache (it holds `.ngff-cache/`). The cache deletes old data in what it wrote, so a
folder that holds anything else is not used (the open logs why) and nothing in it is touched.

- **Who can use it**: the folder is shared by the group `sg.microscopy@jacks.local`. Every folder the bundle makes has mode
  2770 and every file 0660, set explicitly (your umask does not matter), so the whole group can read, write and clean up.
  Several ChimeraX windows, users and machines can fill the same store at once: a file is written under a unique temp name
  and renamed into place, nobody waits for anybody, and two that fetch the same object waste one download and corrupt nothing.
- **When it cannot be used**, the open logs one line and the store is read straight from S3, as without a cache: the folder
  does not exist or is not readable by you (off, the line says why); or it is readable but not writable by you (read-only:
  what is already there is used, other reads go to S3 and nothing is written, no fill). The bundle never falls back to
  another place (not `/dev/shm`, not your home folder).
- What you need first always comes first: the viewer's own reads never wait behind the fill, and never wait for the disk
  or for a checksum: a read that misses the cache fetches the object, checks its length (Content-Length, and the listed
  size) and hands the bytes straight to the viewer. The MD5 against the ETag and the file write happen later, in a small
  pool of writer threads that starts work only when the viewer has been idle for 50 ms (a read in progress or waiting
  keeps it off). A body that fails the MD5 is not written and the next read fetches it again, so a bad copy never reaches
  the cache. The bytes waiting for the writers are bounded (`NGFF_CACHE_DEFER_MB`, default 512): a read that would
  overflow the buffer is shown all the same and its file is simply not written now; the fill copies it later. The fill is ordered by what is on screen (the shown level and time
  point), then the time points ahead of it, then the other levels, coarsest first; it follows you as you step or play. The
  fill starts within about a second of the open: the store is listed one array at a time in parallel and each page of keys
  goes straight into the queue. On a cold open the time point on screen is listed first (when the chunk keys have `/` as
  separator and time is the first axis, so that time point is a folder of its own), so the fill starts on what you are
  looking at; an object the viewer is fetching itself is not fetched twice (the fill looks again after the viewer has
  written it).
- **The fill runs in child processes**, not in ChimeraX: `NGFF_CACHE_FILL_PROCS` (default 2) Python processes
  (`fillworker.py`, standard library only) list the store and fetch, check the MD5 and write the files, sharing
  `NGFF_CACHE_FILL_CONNECTIONS` connections (default 32). A fill inside the viewer's process made a cold read of a whole time
  point twice as slow (the two share one interpreter lock and its cores), and one Python process cannot receive faster than
  about 560 MB/s; in children the viewer reads as fast as with no fill, and the fill runs about 480-500 MB/s from Endor into
  the scratch cache, bounded by the scratch's per-file write cost (the same files written with no network at all take the
  same time), not by the network or Endor. ChimeraX keeps the order (what is on screen first, then ahead of the playhead) and
  hands each child a few objects at a time. The children do the per-object work, so ChimeraX does almost none while you
  read: a child checks every key it lists (`safe_key`), places it in its planner group with the rule ChimeraX sends once
  at the start (`fill.NGFFPlanner.group_rule`, applied by `fillworker.make_grouper`) and sends the keys of a page in
  batches (`B` lines), and it reports objects done in batches too (`E` lines, 128 objects or 50 ms), which ChimeraX takes
  with one call each. The credentials go to a child on its standard input only (not in its arguments or
  environment, which has no `AWS_*` name), and a child ends by itself when ChimeraX does. When no child can start (no Python
  next to ChimeraX's, no hello in 5 s, a child that exits) or `NGFF_CACHE_FILL_PROCS=0`, the fill runs inside ChimeraX with
  `NGFF_CACHE_FILL_CONNECTIONS` threads, at whatever speed that gets, and the log says so once.
- The log says when the mirror starts (the cache folder, objects and bytes) and when it is complete (MB/s). A failure of the
  mirror (a full disk, a write error) is logged once and never stops the viewing: reads go on straight from S3.
- Layout: `<cache>/<host>_<port>/<bucket>/<key>`, every object byte for byte as on S3, so a filled
  `.../cell.ome.zarr` folder is a plain local zarr store (`open` it like any folder). Book-keeping (what the last listing said, a
  last-used stamp) lives in `<cache>/.ngff-cache/`, outside every store folder. Nothing secret is stored there or
  in the file names. A file is checked against the size and ETag S3 reports (MD5 when the ETag is one) before it is committed.
- The store is listed on every open (a warm store starts from the saved listing at once), and an object that changed or
  vanished on S3 is fetched again. A cached file that another process removed under you is simply fetched again.
- Disposal, for the whole shared folder, whenever a mirror starts (at most every 10 minutes, and not before 10 times the
  last sweep's duration has passed: the duration is kept in the shared book-keeping, `.ngff-cache/evicted`, written
  atomically with mode 0660 by whoever ran the sweep) and when a fill that fetched
  something ends: `NGFF_CACHE_MAX_GB` (default 2000) and `NGFF_CACHE_MAX_DAYS` (default 14). Whole stores go, least recently
  used first, by the time stamp of the store's `used` marker (touched at open and every couple of minutes while it is open;
  never the access time). A store used in the last 30 minutes is never removed, nor one open in this ChimeraX; temp files
  go when more than an hour old. The cap counts what the files really take on disk (`st_blocks` * 512), not their apparent
  size. A sweep walks the whole shared folder, one `lstat` per file (measured on the scratch: 7-13 minutes and about 80 CPU-seconds
  for 1.4 million files, the size of a full 2 TB cache), in a child process of its own (`fillworker.py evict`, nice 10, told
  which stores ChimeraX has open, also those opened while it walks; it stops when ChimeraX does), so the walk's CPU is not
  ChimeraX's; with no Python next to ChimeraX's, or `NGFF_CACHE_FILL_PROCS=0`, it runs on a thread. Opening, reading and
  playing never wait for it. The mirror is closed (its fill stops) when you close the model or quit ChimeraX.

### Making a store from TIFF stacks

`tools/tiff_series_to_ngff.py` (needs numpy, tifffile, numcodecs and zarr < 3; not part of the
wheel) turns a folder of one-TIFF-per-time-point-and-channel stacks, named like the lattice
light-sheet `cell3_CamB_ch0_stack0007_488nm_0065519msec_..._decon.tif`, into one store this
bundle plays: channels ordered by wavelength (488 green, 560 magenta, others colour-blind-safe),
the time step from the `msec` stamps, three 2x block-mean levels. TIFFs carry no voxel size, so
pass `--xy-um` and `--z-um`, or leave them out and edit the three `scale` entries in `.zattrs`
later (the pixel data do not change; `--note` keeps a sentence in `.zattrs` saying where an assumed size came from). `--wavelengths 488 560` keeps only those channels. The store is written as `<name>.partial` and renamed only
when every stack is in.

```
tools/tiff_series_to_ngff.py SRC_DIR OUT.ome.zarr [--xy-um 0.104 --z-um 0.2] [--wavelengths 488 560] [--note TEXT] [--workers 24]
```

### Fast time points

ChimeraX reads, colours and uploads a time point the first time it is shown. For a
882 MB-per-channel time point that was 2 to 5 s per step. The bundle works ahead:

- **Prefetch.** From the moment a series opens, the time points around the one shown
  (ahead in the direction of travel first, wrapping round as the player does) are read on
  background threads, at the resolution and region being shown, into ChimeraX's data
  cache. If the whole series fits the memory budget (all of a half-resolution one) it is
  read in full right away and then loops from memory; otherwise about two dozen time points
  are kept ready while you look at one, and once you start stepping or playing the window
  grows to the memory budget. Time points not yet in the store (a live acquisition) are
  looked for again every few seconds. The reads start once the first image is on screen (not
  before: the open and its first draw share the interpreter lock with them), and for the first
  second small blocks are read four at a time, not up to eight.
- **Playing waits for the data.** The slider's Play button and `vseries play` move to the next
  time point only when every shown channel's block of it is in memory; until then the current
  frame stays on screen and the player tries again on the next frame, so no read blocks the
  window and the first pass runs as fast as the reads arrive (at full resolution that is the
  mount's rate, about 2 time points of 2 channels per second), the second from memory. Moving the
  slider or typing a time still reads at once, as ChimeraX does; a time point not in the store,
  or not read after 5 s, is shown the way ChimeraX shows it rather than freezing the player.
  The player never waits for something that cannot come: it moves on at once when the texture
  path is off or has no video memory left, when the cache cannot hold the time point beside the
  shown one, and while a movie is being recorded (`movie record`, the slider's Record button: a
  held frame would repeat in the movie). A move to a far time point (the player's first step
  after a jump) reads and uploads that time point first. While a series plays the Model Panel is
  not rebuilt at every step (each step adds and closes image models, and the rebuild of 200
  volumes takes 150 to 300 ms), from the moment Play is pressed, so a refill still pending from a
  step change does not land in the first frame; it refills once, half a second after the player has stopped.
  A whole 8-bit full-resolution series (96 GB of memory, 48 GB of video memory per window by
  default, both bounded by what is free) stays resident, and an evicted block's memory is read
  into again instead of being allocated anew.
- **Draw ahead.** When nothing has changed for 0.3 s, or between the steps of a player, the
  next time points' 3-D textures are built one channel at a time, so stepping onto them only
  swaps a texture. A whole half-resolution series (66 GB of textures) stays resident, so it
  loops with no loading. Textures are built only for time points the player can move to
  next. Video memory is bounded: never below 24 GB left free for other programs on the GPU.
- **Direct upload.** The block the prefetcher read goes to OpenGL as it is, instead of
  being copied plane by plane into a staging array first.
- **Upload off the main thread.** The textures built ahead go to the GPU through a small pool of
  pixel-unpack buffers (pinned, counted in the video memory budget): worker threads copy the block
  in and the main thread only starts the transfer and polls a fence, a few milliseconds a frame
  instead of 45 ms per channel, and the player waits for a time point's textures as well as its
  data. A block bigger than 96 MiB (a full-resolution channel is 432 MiB at 8 bits) goes through
  several buffers, one slab of planes each: the driver pins a buffer's memory when it first maps it
  (0.3 ms per MB, on the main thread), so a buffer is never big enough to take 100 ms, one is
  pinned per tick, and the pool is pinned while nothing moves. The textures are allocated with
  immutable storage (`glTexStorage3D`, where the context has it): the first transfer into a texture
  made the usual way cost the main thread 45 to 55 ms, twice per time point. A tick sends up to
  512 MiB (a whole 8-bit full-resolution channel) to the GPU, which copies at 42 to 49 GB/s, and
  starts every channel of a time point; the pool is sized by the biggest block of the shown channels
  (channels at different steps, or 16 bits, have blocks of different sizes), and a channel whose
  blocks the pool can never hold is built the stock way and not waited for. Without room for the buffers
  (`CHIMERAX_NGFF_GPU_GB=2`), without OpenGL support, or on a GL error, ChimeraX uploads as before
  (`CHIMERAX_NGFF_UPLOAD=0` does that on purpose).
- **While a series plays** (from the player's first move: the prefetcher is told at every frame the
  player runs) the uploads that were started while nothing moved and that the player will not reach
  are cancelled, at most one time point's textures are installed in a tick, only the next 8 time
  points (or those of the loop) get their textures
  started, and once those and their data are in memory at most two blocks are read at a time: each
  texture costs the main thread 10 to 20 ms and each read competes with it for the interpreter lock,
  so replaying time points already read runs at the speed of drawing (half resolution: 12 frames
  per second from memory with everything running, 45 to 55 with this). The rest of the series goes
  on being read and drawn ahead once the player stops, more slowly while it plays. Python's
  garbage collector is frozen while a series plays (a full collection takes 60 to 100 ms on
  whichever thread triggers it) and thawed three seconds after it stops.
- **Histogram.** The Volume Viewer histogram of each time point is counted on the
  prefetch thread (exact minimum and maximum; the 10000-bin counts come from a strided
  sample for blocks over 32 Mvoxels) instead of by ChimeraX's single-threaded walk over
  every voxel (1.5 s per full-resolution channel).
- **Memory.** Blocks are evicted farthest-from-the-shown-time first, not least recently
  used, because a block read ahead is the newest and the one needed last. numpy's request
  for transparent huge pages is switched off in ChimeraX (it stalled big allocations).

- **8-bit display** (the default; `open x.zarr bits 16` or `CHIMERAX_NGFF_DISPLAY_BITS=16` opts out). Unsigned 16-bit
  data is shown as the sqrt codes the live viewers use (`opym.display.sqrt_lut`: code =
  round(255 * sqrt(min(v, vmax) / vmax))), with one `vmax` per channel fixed from time point 0 so
  intensities stay comparable across time (`opym.display.sqrt_vmax_for` of the channel's coarsest level at
  t=0: the smallest 2^k - 1 of at least 4095 that is at least twice its maximum). No count collapses to 0
  and none clips: `tests/chimerax/fidelity.py` counts them over every time point and channel. The image
  levels are 16 nodes in code space that square the code back (`grid.sqrt_levels`), so brightness is
  the same linear ramp of counts as the 16-bit display; the volume viewer's histogram and thresholds are
  in codes (0 to 255) and the log line names the `vmax` per channel. Half the memory (a whole
  150-time-point full-resolution series is 132 GB instead of 264 GB, so it fits in RAM) and half the
  bytes to the GPU (twice as many time points stay resident, uploads take half as long). The stored
  data is untouched.

- **Home view** (the default; `open x.zarr homeview false` or `CHIMERAX_NGFF_HOME_VIEW=0` opts out). ChimeraX starts
  by looking straight down z. Our stores have the coverslip at the high-z end, so the first view
  is a three-quarter view with the coverslip slab at the bottom of the screen and the cell sitting
  on it: the same picture napari's "Open in napari" starts with (argus-desktop `napari_open.py`).
  It is applied whenever nothing 3D is displayed yet (the first open, and again after `close`),
  not when other 3D models are already shown, and `view orient`
  returns to the look-down-z view. napari draws the data mirrored left-right relative to ChimeraX's
  right-handed frame; a maximum-intensity projection is the same seen from either end, so the camera
  sits on the far side (a true rotation) and the pictures match. See `src/homeview.py`.

Measured on a 150-time-point, 2-channel store (419 x 1458 x 722 voxels, 1.76 GB per time
point) on an RTX PRO 6000, one new time point per step, full resolution:
v0.1 2.1 s; v0.2 0.04 s within the drawn-ahead window, 0.2 to 0.4 s beyond it (limited by
reading 1.7 GB per step from GPFS). At half resolution (`volume #1 step 2`) and coarser
the whole series fits in memory. See `docs/HANDOFF.md` for the numbers and how they were taken.

Settings (environment variables):

| variable | effect |
|---|---|
| `CHIMERAX_NGFF_CACHE_MB` | size of the decoded-chunk cache, default 1024; 0 or less disables it |
| `CHIMERAX_NGFF_LEVELS` | `auto` (default) or `omero`: use each channel's OMERO window as a linear ramp instead |
| `CHIMERAX_NGFF_PROJECTION` | `mip` (default) or `blend` (ChimeraX's blended image, blended on the GPU) |
| `CHIMERAX_NGFF_GPU_COLORMAP` | `1` (default) or `0`: colour on the CPU, as ChimeraX does by default |
| `CHIMERAX_NGFF_DISPLAY_BITS` | `8` (default): unsigned 16-bit data is shown as 8-bit; `16`: values as stored. `open x.zarr bits 16` does it for one open |
| `CHIMERAX_NGFF_HOME_VIEW` | `1` (default): start at the three-quarter home view; `0`: ChimeraX's own look down z. `open x.zarr homeview false` does it for one open |
| `CHIMERAX_NGFF_PREFETCH_GB` | memory for time points read ahead; default 75 % of the memory available (re-read as you step, so it follows other programs) but at most 96 GB per window (Argus is shared; a whole 100-time-point full-resolution series is 90 GB at 8 bits), never leaving less than 48 GB available; `0` turns prefetch off |
| `CHIMERAX_NGFF_PREFETCH_THREADS` | decode threads for prefetch, default 32 |
| `CHIMERAX_NGFF_S3_CONNECTIONS` | S3 connections kept open, default 16 |
| `CHIMERAX_NGFF_S3_TIMEOUT` | S3 socket timeout in seconds, default 20 |
| `CHIMERAX_NGFF_S3_CA_BUNDLE` | CA file used to verify the S3 server's certificate |
| `CHIMERAX_NGFF_S3_SHARED_CREDENTIALS` | lab-wide read-only credentials file, used when there are no other credentials (empty: off) |
| `NGFF_CACHE_DIR` | the shared scratch cache of S3 stores; default `/mmfs1/scratch/jacks.local/microscopy/ngff-cache`; another folder (dedicated: empty or already a cache) is made if missing; empty: no cache |
| `NGFF_CACHE_FILL_CONNECTIONS` | connections the background fill may use, shared between its processes, default 32 |
| `NGFF_CACHE_FILL_PROCS` | child processes the fill (and the listing) runs in, default 2; `0` runs it inside ChimeraX. The fill reaches about 480-500 MB/s, bounded by the scratch's per-file write cost |
| `NGFF_CACHE_WRITERS` | threads that write fetched objects to the cache, default 16 |
| `NGFF_CACHE_DEFER_MB` | most megabytes of the viewer's own reads that may wait to be checked and written (they are written when the viewer is idle), default 512; a read that would overflow it is not written (the fill copies it later) |
| `NGFF_CACHE_MAX_GB` | most the whole shared cache may hold, default 2000 |
| `NGFF_CACHE_MAX_DAYS` | a mirrored store not used for this many days is removed, default 14 |
| `CHIMERAX_NGFF_GPU_GB` | cap on video memory for textures of time points not shown; default 48 GB per window (on 2026-10-23 one window drew a whole series, 50 GB, onto a GPU that also drives every DCV desktop, so it stays a cap), and 24 GB always stay free for other programs; the window shrinks as free video memory falls (re-read every half second); `2` still plays, with two time points resident; `0` turns drawing ahead and the bound off |
| `CHIMERAX_NGFF_UPLOAD` | `0` (or `off`, `no`, `false`) builds the textures of time points ahead with ChimeraX's own upload on the main thread (about 45 ms per full-resolution 8-bit channel) instead of the pixel-unpack buffers; default on |
| `CHIMERAX_NGFF_IN_FLIGHT_BIG` | full-resolution blocks (a channel of a time point) read at once; default 4 (two time points of two channels): the scratch mount saturates at about 8 file reads, and cold playback read 1.4 time points/s with 2 blocks in flight, 1.96 with 4 and 1.87 with 8, so more only makes the nearest time point wait |
| `CHIMERAX_NGFF_IN_FLIGHT` | blocks read at once for smaller blocks (half resolution and below: 54 MB at level 1); default sized by bytes, about 2 GiB in flight, 4 to 8 blocks |
| `CHIMERAX_NGFF_DECODE_PROCS` | child Python processes that decode the blocks the read-ahead reads from a local store (the viewer's own interpreter then only copies each block, so playback keeps its frame rate while many are read at once); default off (the viewer decodes the blocks itself, as before); set it to e.g. `8` to `32` to decode in child processes (used from 4 on). A remote (S3) store, a mirror, or a child that cannot start (no `opym` in ChimeraX's Python, no interpreter) is read in the viewer, logged once. With the processes serving, up to 16 blocks are read at once whatever `CHIMERAX_NGFF_IN_FLIGHT_BIG` and `CHIMERAX_NGFF_IN_FLIGHT` say, and the quiet cap applies while playing as without the pool. Blocks pass through `/dev/shm` (`ngffdec_<pid>_<n>`, removed after each read and, for a crashed viewer, at the next start) |

### Window resizes under DCV

Under Amazon DCV a window resize makes the NVIDIA driver move every idle 3-D texture to host memory, which takes tens
of seconds when many time points are textured. The bundle frees the textures of the hidden time points just before the
resize, so the stall is about a second; they are rebuilt afterwards. `CHIMERAX_NGFF_RESIZE_GUARD=0` turns this off.

### Seeing what playback does: `ngff status` and `ngff trace`

`ngff status [json true] [file PATH]` logs one line per open series: the shown time point and level, which time
points are ready (all blocks of every shown channel in memory), which are textured, the cache and its limit, reads in
flight, evictions, the play gate and the player. `json true` also logs the same data as JSON and `file PATH` writes it;
the command returns the dict, so a script can use `run(session, "ngff status")`. It works with the trace off.

`ngff trace start [PATH] [interval MS] [stall MS] [events true|false]` writes a timeline as JSON lines: a `sample` every
`interval` ms (default 250, at least 50; every 4th is a heavy one that scans the series), and events: `block` (each read,
with level, bytes and times), `handed`, `drop`, `evict` (with its cause), `step` / `scrub`, `hold` (a frame the gate
held), `shown` (with its latency), `stall` (a frame of at least `stall` ms, default 100, with where the time went),
`gc`, `replan`, `sync_read`, `tex_fill`, `tex_install`, `player`, `resize` (textures freed before a window resize:
`freed`, `uploader`, `finish_s`). `PATH` is a `.jsonl` file or a folder (a file named
by time is made in it); without it the file goes to `~/ngff-trace/` (never the NFS scratch, so a trace cannot add to
the load it measures). `events false` keeps the samples only. `ngff trace stop` flushes the file, writes a `summary`
record (and `<file>.summary.json`, rewritten every 30 s so a killed ChimeraX still leaves it) and logs a 5-line digest.
Segments of `CHIMERAX_NGFF_TRACE_SEG_MB` (default 32) are kept, the newest `CHIMERAX_NGFF_TRACE_KEEP` (default 4), each
starting with a `meta` record.

For a run started from a script or the desktop icon, `CHIMERAX_NGFF_TRACE=1` (or a folder, or a path ending `.jsonl`)
starts the same trace at the first series opened and stops it at quit; `CHIMERAX_NGFF_TRACE_MS` and
`CHIMERAX_NGFF_TRACE_STALL_MS` set the interval and the stall limit. With none of these nothing runs: no timer, no
thread, no file. Sampling takes about 0.3 ms on the main thread per sample (`trace_cost` in the summary says what it was
in your run); the file is written by a background thread.

## Supported

| | supported | not supported |
|---|---|---|
| storage | local folders; S3 (`s3://bucket/key`, read only) | http(s) and other remote stores; zip stores |
| zarr v2 | `.zarray`, `.`/`/` separators, C/F order, null/blosc/zstd/zlib/gzip/lz4/bz2/lzma | filters (refused with the filter's name) |
| zarr v3 | `zarr.json`, default/v2 chunk keys, transpose, bytes (either endian), blosc, zstd, gzip, crc32c (not verified), sharding (index at start or end) | nested sharding, storage transformers, extension data types |
| OME-NGFF | 0.1 to 0.5, axes as dicts or strings or absent, scale and translation (per dataset and per multiscale), bioformats2raw layouts, plain zarr arrays | labels, HCS plates and wells, transforms stored in files |
| axes | t and c optional, 2 or 3 space axes, other axes of length 1 | other axes longer than 1 |
| data types | (u)int8/16/32, float32/64 as is; float16, (u)int64 as float32; bool as uint8 | complex |

Known limitation: ChimeraX sessions save NGFF volumes but cannot restore them yet
("Unknown map file format ngff"). For an S3 store a session records the `s3://` URL once per volume.

## Development

```
# portable tests (no ChimeraX); zarr-python is only a test-time fixture writer;
# OPYM is the pinned requirement from pyproject.toml; ome-types is what opym's store writer (golden store test) needs
OPYM="opym @ git+https://github.com/bscott711/opym@4f26b1adf55976d3c089cf2744e5805915a318ff"
uv run --no-project --with pytest --with numpy --with imagecodecs --with "$OPYM" --with 'zarr>=3' pytest tests/portable
uv run --no-project --with pytest --with numpy --with imagecodecs --with "$OPYM" --with 'zarr<3' --with 'numcodecs<0.16' --with ome-types pytest tests/portable

# optional: bit-exact reads of the lab's real stores (paths in the test file)
NGFF_REAL_STORES=1 uv run --no-project --with pytest --with numpy --with imagecodecs --with 'zarr>=3' pytest tests/portable/test_real_stores.py

# S3 without a server: the portable tests run the client, the store and the mirror against a local
# stand-in S3 server (tests/portable/s3standin.py), so they need no network and no credentials.
# Opt-in check against the real Endor bucket (reads only; credentials loaded inline, never echoed):
AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY="$(cat <your credentials file>)" NGFF_S3_LIVE=1 \
  uv run --no-project --with pytest --with numpy --with imagecodecs --with "$OPYM" --with 'zarr>=3' \
  pytest tests/portable/test_s3_live.py -s

# inside ChimeraX, with the bundle installed
NGFF_SMOKE_FLAT=<2-channel store> NGFF_SMOKE_LAYOUT3=<layout-3 store> \
  chimerax --nogui --exit --script tests/chimerax/smoke.py
```

`tests/chimerax/` also has `prefetch_check.py` (no display; `NGFF_PREFETCH_STORE` can be an `s3://` URL), `single_level_check.py` (no display; builds its own single-level store, or opens
`NGFF_SINGLE_STORE`; checks the prefetcher on a store with no pyramid), `timing.py`
(`NGFF_TIMING_STORE=s3://bucket/key.ome.zarr` times an S3 store, through the cache unless `NGFF_CACHE_DIR=` is empty; its
`TIMING fullres_read` line reads the whole level-0 volume of channel 0 at the last time point, cold in the process, and
gives seconds and decoded MB/s), `render.py`,
`gui_open.py`, `lighting.py` and `bench.py` (these need a display). `lighting.py` cycles every lighting mode
(default, simple, soft, full, gentle, flat, shadows, multishadow) with a mesh and the volume shown and fails on any
GL error; on the DCV desktop `run_gui.sh` sets `DCV_GL_USE_SAMPLE_QUERIES=0` like the Argus launchers (without it
DCV's GL layer breaks shadow maps; `NGFF_GUI_DCV_QUERIES=1` is the negative control, the script must fail). `run_gui.sh` starts ChimeraX on a
private Xvfb with Mesa software GL (`NGFF_GUI_GL=software`, measures everything except the
GPU), on a GPU through VirtualGL (does not work with ChimeraX yet), or on the DCV desktop
with its NVIDIA GPU (`NGFF_GUI_GL=dcv`, the one to use for timings), always with a private
HOME so your own ChimeraX settings are untouched. Lint with `ruff check src tests`.

`playback.py` (in `tests/chimerax/`, run like `timing.py` under `run_gui.sh`, needs a display) plays a store with ChimeraX's own
series player, as `vseries play ... maxFrameRate` runs it (`NGFF_PLAYBACK_FPS`, `_FRAMES`, `_START`, `_PASSES`, `_STEP`;
`NGFF_PLAYBACK_PLAYER=slider` plays with the slider's Play button instead, which counts frames, not seconds), so what the
bundle puts into the player (the gate that holds a frame until its data is ready) is what is measured. It only watches, and
prints `PLAYBACK <key> <value>` lines per pass: achieved frames/s, late and skipped frames, ticks the player was held,
reads done on the main thread (the same tool runs on a version without the gate: holds read n/a, reads show what the
gate removes), main-thread stalls (max, p95, over 100 ms, the worst five with their time point), when each time point was
first drawn with its own data at the requested level, GL errors (any fails the run), free video memory and the prefetcher
status; also open-to-first-image and, with `NGFF_PLAYBACK_SWITCH=1`, the time to switch an open store to full resolution.
`NGFF_PLAYBACK_OUT=<file>` keeps the raw per-frame records as JSON; the header of the script documents every variable.
`evict.py` (plain Python, `python3 -I
tests/chimerax/evict.py <store> --level 0 --t 40-59`) drops the chunk files of some time points from the page cache so
they are read cold again; `playback.py` runs it, after the open and at the level it plays, when `NGFF_PLAYBACK_EVICT=1`.

The measurement harness is four more files in `tests/chimerax/`. `timeline.py` is the hook module `playback.py` and
`scrub.py` load when `NGFF_TIMELINE=<file.json>` is set: a 100 ms sampler (cache, reads in flight, memory, NFS bytes),
the time each block was handed to the cache and each eviction with its kind (fine, own region, coarse).
`scrub.py` is `playback.py`'s sibling for the time slider (`NGFF_SCRUB_MODE=resident|cap|cold`, `NGFF_SCRUB_OUT=<file>`):
jumps and 30 per second drags, with the time to the first frame that shows the target. `summarize.py` (standard library
only: `python3 -I tests/chimerax/summarize.py <run.json>... [--check KEY<=VALUE ...]`) prints the tables and a JSON line
of named metrics and exits 1 when a check fails; `--w0a <folder>` checks it against the recorded wave-0 runs.
`measure.sh <case> <out-dir>` runs one named case (`cold100`, `warm20`, `scrub-resident`, ...) the same way every time
against an isolated install (`NGFF_ISO`), inside the NFS and GPU locks (`NGFF_LOCK_DIR`), and keeps the raw files and
the host's load and free memory; its header lists the cases.

## License

MIT; see `LICENSE`.
