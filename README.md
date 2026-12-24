# transcoder

Video-prep worker for the zaentrum platform. Consumes catalog items whose
`transcode` step is pending, decides per item which video renditions the
packager needs, and encodes the ones that can't be stream-copied — with
NVENC when the host has a working NVIDIA GPU, with libx265 / libx264
when it doesn't. The downstream packager turns the result into one
CMAF/HLS tree with shaka-packager.

## How it works

1. `ffprobe` the source (container / video / audio / subtitle streams).
2. Plan the renditions from the ladder (`LADDER`, default: one rendition).
   A rung at source size whose codec the source already has is a stream
   copy (HEVC only when every HEVC device decodes it, see
   [Sources](#sources), and when it is within its [cap](#caps)); the rest
   are encodes, capped. A Dolby Vision 5 source is encoded from its
   picture reshaped to HDR10 ([Dolby Vision 5](#dolby-vision-5)), and a
   Dolby Vision 7 one is packaged as its HDR10 base layer
   ([Dolby Vision 7](#dolby-vision-7)). A source in fields, as its
   pictures show it, is never copied: it is encoded progressive
   ([Fields](#fields)). A source no rung may copy or
   encode as it is (Dolby Vision 5 on a host without a Vulkan device, a
   base layer of compatibility 0) fails the step.
3. If anything needs encoding, run **one** ffmpeg: decode the source
   once (on the GPU where it can, see [GPU decoding](#gpu-decoding)),
   `split` it per rung, write one intermediate MKV per encoded rung (and
   a Dolby Vision 7 source's copy of its base layer) into the item's
   [inbox](#inbox), then `renditions.json`.
   MKV is used for the handoff because it losslessly carries subtitle
   codecs (PGS, ASS) that MP4 cannot.
4. Report the step (`done` / `not_applicable` / `failed`) back to the
   catalog API and emit `stube.catalog.item.transcoded`.

One item encode runs at a time per pod, beside at most one extra's (a
trailer, see [Extras](#extras)). To scale, add replicas (one GPU each
on GPU hosts); do not raise the claim batch size above 1.

The encode runs on the Kafka poll thread, as in the analyzer, and the
consumer's `max.poll.interval.ms` is 24 h (librdkafka's maximum): an
encode takes minutes on a GPU but can take hours on a CPU, and a worker
that polls too late loses its partition — the broker would hand the
item, not committed yet, to another replica, which would encode it a
second time into the same inbox. It is the catalog's reaper, not Kafka,
that decides when a silent run is dead. A rebalance (a replica joining
or leaving) waits until every busy replica has finished its item.

## Handing on

A consumed offset is committed only once the broker has taken the next
event: the delivery report of every `transcoded` event is read. A try
ends within 30 s (`message.timeout.ms`), and a failed one is made again
after 1, 2, 4, 8, 16 and then every 30 s, for 5 minutes. After that the
worker logs one line (`transcoder.handover.undelivered`, for an extra
`transcoder.extra.handover.undelivered`: the step it hands on to, the
client's name of the error, the tries), leaves the message uncommitted
and reads it again, so in that partition it goes no further until the
broker takes the event; messages of its other partitions are taken in
between. The finished work is not done again: the running worker sends
only the event, and one restarted in between finds the transcode step
finished (below). A try that failed may have reached the broker all the
same, so an event can arrive twice, with the same `eventId`. A stop ends
the waiting: the try in flight has 3 s for its report, and the message
stays uncommitted. The process waits up to 15 s for both consumers to end.

The catalog is asked before anything is done: the item's or extra's
record, and an item's step list. When it cannot answer — not reached, no
answer in time, a 5xx, a 401, 403, 408 or 429, any error of the token
endpoint (a 4xx too), or a step list that cannot be read — nothing is known
about the work: the worker logs one line (`transcoder.catalog.unavailable`,
for an extra `transcoder.extra.catalog.unavailable`, with the reason),
leaves the message uncommitted, waits 30 s and reads it again. The
catalog's other 4xx are no outage and do not wait.

What became of a title — `done`, `not_applicable` or `failed` — is sent
until the catalog takes it. Until then the message stays uncommitted and
comes again every 30 s (`transcoder.catalog.unrecorded`,
`transcoder.extra.catalog.unrecorded`), and only that write is sent: nothing
is read, probed or encoded. The `transcoded` event follows the record of a
result. A 404 (for an extra's step also a 409) says there is nothing to
record it on. A result the catalog refuses (another 4xx) is logged and the
chain goes on; a failure is sent until it is taken. Only the `in_progress`
write is best-effort. A worker restarted while a result is still unrecorded
finds the step unfinished and runs the title again.

Outages are waited out, however long. A plain 500 to a read or to a result
(or a step list that cannot be read) may be one title's own fault: its
message is waited on for 5 minutes in all, then the title fails
(`transcoder.catalog.given_up`, for an extra
`transcoder.extra.catalog.given_up`), and the message is committed once the
catalog has that failure. Nothing is removed for it: an encode, an earlier
run's or this one's, stays in the inbox. An item's such failure is recorded
on its `scan` step, the transcode step left as it is; an extra's on its
transcode step.

## A source the storage fails, and a file that ends early

An ffmpeg that meets a failed read may go on with what it had and end with
exit code 0. So a run is judged by more than its exit code.

**The storage.** What a tool says is read after every run over a source or
an output, however it ended: the system's words for a storage that fails
(`Input/output error`, `Stale file handle`, `Transport endpoint is not
connected`, `Connection timed out` and their kin), ffmpeg's `Read error`
and `I/O error`. A run that failed or came out short is followed by a look,
a read of the whole file. Such a run is no result: its files are removed,
the step stays `in_progress` (details `waiting=storage why=…`), the message
stays uncommitted and the file is looked at again every 30 s
(`transcoder.storage.waiting`, for an extra
`transcoder.extra.storage.waiting`); once it reads, the title is run again.
That goes on for as long as the storage fails, and counts against nothing.
A run is counted where it met such words, or came out short of what the
source holds, while the file read whole right after it. After four such
runs in a row the title fails (`transcoder.storage.given_up`, for an extra
`transcoder.extra.storage.given_up`): `… 4 runs failed while the file read
whole; check the storage and the file, then try again`.

A file with one place that never reads would wait for ever, and hold the
messages behind it on its partition. So the title fails
(`the file can't be read at one place …; check the disk or replace the
file`) where 20 looks in a row, over 10 minutes or more, failed at the same
byte while the file's first 64 KiB read and a file was written and synced
to the inbox each time. A storage that is away fails one of the two, and the
title waits on without a count. Both are asked because a read of the first
bytes may be answered from the kernel's memory. A place within the first
64 KiB cannot be told from a storage that is away: such a title waits. The
counts, this one and the four runs', are kept in memory and start again with
the worker.

**The length.** Every output, a copied rung too, is held against the
source's video as its header says it before it takes its place: the longest
of its `DURATION` tags (`DURATION-eng` too) and its stream's duration, else
the file's duration (also where `DURATION-eng` is the only one: such a tag is
often copied from another length). Of an output's tags only `DURATION` is
read, the one ffmpeg wrote; it copies the source's others. Only one shorter by
more than a second (0.02 % of a long film) costs more: the packets of both
are listed, nothing decoded, and the source is read whole.

| What is found | What becomes of the title |
| --- | --- |
| the source's packets reach no further than what was made, and nothing says the file ends early | done: the header says more than the file holds |
| they reach no further, and the reader says so (`File ended prematurely`, `partial file`), or an MP4 counts more packets than it holds | fails: `the file ends before its end: …; replace the file` |
| the source holds more, and ffmpeg could not decode a part (`error while decoding`, say) | fails: `… the file is damaged …; replace it` |
| the source holds more, and ffmpeg gave no such reason | run again, four runs in all, as above |
| nothing can be read of a part at the end of an MKV or TS (more than 1 MiB and 3 % of it, after its last packet), and it is zeros | fails: `the file is damaged: nothing of its last … % can be read; replace it` |
| an encode's picture ends before the source's does, by more than the same second or share, though it holds as many seconds of picture | fails: `picture and sound would be … s apart: …` |
| an encode's picture ends after its sound by more than the same, over and above how much later the source's picture clock ends than its sound clock | fails: `picture and sound would be … s apart: …` |
| a read of the file fails | waits, as above |

The two about picture and sound are asked because the sound is copied as it
is: a picture that lost time the source's has runs ahead of it, one that ends
long after it runs behind. Where a picture ends before the source's, the
source's sound packets are listed too: its picture counts no further than its
sound goes, so that a few packets of another clock at the end, or a jump of
the picture's clock alone, are no time lost, and what picture and sound both
jump over in an MPEG stream (steps over 9 s) is taken out of both. Where a
picture ends after its sound, as the top rung's header says them, both of the
source's are listed, and it may end after its sound by as much as the source's
picture clock ends after its sound clock. Sound the source lacks in its middle,
its two clocks still ending together, excuses nothing: ffmpeg closes that gap,
and the picture would run behind. Where a clock of an MPEG stream is set back
(recordings, or files, joined), it is read in the file's order with the steps
back added up, picture and sound alike, and one time far from those on both
sides of it is left out. An ordinary title costs no read of the source for
either.

A part at the end that is zeros comes of a file that never got all of its
bytes: its size is there, from some place on they never arrived. Fonts, an
index or null packets at an end are no zeros: 64 KiB are looked at in three
places of the part, and one byte that is not zero says nothing is amiss. So
an end of noise passes. It is asked before a title is called done for a
header that says more. A TS's length is taken from what can be read, so it is
asked too of a run that came out whole and says its reader lost its place
(`could not find sync byte`, `invalid as first byte of an EBML number`). A
damaged stretch the reader goes past is not this: a TS is listed past one of
any length, as ffmpeg reads it.

A GPU run that comes out short is made again on the CPU first, as any GPU
run that fails.

A copy that is read through ([The read-through](#the-read-through)) is
judged the same way by the frames read; where the temporary folder they are
printed to takes no more, the print says nothing of how far the read came,
and the title counts as not read whole. A copy that needs no read-through
is not read here: the packager reads it. A damaged picture in the middle of
a title whose output reaches the source's end is no matter of length: it is
what the read-through makes of it. A file whose header says no more than
it holds cannot be told from a shorter title: a cut MPEG-TS, which has no
header to say more, or a cut AVI, whose length ffmpeg takes from what is
there. Both are made as far as they go.

## Redelivered and retried events

The transcode step is finished when it is `done`, `not_applicable` (the
source needs no encode) or `skipped`. An `analyzed` event for an item
whose step has finished — a redelivery after a crash, a duplicate — runs
nothing: no probe, no encode, no step write. It only passes the chain on
(`transcoded`), so a packager that missed the first event recovers.

The catalog retries a failed or silent transcode by sending its
`analyzed` event again, marked `"status": "retry"`. A retry whose step
has finished since — a long run the catalog's reaper took for dead that
reported done after all — runs nothing. While the `package` step is still
`pending` it passes the chain on (the finished run may not have got its
event to the broker before a restart); once the packager has the work it
is acked with one log line (`transcoder.retry.already_finished`) and
nothing else. Any other retry runs the transcode as usual.

## Inbox

Where the handoff goes depends on the catalog's library layout, which
the worker record says:

| Layout | Worker record | Item | Extra |
| --- | --- | --- | --- |
| v2 | carries `library` | `library.inboxDir`, `<work root>/inbox/<itemId>/` | `library.inboxDir`, `<work root>/inbox/extra-<extraId>/` |
| legacy | no `library` (or `null`) | `{PACKAGES_ROOT}/_inbox/<itemId>/` | `{PACKAGES_ROOT}/_inbox/extra-<extraId>/` |

On the v2 layout the catalog decides the path and the packager reads it
back from the same record; the transcoder computes none. It empties the
inbox before it writes, so it takes `inboxDir` only in the shape the
catalog's contract gives it: an absolute path without `..` that ends in
`inbox/<itemId>` (`inbox/extra-<extraId>` for an extra). A v2 record
without such an inbox, or whose `library.contract` is not `1`, fails the
transcode step with the reason and sends no event. It never falls back
to the legacy inbox, where a v2 packager would not look. The inbox must
be writable in the pod: mount the whole share once at `/var/lib/katalog`,
as the platform chart does.

**The store.** The folder two above an item's inbox is the handoff's
store: `PACKAGES_ROOT` on the legacy layout, the work root on v2. Where
it is not there, the transcoder makes it only if the folder above it is
there and holds something. An empty folder, or none, is what the mount
point of a share that is gone looks like: nothing is made in it, and the
title waits as for [a storage that fails](#a-source-the-storage-fails-and-a-file-that-ends-early),
without count (`transcoder.storage.waiting`, `folder missing:
/var/lib/katalog/packages (check the mount: /var/lib/katalog is empty or
not there)`). It is asked before a run, and again before a run records a
failure: a source that went with the share is no missing file. Below the
store folders are made one level at a time, never with parents.

A new volume that holds something, the originals, say, needs nothing made
by hand: the first run with a handoff to write makes the store (on v2
the catalog makes the work tree itself when it starts). Only a volume that is mounted, is
the right one and holds nothing at all does: make the store's folder on it
once, writable for the workers' user. Where the store is itself the mount
point, as in `k8s/deployment.yaml`, a share that is gone can't be told from
a new one. With the originals' share alone gone, a title fails with
`source file missing`.

An encode is written to a folder in the inbox, `first/`; one made again
([The read-through](#the-read-through)) to `again/`. Once the title is settled
the lower rungs are moved into the inbox, the contract is written beside them,
and `prepared.mkv` is moved last, for a packager takes it alone for a whole
handoff. So wherever a run is killed, no `prepared.mkv` lies there without its
contract; a contract whose `prepared.mkv` is not there yet is refused, and the
title, whose event was never sent, is made again.

## Rendition contract (transcoder → packager)

Per item, in its [inbox](#inbox):

| File | Content |
| --- | --- |
| `prepared.mkv` | v0 when v0 is encoded: video + every audio track + every Matroska-copyable subtitle track, copied verbatim; an MP4's text captions (`mov_text`) as SubRip |
| `v1.mkv`, `v2.mkv`, … | lower rungs, video only |
| `renditions.json` | the manifest below (atomic rename), written after the lower rungs and before `prepared.mkv`, which comes **last** |

```json
{
  "version": 1,
  "segmentSeconds": 6,
  "keyframes": "source",
  "timestampOffset": 0.021,
  "backend": "nvenc",
  "source": {"codec": "hevc", "width": 1920, "height": 1080, "frameRate": "24000/1001", "hdr": false,
             "durationMs": 5400000, "bitRate": 9800000, "sizeBytes": 6615000000,
             "qh1": "sha256:5f0c…"},
  "video": [
    {"id": "v0", "label": "source", "file": null, "mode": "copy", "codec": "hevc",
     "encoder": "copy", "width": 1920, "height": 1080, "hdr": false, "bitrateBps": null,
     "maxrateBps": null, "videoStart": 0.021, "carries": ["video", "audio", "subtitles"]},
    {"id": "v1", "label": "720p", "file": "v1.mkv", "mode": "encode", "codec": "h264",
     "encoder": "h264_nvenc", "width": 1280, "height": 720, "hdr": false,
     "bitrateBps": 2400000, "maxrateBps": 3000000, "videoStart": 0.021, "carries": ["video"]}
  ],
  "scan": {"found": "progressive", "judgedBy": "pictures", "fieldOrder": "progressive",
           "done": "none", "order": null, "orderBy": null, "orderSeen": false,
           "frameRate": "24000/1001", "filter": null, "idet": {"frames": 1000, "...": "..."},
           "verified": {"ok": true, "why": null, "sampleDone": "none",
                        "sampleFound": "progressive", "frames": 129470, "complete": true,
                        "...": "..."}}
}
```

- Rungs are ordered largest first. **v0 carries the audio and subtitle
  tracks**, from `prepared.mkv` or, when `"file": null`, from the item's
  original source (a stream copy, nothing written).
- A `"mode": "copy"` rung with a file of its own (`"encoder": "copy"`) is
  the original's video as the transcoder wrote it into the inbox, as it
  is but for what it drops: a Dolby Vision 7 source's enhancement layer
  and RPU ([Dolby Vision 7](#dolby-vision-7)). It keeps the original's
  frames, keyframes and timestamps on the shared timeline, like every
  file in the inbox.
- `source` is the source as probed: ffprobe's codec name, the coded size,
  and the container's duration and overall bit rate (bit/s, `null` when
  ffprobe has none). The packager forwards it to the catalog, which keeps
  it as the title's source asset. `durationMs` and `bitRate` are new; a
  packager that doesn't know them ignores them.
- `source.sizeBytes` and `source.qh1` name the file the run read, as it
  was before anything read it: its size, and the quick hash the catalog
  takes of a file (sha256 of the first 64 KiB, the last 64 KiB of a file
  larger than that, and the size as a big-endian uint64). The packager
  refuses a handoff that names another file than the title has by then, and
  keeps these two keys from the catalog. A file that is gone, or whose
  size, modification time or quick hash changed, by the end of the encode fails
  the step, and nothing is handed off.
- **Keyframes** are identical on every encoded rung. `interval`: an IDR
  every `segmentSeconds`, so every segment is exactly that long.
  `source`: a stream-copied rung keeps the source's keyframes, so the
  encoded rungs get IDRs on exactly those frames and nowhere else. Either
  way the packager, segmenting at `segmentSeconds`, cuts all rungs at the
  same instants. `SEGMENT_SECONDS` must match the packager; the packager
  reads it back from this file.
- `scan` is what the package's video is as far as fields go, for the
  package's record: what the source was `found` to be (`fields`, `film`,
  `telecine`, `mixed`, `progressive`, `unexamined`, `unknown`,
  `field-pictures`; `progressive` only for a whole title read through) and by
  what (`judgedBy`: `pictures`, `mark`, `bitstream` or `failed`, its
  `fieldOrder`), what was `done` — `inverse-telecine`, `progressive`,
  `deinterlaced-field` (these three say the package lost nothing to its
  fields, each only once the whole title is read through),
  `deinterlaced-frame`, `field-matched`, `fields-kept`, `fields-left`,
  `unexamined` or `none` —,
  the field `order` taken, what named it (`orderBy`; both `null` where
  nothing names an order) and whether idet saw it
  (`orderSeen`), the package's `frameRate` (a deinterlace's output rate), the
  `filter`, idet's counts of the sample (`idet`) and what the read-through
  of the whole title found (`verified`); see [Fields](#fields). New; a packager that doesn't know it
  ignores it.
- **Timestamps**: every inbox file is on the source timeline shifted by
  `timestampOffset`, frame for frame (the shift ffmpeg applies to start
  at zero, kept exact via `-enc_time_base demux`). The packager remuxes
  with `-copyts` and shifts the original by the same offset.
- **Compatibility**: no `renditions.json` and no `prepared.mkv` means
  "package the original" (a copyable HEVC source on the default ladder),
  exactly as before. A copy has a `renditions.json`, every rung
  `"file": null`, where its `scan` has something to say: whole frames
  marked as fields (`progressive`), HEVC field pictures (`fields-kept`),
  fields left as they are (`fields-left`: in both orders with no mark, too
  few to make the source over, in a strip of the picture alone, or titles that
  roll) and a source nothing could be told of
  (`unexamined`). So only whole frames without a mark of fields go without
  a record. `prepared.mkv` keeps its name, so an older packager still
  packages v0 of a single-rendition item. Turn on a ladder only once the
  packager reads `renditions.json`.

## Ladder

`LADDER` is a comma-separated list of rungs:
`<source|NNNp>[:<hevc|h264>][:<maxrate>]`, e.g. `source,720p,480p` or
`source,720p:h264:2500k`.

- Default codec: `source` → HEVC (the catalog rule: HEVC sources are never
  re-encoded), scaled rungs → H.264 (decodes everywhere).
- A codec the ladder names is a requirement. A source-size HEVC rung
  whose codec is left to the default lets the CPU rule
  ([Encoders](#encoders)) pass a browser-friendly H.264 source through;
  a named one (`source:hevc`) never does.
- A rung fits the source into its 16:9 box (`720p` = 1280×720, so a
  2.39:1 film becomes 1280×536). It **never upscales**: a box the source
  already fits in collapses to source size. Duplicates (same size and
  codec) are dropped.
- Caps per rung (VBV maxrate, capped CRF/CQ): H.264 1080p 6, 720p 3,
  540p 2, 480p 1.5, 360p 0.8 Mbit/s; HEVC 720p 2.5, 480p 1.2. A
  source-size HEVC encode takes the cap of the item's kind and bucket
  ([Caps](#caps)); a maxrate the ladder names wins over both.
- HDR sources: H.264 rungs are tone-mapped to SDR BT.709; HEVC rungs stay
  10-bit HDR. Any source above 8 bits gets Main 10 HEVC rungs
  ([Sources](#sources)).

**Default: empty `LADDER` = one rendition per item**, exactly as before,
so an existing install does not grow its storage. Opt in per install. The
lean choice is `LADDER=source,720p`: one H.264 720p rung next to the HEVC
top rung, for devices that cannot decode HEVC. Players do not adapt
between codecs, so serve each client only the variants it can decode.

### HEVC only

`LADDER=source:hevc` makes every package HEVC only: one rendition at the
source's own size, and no H.264 rung.

| Source | The package's video |
| --- | --- |
| HEVC Main or Main 10, 4:2:0 (SDR, HDR, Dolby Vision 8.x), within its [cap](#caps) | the source's, copied: `not_applicable`, no handoff |
| the same, above its cap (or a movie file above 15 GiB) | one HEVC encode at its size, maxrate = the cap |
| HEVC 4:2:2, 4:4:4 or 12-bit | one HEVC encode at its size, 4:2:0 |
| H.264 of any profile, browser-friendly included | one HEVC encode at its size |
| VP9, AV1, MPEG-2, VC-1, … | one HEVC encode at its size |
| Dolby Vision 5 | one HEVC Main 10 encode at its size of the picture reshaped to HDR10; without a Vulkan device, none: the step fails ([Dolby Vision 5](#dolby-vision-5)) |
| Dolby Vision 7 | its HDR10 base layer: within its cap copied without the enhancement layer and the RPU (`prepared.mkv`, a copy the transcoder writes), above it one HEVC Main 10 encode of it at its size ([Dolby Vision 7](#dolby-vision-7)) |
| any of these that may hold fields, as its pictures show it | one HEVC encode at its size: video deinterlaced (at its frame rate by default), a film field-matched to its own frames, film and video field-matched where it can be ([Fields](#fields)) |

Every encode in this table is capped at the cap of the item's kind and
bucket, and keeps the closed captions carried in the video.

The encode is `hevc_nvenc`, or `libx265` on a host without NVENC. With
NVENC, `source:hevc` plans exactly as an empty `LADDER`; without it, the
named codec keeps the CPU rule from passing H.264 through, so a CPU host
pays a libx265 encode (hours) for every H.264 title. A source above 8
bits is encoded Main 10, HDR as HDR and SDR as SDR; an 8-bit one Main
([Sources](#sources)). A device that cannot decode HEVC relies on the
streaming side transcoding the package on the fly.

On the platform chart, `pipeline.ladder: "source:hevc"` sets it (the
chart passes `pipeline.ladder` as `LADDER`). The extras' value is the
same, `EXTRA_LADDER=source:hevc`; [Extras](#extras) says when to set it.

## Sources

What becomes of a source's video, on every ladder:

- **HEVC is copied only when every HEVC device decodes it**: ffprobe's
  `Main` or `Main 10`, 4:2:0, at most 10 bits. Any other HEVC — Rext's
  4:2:2 or 4:4:4, 12-bit, SCC — is re-encoded to 4:2:0 at its own size
  (`hevc_not_copyable:4:2:2` and the like in the plan).
- **An HEVC encode keeps the bit depth.** A source with more than 8 bits
  (High 10 H.264, 10-bit VP9 or AV1, 12-bit HEVC, ProRes, …) is encoded
  Main 10, `yuv420p10le` into libx265 and `p010le` into NVENC: HDR stays
  HDR, and SDR stays SDR with its colour tags (BT.2020 SDR stays BT.2020
  SDR: the encode writes the tags of the decoded frames). An 8-bit source
  is encoded Main. Originals are deleted once packaged, so a 10-bit source
  dropped to 8 bits would be lost for good. H.264 rungs are 8-bit; an HDR
  source's are tone-mapped.
- **Dolby Vision** is packaged as its base layer when other devices play
  that, as its HDR10 base layer alone when it is profile 7, reshaped to
  HDR10 when it is profile 5, and refused otherwise:

| Dolby Vision | Base layer | What happens |
| --- | --- | --- |
| 8.1, 8.2, 8.4 | HDR10, SDR, HLG | the base layer's rules: HEVC Main 10 is copied, as before |
| 4, 9, 10.1, 10.2, 10.4 | SDR, HDR10 or HLG | the base layer's rules |
| 5 | none (IPT-PQ-c2 pictures) | reshaped to HDR10 and encoded ([Dolby Vision 5](#dolby-vision-5)); without a Vulkan device, the step fails |
| 7 | HDR10 (PQ), with an enhancement layer | the base layer alone, the enhancement layer and the RPU dropped: copied within its cap, encoded above it ([Dolby Vision 7](#dolby-vision-7)); a stream not tagged PQ fails the step |
| a base layer of compatibility 0 (10.0, …), or a `dvh1` / `dvhe` / `dav1` sample entry without a record | none | the step fails |

A refused source fails the transcode step with the reason, e.g. `Dolby
Vision profile 8.0 needs a tone-mapping encode; kept the original`.
Nothing is encoded or handed off (an older run's handoff is removed),
and no event goes. The title stays unpackaged, so its original is never
retired: it waits for a tone-mapping encode. The profile comes from the
stream's configuration record (ffprobe's side data `DOVI configuration
record`), else from its sample entry.

- **Closed captions** (EIA/CEA-608/708) carried in the video, as A53 SEI
  or user data, stay in every encode: each encoded rung is given
  `-a53cc 1`, which libx265 needs since ffmpeg 7.1 (it defaults to off).
  A copy keeps them as they are. Through the fields chains, pair for pair:
  [Closed captions](#closed-captions).
- **HDR10 static metadata** (the mastering display and the content light
  level, SMPTE ST 2086 and MaxCLL / MaxFALL): a copy keeps it as it is, in
  its container and in its SEI. Every encode's MKV carries the source's
  values in its track's `Colour` element (`MasteringMetadata`, `MaxCLL`,
  `MaxFALL`): ffmpeg hands the source's on to the encode, and its Matroska
  muxer writes them. A libx265 encode writes them into its bitstream as
  well, as the two SEI messages. An NVENC encode's bitstream carries
  neither: ffmpeg 7.1's `hevc_nvenc` writes no SEI but closed captions
  (ITU-T T.35), timecodes and, with `-udu_sei`, user data unregistered,
  and no bitstream filter of 7.1 adds one. The NVENC fields for the two
  (`outputMasteringDisplay`, `outputMaxCll`) came with NVENC SDK 13.0
  (a driver from 570 on), which ffmpeg uses from 8.0, built against it.
  The packager writes the `mdcv` and `clli` boxes of every HDR10 rendition
  from the original's values.

### Dolby Vision 7

Profile 7 is a UHD Blu-ray's dual layer in one track: an HDR10 base layer
(PQ, BT.2020, the disc's HDR10 picture), an enhancement layer in NAL units
of type 63, and the RPU in units of type 62. The base layer needs no
tone-mapping, and Dolby Vision 7 plays on no streaming device as it is, so
the package is the base layer alone, as HDR10, under the
[caps](#caps) of any HEVC source:

- **Within its cap**, a copy: not the original, which the packager would
  take with both layers, but a copy the transcoder writes into
  `prepared.mkv`, every audio and subtitle track beside it, as an encoded
  v0 has them. Its video is the original's stream copied through
  `-bsf:v filter_units=remove_types=62|63,dovi_rpu=strip=1`: every unit of
  the enhancement layer and the RPU dropped, the configuration record too,
  and everything else as it was, the base layer's SEI (its HDR10 static
  metadata) among it, its frames, keyframes and timestamps. Nothing is
  decoded. In the contract it is `"mode": "copy"`, `"encoder": "copy"`,
  with its file. A ladder's other rungs are encoded beside it in the same
  run, on its keyframes.
- **Above its cap**, one HEVC Main 10 encode of the base layer at its size,
  as for HDR10 (on the GPU where [GPU decoding](#gpu-decoding) serves it):
  the decoders read no unit of type 63, and no encoder here writes an RPU
  or a record.

The record is the one judge, whatever compatibility it names; a stream it
calls profile 7 that is not tagged PQ fails the step (`Dolby Vision
profile 7 without a PQ base layer needs a tone-mapping encode; kept the
original`). The cap is judged on the source's video as it is, the
enhancement layer included.

It fails closed as profile 5 does: after the run, before anything is
renamed into place, every output must be tagged HDR10 (BT.709 for a
tone-mapped H.264 rung), carry no Dolby Vision record, and, if HEVC,
carry no unit of type 62 or 63 in its first 8 frames; else the step fails
(`Dolby Vision 7 to its HDR10 base layer: v0 still carries NAL units of
type 62 and 63; nothing handed off`). The step's details say
`base_layer=dolby_vision_7:hdr10` (and `decode=none` for the copy alone),
and `transcoder.item.dolby_vision` logs the profile and its rungs' modes.

Profile 8 keeps its RPU, which belongs to the base layer it ships with: an
8.1 within its cap is the original's own stream, Dolby Vision and all, as
before; an encode of it carries neither the RPU nor the record.

### Dolby Vision 5

Profile 5 has no base layer other devices play: its pictures are
IPT-PQ-c2, and its colour tags say nothing (a web release's transfer is
unset). Each frame's RPU says how to reshape the picture, and ffmpeg's
HEVC decoder hands it on with the frame. A source whose configuration
record says profile 5 is therefore never copied: every rung is encoded
from the picture libplacebo reshapes to HDR10, once per source, before
the split:

```
-init_hw_device vulkan=vk:<index> -filter_hw_device vk
[0:v]format=yuv420p10le,hwupload,
     libplacebo=apply_dolbyvision=1:colorspace=bt2020nc:color_primaries=bt2020
                :color_trc=smpte2084:range=tv
                :tonemapping=clip:peak_detect=0:contrast_recovery=0
                :extra_opts=tone_map_metadata=none:format=p010le,
     hwdownload,format=p010le
```

The frames go up to the Vulkan device from system memory (ffmpeg 7.1's
`hwupload` takes no CUDA frames) and come back down 10-bit, in what the
top rung's encoder takes: `p010le` for NVENC, `yuv420p10le` for libx265.

The picture is the one the RPU composes, as it is: libplacebo's tone
mapping is off (`tonemapping=clip`, `peak_detect=0`, `contrast_recovery=0`,
`tone_map_metadata=none`). At its defaults libplacebo maps the composed
picture once more, from the RPU's black (`source_min_pq`) and scene peak
(its L1 block) to a display of 10,000 nits and no black, although PQ holds
the picture as it is. A profile 5 test picture then came out darker than
its RPU composes it, by 11 10-bit codes at 0.1 nits, 8 at 5 nits and 5 at
90 nits, and clipped above the L1 peak; with it off, every patch came out
within 1.5 codes of the composition as ETSI GS CCM 001 defines it.
The rungs are those of an HDR10 source: HEVC Main 10 with HDR10's tags
named on the encoder (BT.2020, PQ, BT.2020 non-constant, limited range),
H.264 rungs tone-mapped to BT.709, the caps as for any HEVC encode. The
package carries no Dolby Vision (no record, no RPU) and no static HDR10
metadata: ffmpeg 7.1's libplacebo filter writes no mastering display or
light level, and NVENC writes no such SEI (Sources, HDR10 static
metadata).

It fails closed. The step fails with the reason, nothing is handed off,
and the original is kept, when:

| When | The step's error |
| --- | --- |
| the host has no Vulkan device (the startup preflight) | `Dolby Vision profile 5 is reshaped to HDR10 on a Vulkan device, and this host has none (Vulkan loader 1.3.204: Instance creation failure: VK_ERROR_INCOMPATIBLE_DRIVER); kept the original` |
| one of the first 8 decoded frames carries no RPU | `Dolby Vision profile 5: 0 of the first 8 decoded frames carry the RPU that libplacebo reshapes them with; kept the original` |
| the decoder could not read an RPU during the encode (`Error parsing DOVI NAL unit`) | `Dolby Vision to HDR10: the decoder could not read the Dolby Vision RPU of some frames (…); nothing handed off` |
| an output is not tagged HDR10, limited range (BT.709 for an H.264 rung), or claims Dolby Vision | `Dolby Vision to HDR10: v0 came out as …, not bt2020/smpte2084/bt2020nc/tv; nothing handed off` |

At startup the preflight runs one generated frame through that chain and
logs one line, `transcoder.vulkan.preflight`: `ok`, the Vulkan loader's
version as the loader reports it (`loader`), the `device`, and when
there is none the `error`, with the loader's own messages (the preflight
runs with `VK_LOADER_DEBUG=error,warn`). A software Vulkan device
(Mesa's lavapipe) counts as none: the reshaping runs on a GPU. Each
reshaped item logs `transcoder.item.dolby_vision`, and its step details
say `reshape=dolby_vision_5:hdr10`.

The container needs a Vulkan loader new enough for the driver's ICD, the X11
libraries that `libGLX_nvidia`, the library the NVIDIA ICD names, links
against (`libx11-6`, `libxext6`), glvnd (`libglvnd0`, `libegl1`, `libgl1`,
`libglx0`), and `NVIDIA_DRIVER_CAPABILITIES=all`, for the NVIDIA container
toolkit to mount the driver's Vulkan and EGL libraries, its ICD manifest and
its EGL vendor file. Without glvnd the driver loads but declines to create an
instance. The image has all of it: its loader is built from Khronos's sources
(`VULKAN_SDK_TAG`, a 1.4 release). A host without a GPU has no device, and
its profile 5 sources fail their step.

## Fields

Older video is often coded in fields: every frame holds two half pictures of
two moments, which show as a comb on a screen that draws whole frames. In
short, for whoever runs it:

**What happens to a title.** Five short samples of it are read first.

| The title is | Its package |
| --- | --- |
| whole frames | the same frames, none softened |
| video in fields throughout | deinterlaced |
| a film in fields | its frames put back together |
| a mix, or in doubt | only what is surely combed is deinterlaced; the rest is left as it is, and said |

While an encode runs, every frame is read as well. Where a part of the title is
something else than the samples said, the title is encoded a second time, once
at the most. No original is removed for any of it.

**What `found` means** (`scan.found` in the package's record):

| `found` | The title |
| --- | --- |
| `progressive` | whole frames: all of it was read, and no fields were seen |
| `fields` | video in fields, now deinterlaced |
| `film`, `telecine` | a film in fields, now whole frames |
| `mixed` | fields in a part of it, or what looks like them (end credits that roll). Where the picture combs in the player, this is the title to look at |
| `field-pictures` | HEVC that codes each field as a picture of its own: copied as it is |
| `unknown`, `unexamined` | not read, not read to its end, or nothing to be seen in it. No error |
| no `scan` | copied; its samples were whole frames |

**When to set `READ_THROUGH=off`.** It is `on`, and with libx265 it costs 3 to
13 % at an everyday preset: leave it. Set it to `off` where a quick encoder
(NVENC) waits for the CPU and speed counts for more, or where the temporary
folder has no room for its files (some 650 MB for a long film). Then a part in
fields between the five samples goes unseen and stays combed, a 3:2 film comes
out at 29.97 frames, and no title is found `progressive`.

The rest of this chapter is how that is decided, and where it fails.

The master is progressive, and the goal is a package that plays without
combing and is never worse than weaving its fields would have been: no
moment of the source dropped where a field-rate or field-matched chain keeps
it, and frames dropped only where they were duplicates. A source that may
hold fields, in an order something names, is never copied, whatever its
codec: it is encoded, and made progressive at the start of its filter chain,
before the split and every rung's scale and format, from frames the CPU
decodes (it is never decoded on the GPU). Where nothing names an order, the
order is not guessed, and the source is left as it is. What it holds is
judged by its pictures, not by its mark: ffprobe's field order is the first
picture's, or what a muxer wrote.

No word of the record decides an original's fate (ADR-0015): neither
`scan.done` nor `scan.found` lets one go. The record is kept honest for the
people and rules that read it, so fields must be found wherever they are
([What is found, and where](#what-is-found-and-where)): `found` says
`progressive` only for a whole title read through, the whole frame, with
nothing seen and nothing hidden.

A sample of the source chooses the chain. Where the chain's word says the
package lost nothing to its fields (`inverse-telecine`, `progressive`,
`deinterlaced-field`), or the sample found no fields in a source that is
encoded (`none`), or too few to do anything about (`fields-left`), or video
that is deinterlaced at its frame rate (`deinterlaced-frame`), the encode
reads the whole title through, every frame of the source and of its output,
and the word stands only where nothing in it says otherwise, with no part left
unread and no failure anywhere ([The read-through](#the-read-through)).
Elsewhere the record says what was seen, and a title with a part that is surely
in fields, or one its chain was wrong for, is made again with the chain that
is safe for what it holds.

| The sample shows | The chain | Frame rate | `scan.done` |
| --- | --- | --- | --- |
| video in fields throughout | `bwdif=mode=send_frame:parity=<order>:deint=all`, one frame of every two fields (`DEINTERLACE=frame`, the default) | 25 or 29.97 | `deinterlaced-frame`, read through |
| the same, `DEINTERLACE=field`, in the order idet saw | `bwdif=mode=send_field:parity=<order>:deint=all`, one frame a field | 50 or 59.94 | `deinterlaced-field`, read through |
| a 3:2 film at 29.97 or 30 whose cadence holds in every block, no whole window beside it | the field-matched chain (below), the frames put on the grid of their times (below), then `decimate=dupthresh=4`, the closed captions carried around it ([Closed captions](#closed-captions)); kept only where every frame it dropped was a near-duplicate | 23.976 or 24 | `inverse-telecine`, read through |
| a film at its own rate (2:2, shifted by a field), no repeated fields, mostly determined | the field-matched chain | the source's | `inverse-telecine`, read through |
| film and video mixed; a film whose cadence breaks, repeats fields, has whole parts or is mostly undetermined | the field-matched chain | the source's | `field-matched` |
| whole frames, marked as fields | none: copied where its codec allows (read through once), else encoded with `setfield=prog` | the source's | `progressive`, read through |
| whole frames, marked progressive or not marked | as before (`setfield=prog` where not marked) | the source's | `none`, an encode read through |
| fields in one order too few to make a source marked progressive (or not marked) over; whole frames with fields in a strip of the picture alone (a ticker over a film), whatever the mark; whole frames that comb by chance (titles that roll) without a mark of fields | as before, its fields left woven | the source's | `fields-left` (found `mixed`), an encode read through |
| more than 8 bits a sample, in fields in every window: video, film | `bwdif=mode=send_frame:parity=<order>:deint=all` (video at the field rate where that is set and idet saw the order) | the source's | `deinterlaced-frame` (`deinterlaced-field`) |
| whole frames in every window, a part in fields between them (the read-through found it) | made again with the marked chain (below) | the source's | `deinterlaced-frame` (found `mixed`) |
| more than 8 bits a sample, whole frames beside fields, or nothing the pictures can tell | the marked chain | the source's | `deinterlaced-frame` |
| HEVC field pictures (below) | none: copied as before | the field rate, half as tall | `fields-kept` |
| nothing the pictures can tell, or nothing read, where the mark names an order | the field-matched chain | the source's | `unexamined` |
| fields, or nothing to tell, where neither idet nor the mark names an order | none that takes one: as before, its frames left as they are | the source's | `fields-left` (fields seen), `unexamined` |

The field-matched chain is `fieldmatch=order=<order>:combmatch=full`, then
`bwdif=mode=send_frame:parity=<order>:deint=interlaced` (the frames
fieldmatch marks still combed: a lone orphan field after a cut), then
`idet=intl_thres=1.25` and a second such `bwdif` (the frames idet finds
still combed: fieldmatch's own marks miss most of a soft picture's video).
idet's own threshold, 1.04, calls whole frames of a moving film combed by
chance, and `bwdif` then rebuilt them from one field: on made films up to
235 frames of 240. At 1.25 it calls none; the price is titles in fields over
a film, left combed in 69 frames of 240 (`mixed`, field-matched, never found
progressive). Whole frames pass through as they are but where `fieldmatch`
itself marks one (the finest detail); a 3:2 film comes out at 29.97, every
film frame kept and one in five shown twice (a little judder, nothing lost).

**A decimated film keeps its picture's times.** `decimate` numbers the frames
it keeps by count, so a gap in the picture's times (a recording with
drop-outs, a clock that jumps) would be gone after it, the sound, copied, late
by its length from there on. So the frames go onto the grid of the source's
rate first: each takes the slot after the one before it while its time is
within three quarters of a slot of that, else the slot of its time
(`setpts`), and `fps` shows the frame before over a gap. The rungs stay at a
steady 23.976 or 24, their keyframes on the grid; a frame that is lost is one
slot held, a time that falls back drops frames up to it, and a recording
begun inside a group of pictures shows its first decoded picture from the
video's first time. A film without any of that passes as it is. The other
chains keep the frames' own times, as does a plain encode: a gap stays a gap.
A package whose frames had a gap is no proof of the original (`verified.ok`
false).

**A jump of an MPEG stream's clock.** ffmpeg keeps one correction of the
times for the input file and adds it to every stream of it. It takes a step of
more than 10 s forward, or of more than 0.1 s back, for a jump of the clock,
and closes it. A jump picture and sound both make is closed once; one of more
than 10 s that one of them makes alone is taken back at the other's next
packet. The frame a forward jump is met at keeps its own time, far ahead of
all that follow: every encode of an MPEG stream leaves that one frame out
ahead of all else (`select`), else a deinterlace would drop every frame behind
it, and the grid above would do the same.

A sound clock set back by 0.1 to 10 s, the picture's not with it, moves the
picture's times on by as much, and on the grid the picture would be late to
the end. So a decimated MPEG title's packets, the sound's with the picture's,
are listed once its run has ended (the read of the source that the
read-through makes anyway), and where the sound's clock is set back further
than the picture's, the title is made again with its frames counted, as
`decimate` numbers them: the sound's steps move nothing then, and a gap in the
picture's times is closed. Its two clocks contradict each other all the same:
set back by more than 0.15 s, its package is no proof ([Sound and
picture](#sound-and-picture)); by 0.1 to 0.15 s it may be one. A plain
encode keeps the times ffmpeg gives it, and the check above fails one that
would come out late.

`fieldmatch` reads 8 bits a sample: ffmpeg cuts a deeper picture down ahead of
it without a word, and the package's 10 bits would hold 8. So no source of
more than 8 bits takes that chain, nor `decimate` after it. Where every
window of its sample is in fields it is deinterlaced at the frame rate, a film
too, whose frames then come from one of their two fields each (half of its
lines). Where whole frames are among them, or may be, it takes the marked
chain: the end of the field-matched one alone, `idet=intl_thres=1.25` and
`bwdif` on the frames idet marks as combed, no other. A combed frame idet
misses stays combed; no whole frame is made from half of its lines. The
record says `deinterlaced-frame` either way, and `filter` which, beside what
was found (`film`, `telecine`, `mixed`, `unknown`).

**Whole frames are not softened.** Where the sample says whole frames, no
frame of the title is touched but those marked as combed, whatever its bits,
and only where the read-through found a whole part of it in fields: it is made
again with the marked chain, for `fieldmatch` marks every frame of a film under
a ticker in fields (the film 40 dB to its source then, against 51). What is
doubtful is written down, not repaired: found `mixed` or `unexamined`, the
package as made, the original kept.

### The record

`renditions.json`'s `scan` ([Rendition contract](#rendition-contract-transcoder--packager))
says what the pictures hold (`found`), what was done (`done`), and, where
the title was read through, what that found (`verified`: `ok`, `why`, what
the sample said, `sampleDone` and `sampleFound`, and the counts; what each
counts, of which stream, and the limit it is judged by:
`src/transcoder/renditions.py`). The
packager keeps the block in the package's manifest as it is. A title made
again keeps both: `done` is the word of the chain it was made again with,
`verified.ok` false beside it with the sample's word, and `found` what the
whole title showed (`mixed` where the sample saw whole frames only; `film`
for a 3:2 film with parts decimate would thin). A title the read-through did
not reach to its end (`verified.complete` false) is left as it was made,
`verified.ok` false beside its word; a decimated one is made again all the
same. A count that was not made is left out, never 0 or null: `seen` and
`blindRun` for a word that is not said of whole frames, all but `frames` for a
title read short, `matchedCombed` and its like of the sample where a window
was not read after `fieldmatch`. `scan.frameRate`
is the package's frame rate (25/1 at the frame rate of a 25-frame source,
50/1 at its field rate).

Its form, every key of it. A key is always written but where the last column
says that it is left out; `null` stands only where it is named.

| Key | Type | Holds | `null`, or left out |
| --- | --- | --- | --- |
| `found` | string | `progressive`, `fields`, `film`, `telecine`, `mixed`, `field-pictures`, `unknown`, `unexamined` | – |
| `judgedBy` | string | `pictures`, `mark`, `bitstream`, `failed` | – |
| `fieldOrder` | string or null | the source's mark, as ffprobe or its stored record says it: `progressive`, `tt`, `bb`, `tb`, `bt`, `unknown` | `null`: none |
| `done` | string | `none`, `progressive`, `inverse-telecine`, `deinterlaced-field`, `deinterlaced-frame`, `field-matched`, `fields-kept`, `fields-left`, `unexamined` | – |
| `order` | string or null | `tff`, `bff` | `null`: nothing names one |
| `orderBy` | string or null | `pictures`, `mark` | `null` with `order` |
| `orderSeen` | boolean | `idet` saw that order | – |
| `frameRate` | string | the package's, a fraction (`25/1`) | – |
| `filter` | string or null | the filters the pictures took | `null`: none |
| `idet` | object or null | the sample's counts, whole numbers (1,000 frames at the most) | `null`: no frame examined |
| `idet.frames`, `.tff`, `.bff`, `.progressive`, `.undetermined`, `.repeatedTop`, `.repeatedBottom`, `.cadenceBlocks`, `.otherBlocks`, `.blindBlocks` | number | | – |
| `idet.matchedCombed`, `.matchedDetermined`, `.matchedRun` | number | | left out: a window was not read after `fieldmatch` |
| `idet.windows` | object | `film`, `video`, `whole`, `unsure`, `detail`: how many of five | – |
| `verified` | object or null | the read-through | `null`: none ran |
| `verified.ok` | boolean | `sampleDone` stands, and the sound lies to the picture as in the source | – |
| `verified.why` | string or null | why it does not | `null`: it does |
| `verified.sampleDone`, `.sampleFound` | string | `done` and `found` as the sample alone said them (`mixed` for fields it left as they are; `progressive` for whole frames, which `found` says only of a title read whole) | – |
| `verified.complete` | boolean | every picture was read | – |
| `verified.frames` | number | source frames read | left out: none was |
| `verified.chunksInFields`, `.otherOrder`, `.offCadence`, `.repeats`, `.matchedUnsure`, `.combedOut`, `.combedOutRun` | number | | left out: too little was read to be judged |
| `verified.droppedDistinct`, `.uncertainCycles` | number | 0 where nothing was decimated | left out: the same, or decimate's drops were not read |
| `verified.seen`, `.blindRun` | number | | left out: the same, or the sample did not say whole frames |

### What is found, and where

`scan.found` says what the pictures hold, and no original's fate hangs on it
(ADR-0015): people and later rules read it, so it is honest.
`progressive` is written only where the whole title, the whole frame, was
read through with no failure and no stretch idet could not see, and nothing
was found. Every partial, missing or blind basis writes `unexamined`, or
`mixed` where something was seen. Each path, and the `found` it writes:

| Path | `scan.found` | On what evidence |
| --- | --- | --- |
| Not examined: taller than 1088 lines, or Dolby Vision, and not marked as fields | `unexamined` | the mark alone (`judgedBy: mark`) |
| The same, marked as fields | as any other source; `unknown`, `unexamined` and nothing done where its pictures tell nothing | the sample, and what follows for it below |
| A codec skipped (unmarked HEVC, AV1) | no such path: every source up to 1088 lines is examined, whatever its codec | – |
| The examination fails: no frame read, a window that times out, fails or reads short, no duration, no picture size, an HEVC field-pictures check that can't tell | `unknown` (`judgedBy: failed`) | nothing |
| The sample determines fewer than 50 frames | `unknown` (`judgedBy: mark`) | the sample |
| HEVC field pictures | `field-pictures` (`judgedBy: bitstream`) | `field_seq_flag` in the parameter sets, the first 5 s |
| Copy, marked progressive or not marked, whole frames by the sample | no `renditions.json`, so no scan | the sample; the package is the original's video bit for bit |
| Copy of whole frames marked as fields, read through, nothing seen | `progressive` | every frame: the middle, the whole frame and every strip of it |
| the same, a part of it surely in fields | `mixed`, made as an encode with the marked chain | the whole title |
| the same, anything less seen: short woven runs, one woven frame at each cut, titles that roll, the finest detail, fields in the margins or in a strip | `mixed`, the copy as it is | the whole title, the whole frame |
| the same, a stretch idet could not see, or not read to the end | `unexamined` | the whole title, or the sample |
| Encode, whole frames by the sample (`progressive` or `none`), read through, nothing seen | `progressive` | every source and output frame: the middle, the whole frame and every strip of it |
| the same, a part of it surely in fields | `mixed`, made again with the marked chain | the whole title |
| the same, anything less seen: short woven runs, one woven frame at each cut, titles that roll, the finest detail, fields in the margins or in a strip | `mixed`, the package as made (woven as its source) | the whole title, the whole frame |
| the same, a stretch idet could not see, or not read to the end (an empty or short print among it) | `unexamined` | the whole title, or the sample |
| Fields in one order too few to make it over, or in a strip of the picture alone, or titles that roll (`fields-left`), an encode read through | `mixed`, `verified.ok` false: the package as made; made again as above where a part of it is surely in fields | the sample, and the whole title |
| Read through is off (`READ_THROUGH=off`): whole frames encoded, or marked as fields and copied | `unexamined` | the sample |
| Fields, or nothing to tell, where nothing names an order: left as it is, copied or encoded | the sample's finding (`film`, `fields`, `mixed`, `unknown`) | the sample |
| Field-matched: film, film and video mixed, a film that can't be decimated | `film`, `mixed` | the sample (and the whole title, where it was made again) |
| Decimated: a 3:2 film | `telecine` | the sample; the whole title read through for decimate's drops |
| the same, refused (a distinct frame dropped, a drop no clear duplicate, the cadence broken, its drops not read) | `film`, made again field-matched | the whole title |
| Deinterlaced at the frame rate, read through | `fields` | the sample; the whole title read through |
| the same, whole frames or repeated fields in it | `mixed`, made again field-matched | the whole title |
| Deinterlaced at the field rate, read through | `fields` | the sample; the whole title read through |
| the same, whole frames or repeated fields in it | `mixed`, the package as made at the field rate (every moment kept) | the whole title |
| the same, a part in the other order | `fields`, made again at the frame rate | the whole title |
| Any of them made again, where that second encode failed | what the whole title showed; the first package, or the copy, stands with its own word, `verified.ok` false and `why` saying both | the whole title |

A copy of a source marked progressive, or not marked, whose sample is whole
frames is not read through: its package is the original's video bit for bit,
so what lies between the windows is in the package as it was; it has no
scan, and its record says nothing of fields.

### The examination

Before a source is planned, a sample of its frames goes through ffmpeg's
`idet`: the middle of the picture as the frames are and after `fieldmatch`
in either field order, the strips at both its sides, and strips over the
whole height; and `psnr` says whether a frame is the one before it moved, all
in one decode on the CPU (1,000 frames). It chooses the
chain. Each rule sits where made clips put it: those of
`tests/test_fields_real.py` (every moment of some of them numbered,
`tests/fieldcode.py`) and sets of clips drawn field by field, whose every
frame's truth is known (film in 3:2, 2:2 and shifted, 50i, 60i, whole frames,
mixes and titles; pans, slow moves, objects, stills, grain, fades, near
black; both orders, right, wrong and missing marks; 480, 576 and 1080 lines;
MPEG-2, H.264, HEVC and FFV1).

**What a combed frame is.** `idet` calls a frame TFF or BFF before it looks
at the frame's own lines: as soon as the lines fit the neighbouring frames
1.04 times worse in one field order than in the other. In a moving picture
whole frames differ by as much by chance (after `fieldmatch`, up to one film
frame in five), and which ones changes with the ffmpeg build. So every
frame is read twice more, as it is and upside down, by an `idet` that calls
no order and asks only whether the frame's own lines fit each other better
than they fit the neighbours'. A frame called TFF or BFF whose own lines
show it whole is whole. One exception: a slow video at a low bit rate has
fields so alike that its frames pass for whole, but `idet` calls the same
order for as long as the shot lasts, where chance falls both ways. So an
order that holds for 10 such frames in a row stands (made whole and film
frames: 4 at most; such a video's: 54 and more); after `fieldmatch` and in
an output, 30 (a slow film's: 16 at most).

| Rule | Value | Why there |
| --- | --- | --- |
| Examined | every source at most 1088 lines tall, whatever its mark or codec, but Dolby Vision; a taller one and Dolby Vision where they are marked as fields | ffprobe's mark is the first picture's: an MPEG-2 stream of 2 s of 25p, then 50i, reads progressive. Woven frames coded as progressive pictures read progressive, or nothing, in H.264, HEVC, VP9, AV1 and MPEG-4 alike. No format in fields is taller than 1080 lines and no Dolby Vision profile is interlaced: their mark is the container's mistake, which the pictures show, and where they tell nothing nothing is done to them; within its caps such a source is copied as any other |
| The mark | the stream's; a stored source record's (`sourceFieldOrder` in the worker record) where it gives one; where either says fields, the one that does | a copy of a source keeps its video bit for bit, but its fMP4 reads `unknown` where the source said `tb` |
| Where | 5 windows of 200 frames, from 10, 30, 50, 70 and 90 % of the video's duration (its own, where its stream says it) | a title's start is its logos and black; five places see a programme's parts. What lies between the windows the read-through sees |
| What of the picture | its middle: 10 % of the width off each side, 15 % of the height off the top and the bottom, the offsets in multiples of 4 lines | a broadcaster's logo in fields over a dark film frame is all idet sees of it: a made MPEG-2 film transfer reads 9 TFF frames of 157 determined uncropped and 0 cropped. A 2.39:1 film's letterbox bars in a 16:9 frame are 12.8 % of its height each. An offset of an odd line would make the top field the bottom one |
| Strips | all of the height too, in ten strips of 15 % of it, one every 10 %, the whole width, each by itself, by one plain `idet`. One is in fields where `idet` calls 15 of its frames in a row one way, or 100 of 200 (video it calls whole now and then) | idet sums over all the lines it is given: a ticker in fields of 8 % of the height under a film that pans or shakes leaves both the middle and the whole frame reading whole, every frame, wherever it runs, also where it lies half in the margin. In its strip it combs for as long as it moves (89 frames in a row and more). Strips a tenth apart hold a ticker of 5 % whole. Chance falls both ways, so a run needs no second reading: a strip of whole frames combs in 8 frames in a row at the most (whole titles that roll by two lines a frame: 13), and in 86 of 200. A pattern of the finest detail can comb for longer (ffmpeg's `testsrc2` at 1080 lines: 25 in a row): found `mixed`, nothing done to it |
| Each window | "whole" where fewer than 5 % of its determined frames (and 10) are combed, as they are and after fieldmatch (a short window, cut short by the end, whose few frames comb is blind); "detail" where they comb in both orders (under 80 % one way); "doubtful" where they comb by `idet`'s order alone (below); else "film" where fieldmatch leaves at most 5 % combed, never 5 in a row; "video" where every sign of it holds (below); "unsure" for anything else | a 3:2 film combs in 2 of 5 frames, whole frames in at most 1 %. Fields come in one order, fine detail misread as combing in both. Film after fieldmatch: at most about 2 % left combed, but 5 to 10 % of a small object's film and 6 to 23 % of an animation's on twos or threes (unsure, so mixed). Whole frames that comb only after fieldmatch are fields too dark to be seen as they are: unsure |
| A doubtful window | one that combs, but fewer than 5 % of its determined frames (and 10) comb by their own lines too, however long `idet` calls one order; or that repeats no fields in a 3:2 film's places, and never combs 5 in a row by them, or has under half of its frames determined, or whose strips at the sides (below) comb by their own lines, the same way, in fewer than half as many frames as the middle does; or in which half of the frames that comb are each the one before it moved up or down by 2 lines: what is left between the two, squared, under a sixteenth of what is between them unmoved. A frame that is the one before it shown again (25p in 50p, a pulldown's repeat) is not counted: under a sixteenth of what the frames around it differ by. Not video and not film: without a mark of fields and with no window in fields beside it the source is left as it is, `fields-left`, found `mixed`; beside a mark or such a window it counts as unsure, and neither its sides nor the moved frames are asked | end credits that roll by two lines a frame: `idet` calls one order in every frame, their own lines show 0 to 2 of 220 combed; titles that roll by half a line or a line: 151 of 220, never 3 in a row; in thin letters 20 to 80 of 200 are determined, up to 13 of them combed in a row. In some sizes of plain fonts their own lines comb as well, up to 200 of 200: but titles stand in the middle, and the sides comb in 17 of 200 at the most, a video's in 200. Sides that show nothing prove no fields. Credits that fill the width (three columns and more, legal text) comb at the sides too, those that roll exactly 2 lines a frame: there 199 of 200 frames are the one before moved, also in 10 bits, coded low or under grain of 8 levels (at most 0.04 left; of 14 levels 0.10, too much), where of video in fields none is (0.08 at the least, tilting by a line and a quarter a field). The lines are moved whole, at the picture's own size and depth: nothing is scaled. Video in fields: 28 in a row at the least on the made clips (a fade up from black), 600 where something moves throughout; a strobe's, 3 in a row, is doubtful |
| A video window | all of: at least 70 % of its frames combed; at least 70 % of the determined ones left so by fieldmatch; no 10 whole frames without a combed one between; no 3 repeated fields within 10 frames; the strips at its sides, 15 % of the middle's width each, combed in at least 60 % of their determined frames, where half of them are determined | deinterlacing rebuilds every frame from one field, so it is done only where nothing speaks for a film. Each figure is the worst window of the made videos found `fields`. Combed: 79 %, a 3:2 film crawling by 63 %. Left by fieldmatch: 70 %, a film shifted by a field 39 %. Whole in a row: 9. Repeats: 2 at cuts, a 3:2 part 4. Sides: 75 %, titles in fields over a 3:2 film 41 %, over whole frames 0 %. A slow video at a low bit rate falls short of them, loses nothing by it, and is `mixed` |
| Progressive | every window whole, and no strip in fields. A strip in fields beside whole windows: found `mixed`, `fields-left`, nothing deinterlaced (the film under a ticker would lose half of its lines), and an encode is read through for what lies between the windows | one window that is not whole frames rules it out, whatever the rest's share: a 50i part filling one window is 19 % of the sample. Windows that comb in both orders, and no fields in one: `unknown`, whatever the mark, never called whole; with a strip in fields or a doubtful window beside them: `mixed` |
| Made over, marked progressive or none | fields in one order in at least 20 % of the determined frames and 50 | the share chooses the processing: below it the source is left as it is, `fields-left`, found `mixed` |
| Video | every window that sees is video, the strips at the sides show it in one of them at least (titles in fields over a held picture show nothing there), and its repeats keep no 3:2 cadence over half the blocks that see one | a film body with credits in fields is whole windows and a video one, which would be deinterlaced whole, every film frame rebuilt from one field (about 1.1 dB): mixed instead. A telecined film under grain that fieldmatch could not put back still keeps its cadence over 75 % of its blocks: mixed |
| Film | every window that sees is film or whole, one at least film | whole windows are a film's frames whole already |
| Mixed | any other mix, a detail window among them | a film with a 60i tail or middle; film and 60i half and half |
| Telecine | a film at 29.97 or 30, compared as numbers (30000/1001, 2997/100 and an MP4's 7180812/239593 alike), whose 3:2 cadence holds in every 5-frame block idet sees a repeat in (at least 20), followed across cuts and held pictures, with no whole window beside it | the cadence's phase is a block's one top and one bottom repeated field; a block repeating one of the two at its place is on it (a held picture hides the other). A block whose every frame idet leaves undetermined (a held picture, a still) counts neither way, nor does a window's first block (idet sees no repeat in its first frame), nor a window's only pair in its last block (a window cut short by the end); a block of whole moving frames with no repeat (a part at 29.97p) is off, and so is a new phase after blind blocks (the cadence moved where idet saw nothing). One block off it (a cut after the pulldown) and decimate would drop a film frame there: the film is field-matched instead, every frame kept. Never at 25: decimated, it would come out at 20 |
| 2:2 film, `inverse-telecine` | at its own rate: no 3:2 block, repeated fields in at most 0.5 % of its frames, its sample at least 50 % determined | a euro pulldown repeats a field every 12 frames, 7 % of them; a slow object over a still in fields looks whole once matched, every second moment gone, its sample 22 % determined |
| Undecided | fewer than 50 frames determined, whatever the mark: the safe chain (where an order is named, below) and `unexamined` | a still in fields determines none of the frames idet reads |
| Failed | nothing read; a window whose run timed out, did not start, exited non-zero, or read fewer than its 200 frames before the end (near the end, fewer than all but a tenth of what is left, and two frames); no duration; a probe without the picture's size; an HEVC field-pictures check that could not tell: the safe chain (where an order is named, below) and `unexamined` | a failed window is no verdict on its part of the title, and without a duration only the start could be read |
| The field order | idet's, where 80 % of its TFF and BFF frames say one; else the mark's (`tt`, `tb` top first; `bb`, `bt` bottom first); else none. Never the frames' own flag | an unmarked stream's frames say bottom first by default. A field-rate deinterlace is made only in an order idet saw: in a wrong one it costs about 7.5 dB |
| No order | nothing that takes one is run: the source is left as it is, copied or encoded as any other, `unexamined` where the pictures could not tell and `fields-left` where fields were seen. A whole title read through in which idet sees one order is made again in it | an order is not guessed: in a wrong one the fields are put together and rebuilt from the wrong moments |

### The read-through

An encode whose sample's word says the package lost nothing to its fields
(`inverse-telecine`, `progressive`, `deinterlaced-field`), found no fields
(`none`, a source the sample read), too few to touch (`fields-left`) or video
to deinterlace at the frame rate (`deinterlaced-frame`, found `fields`) has
more branches in the same run, beside its filter graph or in it, each printed
to a file and sent to a null output (whole frames may be decoded on the GPU
for it, fields never: [GPU decoding](#gpu-decoding)):

- `idet` on the middle of every source frame as it is, of every frame after
  `fieldmatch` (a film's chain), and of every frame the fields chain makes,
  before the rungs are made of them: what decides the chain (whole frames go
  to the rungs as they are read, so one reading is both the source's and the
  output's);
- where the sample is whole frames (`progressive`, `none`, `fields-left`),
  `idet` on the strips at the middle's sides, and `psnr` of the middle against
  the frame before it, as it is and moved by 2 lines, which with the middle say
  whether a part is surely in fields; `idet` on the whole of every source
  frame, the margins the middle leaves out with it (a logo), and `blackframe`
  (98 % of its pixels black); and on each strip of it (a ticker): what decides
  whether `progressive` can be found;
- for a decimated film, `decimate=mixed=1` on the same frames as the encode's
  `decimate`, which drops a frame only in a cycle that holds a near-duplicate
  of the frame before it, and `scdet` for each frame's mean difference from
  the one before it. Both decimates take `dupthresh=4`: decimate's default,
  1.1, calls a 3:2 repeat a distinct frame where coding noise lifts it (on a
  made MPEG-2 film, repeats reach 1.15), where every frame on the made clips
  that decimate should not have dropped differs by 21 or more. The two
  measures are not one: in a cycle of near-alike frames (a slow flat pan)
  decimate and its twin drop alike, so a drop stands only where its frame
  differs from the one before it by under a quarter of the cycle's next
  least (`scdet`'s mean difference), or the cycle is still.

A copy of whole frames marked as fields is decoded once through for it (the
middle, the whole frame and the strips). It was read whole
(`verified.complete`) only where all of this holds:

- as many source frames as its video has packets, but for an open GOP's
  leading pictures, shown before the first keyframe, which a decoder may not
  give (16 at the most). A recording begun inside a group of pictures has more
  packets than that ahead of its first keyframe: it is not read whole, and is
  judged all the same, its pictures counted from that keyframe on. H.264 may
  code each field as a picture of its own, a packet each, half a frame apart:
  there two packets are a frame;
- no hole: no picture comes more than 1.75 frames after the one before it.
  So a source whose pictures come at no fixed rate is not called whole;
- the last picture ends where the video's length says, to half a second and a
  frame;
- of a decimated film, every frame read within 0.7 of a slot of its place on
  the grid of the source's rate (`verified.why`: `a gap or a jump in the
  picture's times at … s`): where one is not, a picture was held or dropped
  for its time, and the package is no copy of the original;
- as many output frames as the top rung has packets, and as many of each
  reading as of the others: a print that failed to write (a full disk) is
  short;
- no word from the decoder of a picture it could not read, or not whole, and
  none from the file's reader of an end before the end or bytes that are none
  of the file's (`ffmpeg.DECODE_ERRORS`).

Where it does not, `ok` is false too; the frames that were read still decide
whether the title is made again, if they are as many as the video has from its
first keyframe on, but for those 16. The word stands when:

| Word | The whole title must show |
| --- | --- |
| every word | every sound track in step with the picture, as in the source ([Sound and picture](#sound-and-picture)) |
| every word | every source frame read, every output frame read (the source's as many as the rate change makes them) |
| every word | no more combed output frames than 0.2 % of those determined (and 2), however far apart (whole frames: else found `mixed`, nothing made again) |
| every word but those of whole frames | never 2 of them in a row |
| `progressive`, `none` | no 2 frames in a row combed one way anywhere, the middle or the whole frame; no chunk of 200 source frames in fields, the middle or the whole frame; no strip of it in fields (15 frames in a row combed one way, or 100 of 200); else found `mixed`. No 50 frames in a row, not black, that `idet` leaves undetermined; else found `unexamined` (woven flat colour reads undetermined, and a stretch idet cannot see is no evidence) |
| `fields-left` beside whole frames | never: fields were seen. It is read through for what the sample did not see |
| `deinterlaced-field` | every chunk in fields combing in the order taken; nowhere 5 frames in a row the other way (else made again at the frame rate); and found `fields` only without 10 whole frames in a row (each shown twice, made from one field) and without 3 repeated fields within 10 frames (a 3:2 part): else the package stands at the field rate, which keeps every moment, found `mixed` |
| `deinterlaced-frame` | no 10 whole frames in a row and no 3 repeated fields within 10 frames: a film there, each frame of it made from one of its two fields, would have lost half of its lines (else made again field-matched, found `mixed`) |
| `inverse-telecine`, decimated | every frame `decimate` dropped a near-duplicate of the frame before it: the output as many frames as its twin put out, and every cycle's drop clearly the least different; no 5-frame block off the 3:2 cadence; every chunk film or whole after fieldmatch |
| `inverse-telecine` at its own rate | repeated fields in at most 0.5 % of the frames, and every chunk film or whole after fieldmatch |

A title of whole frames is made again only for a part of it that is surely in
fields: a chunk of 200 frames in whose middle 5 % of the determined ones (and
10) comb in one order, by the frames' own lines too, half of them determined and
5 combed in a row at the least, and whose sides comb the same way, by their own
lines, in half as many frames or more; or with fields repeated as in a 3:2
film; and in either case fewer than half of whose combed frames are the one
before moved by 2 lines. Everything less is written down and left as it is: a
few frames in a row, one woven frame at each cut, the finest detail, titles
that roll, movement in the middle alone, a strip of the picture, a stretch
idet cannot see. The package is then its source's frames, as woven as they
were and as sharp.

Any other word that does not stand, and that part in fields, has the title
made again with the chain that is safe for what it holds: whole frames with the
marked chain (`deinterlaced-frame`), video with a part in the other order at
the frame rate (`deinterlaced-frame`), anything else with the field-matched
chain, never decimated (`field-matched`), at most once. Its `verified` is the
first encode's read-through, which refused it. Each encode is written to a
folder of its own in the inbox (so the inbox holds two for a while), and the
one that stands is moved out of it at the end ([Inbox](#inbox)); where the
second fails, or cannot be moved (no room for two, say), the first one stands,
the word its own, `verified.ok` false.

A title not read through, or whose read-through cannot be judged though
what was made is as long as the source ([A source the storage fails, and a
file that ends early](#a-source-the-storage-fails-and-a-file-that-ends-early)),
is left as it
was made, `verified.ok` false beside its word and whole frames found
`unexamined`, but for a decimated one, which is made again: a decimate stands
only where its output shows every dropped frame a near-duplicate. The
read-through logs
`transcoder.item.fields_verified`, a title made again
`transcoder.item.fields_remade`, a second encode that failed
`transcoder.encode.again_failed`. With no room in the temporary folder a title
is made all the same, not read through (`transcoder.fields.no_room`).

#### Sound and picture

A title whose pictures bear its word out is asked one more thing: whether each
of its sound tracks lies to the picture as it does in the source, over the
whole length (`src/transcoder/sync.py`). Where one does not, the package is
handed over as made, `verified.ok` false and `why` the reason,
`verified.complete` as it was (every picture was read); whole frames are found
`unexamined`, as with any read-through that proves nothing.

| What is asked | `verified.why` |
| --- | --- |
| Do the source's own clocks agree? A track's clock that steps alone (a packet that starts elsewhere than the one before it ended, or the picture's clock set back) may do so by 0.15 s in all, from the start on, small steps added up | `the source's clocks contradict each other at … s: sound track … moves … s against the picture` |
| Where it steps by more: is it sure that sound is missing there? | `sound track …'s clock steps by … s up to … s, and it can't be told whether sound is missing there or lies apart from the picture` |
| Was every sound packet moved in time as the picture beside it was, one of the same recording where several are joined? By no more than 0.1 s, or 2.5 frames of the source | `sound track … is … s apart from the picture at … s`; `sound track …'s clock starts over at … s, and it can't be told which pictures belong to it` |
| Is every track there, with every packet, and are there times? | `… of the source's … sound tracks`; `sound track … has … packets, the source's …`; `sound track … has no times`; `the pictures have no times` |
| Where the top rung is a copy, whose sound the packager reads off the source: is there a gap of more than 10 s in the sound of an MPEG stream, which its reader closes? | `sound track … lacks … s after … s, which a reader of the file closes` |
| Could all of that be asked? | `whether sound and picture lie together could not be judged: …` (a fault of the check, logged as `transcoder.fields.sound_unjudged`) |

Places are given in seconds from the file's start, on a clock that goes on
where the file's own starts over.

In the sound's clock alone, sound that is missing and a clock that stepped look
the same, and where it stepped, nobody knows where the sound belongs. The place
in the file tells them apart: how far the sound's clock lies from the
picture's beside it stays as it was where sound is missing, and moves by the
step where the clock stepped. But a file writes the one stream ahead of the
other by a length that varies. So how much it varies between two places where
nothing steps is measured in the file itself (nearly the most of 200 places,
0.03 s at the least), over windows of 0.5 to 8 s; the window that varies least
decides. Sound is missing, and the proof is kept, where the step is at least
three times that, and the lead moved by twice it at the most and stays one and
a half times it short of the step. Steps too short for that, of 0.15 s at the
most, a few packets lost here and there, are asked together: how far the lead
moved at each is added up, and the proof is kept while that sum and one and a
half times what it varies (the root of the squares) come to no more than
0.15 s. Lost sound leaves it near nothing; with a clock that creeps it is all
of the way. What could be either is no proof. Ahead of the first picture in the
file and behind the last there is nothing beside the sound, and close to them
the lead is another than in between: within 2 s of them sound is missing where
the two streams begin and end alike, to 0.08 s.

Sound that is missing stays a gap of the same length. A track that starts late
or ends early keeps the proof too, as does a file whose sound never steps,
however its streams are interleaved.

What this does not see:

- a Matroska or MP4 file remuxed from a recording whose clocks had stepped: its
  writer has sorted both streams by those times, which say that the sound
  belongs there, and it is taken at its word;
- clocks that drift apart without a step, steps of 0.01 s or less (the lengths
  of packets in whole milliseconds make such), and one of up to 0.05 s that is
  the same from each packet to the next: that is how some streams write their
  times;
- where recordings are joined, up to 0.05 s at each join;
- a step in the first or last 2 s of a track that ends as if there were none;
- a clock set back at a gap in the sound by as much as is missing there, to
  0.05 s: the two leave no step;
- a real step beside a longer loss of sound that is smaller than what the lead
  varies there, and now and then small ones among as many short losses, where
  both fall together or the lead happens to move the other way.

And what is in step but gets no proof, the reason saying that it can't be told:

- many short losses, or several at once, in a file whose lead wanders by some
  0.1 s from one second to the next;
- sound missing in the last seconds before a join, more sound missing at a join
  than the clocks go back by while the lead varies, and recordings joined each
  of whose sound is longer than its picture by more than 0.05 s, once that
  comes to more than 0.15 s in all;
- packets whose times lie irregularly, by some 0.01 s either way, to the
  lengths they say they have.

At a join the last sound of the one recording may lie in the file behind the
first picture of the next. ffmpeg then moves it with the next one's, and that
moment, a fraction of a second, is apart in what is made: no proof, and the
reason says by how much and where.

It costs no read more: the source's packets are listed for the pictures'
count, and the top rung's for theirs. Only the times of both are held, of the
source's sound one every 0.02 s at the most.

The output check allows two things by rule, both at a title's edges: a
moment shown in one field of the title's first or last frame only, which no
other field of the title matches (an orphan field where the source was cut),
may be missing; and the last cycle of fewer than five frames, which
`decimate` passes whole, may show its duplicate (one frame repeated within
the last four). `tests/fieldcode.py` checks every package of its made clips
by these rules (`field_lost_inside`, `repeats_inside`).

What it costs: the transcoder's own encode command for a plan, with and
without the read-through's branches, on made 10 s clips, with the image's
ffmpeg on 4 x86_64 CPUs, the quicker of two runs each way. The figures are
relative: what the branches add to the same encode.

| Source (made) | Encoder | Time added | CPU time added |
| --- | --- | --- | --- |
| 1080i50 to 1080p50 | libx265 ultrafast | 10 % | 10 % |
| 1080i50 to 1080p50 | libx265 medium | 3 % | 3 % |
| 576i50 to 576p50 | libx265 ultrafast | 13 % | 14 % |
| 576i50 to 576p50 | libx265 medium | 3 % | 3 % |
| 480-line 3:2 film to 23.976 (decimate's twin, scdet) | libx265 ultrafast | 20 % | 15 % |
| 480-line 3:2 film to 23.976 (decimate's twin, scdet) | libx265 medium | 13 % | 9 % |
| 1080p25 MPEG-2, whole frames (the whole frame and the strips read too) | libx265 ultrafast | 28 % | 29 % |
| 1080p25 MPEG-2, whole frames (the whole frame and the strips read too) | libx265 medium | 6 % | 7 % |

`idet` runs on one thread, and so does a filter graph: a quick encoder
(NVENC) waits for it. So the source's own frames are read in filter graphs
beside the encode's, one for the middle, one for each frame beside the one
before it, one for the whole frame and one for the strips, and the encode's
graph of whole frames holds no `idet`. With an encoder that takes the frames
as fast as they come, a 1080p H.264 clip took 2.7 times as long as its decoding
alone and 3.2 times its CPU time (146 frames a second on those 4 CPUs); without
the strips, 2.5 times both. The more CPUs decode, the larger the ratio, since
`idet` stays on its one thread: up to 18 times as long and 8 times the CPU time
where many do. These figures of whole frames, and the table's, are without the
reading of each frame beside the one before it: measured by itself on another
machine (1080p, 8 and 10 bits), it added up to 7 % of CPU time and up to 10 %
of time, and to a window of the sample up to 9 % of CPU time and 1 % of time. A
title made again
costs a second encode of all of it. A copy's read-through is one decode of the
whole title on the CPU, where the copy itself decodes nothing.

`READ_THROUGH=off` spares all of it ([Configuration](#configuration)): each
title is made once, by its sample alone, `verified` is null, no 3:2 film is
decimated (it is field-matched, every frame kept), and no title of whole
frames is found `progressive`: an encode, and a copy of a source marked as
fields too, is `unexamined`, for what lies between the windows nobody read. The
five windows of the sample ([The examination](#the-examination)) are read all
the same.

The readings are printed to the temporary folder (`/tmp`) and removed once
they are judged. For a title of 200,000 frames (two hours and a quarter at
25 a second), measured: 640 MB for whole frames, 22 files, and 420 MB for a
3:2 film, 11 files. They are read line by line: the transcoder's own memory
rises by about 40 MB while it judges them, in 2 seconds.

**`progressive`, `verified.ok` true, is no proof that a title holds no
fields.** What takes little of the picture, moves far between two fields or
hardly shows goes unseen, the whole title read through. On made clips, a line
of text in fields over a film that moves (a ticker, say) was found
`progressive` where it

- crawls 12 pixels a frame (3 and fewer are found);
- has no box behind it and 60 % of the full contrast; or 30 % and less, with
  or without a box;
- rolls up by half a line a frame over a pan;
- is there for 10 frames only;
- takes 10 to 20 % of the picture's width (a clock in a corner);

and so were woven frames `idet` leaves undetermined for fewer than 50 frames
in a row, a slow video at so low a bit rate that the coding took its combing,
and single woven frames (at a film's cuts, say) where `idet` sees no more than
2, or 0.2 %, of them: in a plain picture that moves alike throughout it saw 1
of 60. A rule that lets an original go must not take `progressive` for proof
against any of these.

Known limits beside them, each said by its record or harmless to the picture:

- HEVC coded as field pictures, copied, plays as its pictures are, each a
  field, half as tall.
- Titles that roll in whole frames are found `mixed` for as long as `idet`
  takes them for fields: the original is kept for nothing. By one line a frame
  it can leave them undetermined, and `unexamined` then.
- **Wide end credits can still lose strokes.** Those that fill the width
  (columns, legal text) and roll exactly 2 lines a frame look like video in
  fields to `idet`. Over black, or over a dark picture, they are known and left
  as they are. The strokes of their letters are lost (19 to 25 dB to the
  source, against 53 left alone) where the title is deinterlaced all the same:
  - they roll over a picture that stands still and is not dark (a frozen last
    shot), or under heavy grain: a frame is then not the one before it moved,
    and they are taken for fields;
  - another part of the title is surely in fields: it is made again, and the
    credits' frames that `idet` marks are softened with it, narrow credits' too;
  - a window of the sample is in fields, or the sample shows the credits and
    the source carries a mark of fields: the title goes through the chain for
    that.
- Video in fields that tilts by about a line a field (up to 1.15 measured), up
  or down, and does not move sideways, is, frame by frame, the picture such
  credits are. Without a mark of fields, or as a part between the windows of
  whole frames, it stays woven: `mixed`. A picture left as it was can be made
  again; one that lost its strokes cannot.
- So are bright titles that roll a line a field over a very dark moving picture
  in fields: they make up most of what differs between two frames, so the
  frames read as moved, and the picture under them stays woven too.
- Video in fields without a mark of them, of which only the middle moves in
  every window (someone sits and talks before a wall), or which stands between
  black bars wider than the strips at the sides (measured: 25 % of the width
  on each side; with 20 % and less it is found), stays woven: `mixed`,
  `fields-left`, as titles in the middle look the same. With a mark it is
  field-matched. A part like it between the windows of whole frames stays
  woven too, whatever the mark.
- A ticker in fields over whole frames stays woven (`mixed`), and so does text
  that rolls or a smaller picture in fields (measured up to half of the width
  and the height); one over a film in fields is not told apart from it. Titles
  in fields over a film in fields are left combed in part of their frames.
- Where a part in fields has whole frames made again, `idet` at 1.25 may mark
  one of them (the finest detail) and soften it, and a combed frame it misses
  stays combed: 4 of 280 in a part that pans, most of one where only
  something small or slow moves, or in crossfades. A part that is a film in
  3:2 or shifted by a field comes out with every combed frame made from one of
  its two fields. The same holds of more than 8 bits for any whole frames
  beside fields.
- A whole-frame part shorter than 10 frames in video deinterlaced at the frame
  rate is deinterlaced with it (softened, never combed); of more than 8 bits, a
  longer one too that lies between the windows (found `mixed`), and a film in
  fields throughout is deinterlaced throughout.
- Whole frames marked as fields that `idet` cannot judge (a still, a dark or a
  flat picture, the finest detail) go through the safe chain, which can soften
  some of them, and are found `unknown` or `unexamined`.
- A strobe, video that moves for a few frames at a time, one that pans up by
  half a line a field, one that crawls at a low bit rate, or a nearly black one,
  without a mark of fields: `fields-left`, `mixed`, not deinterlaced.
- A video that shows too little for certain (crawling, near black, moving only
  in its middle in every window) is field-matched. A slow video at a low bit
  rate can pass for whole in a part of a title (`mixed`, `film`).
- A field-matched film that cuts to video shows one frame twice at the join;
  one cut after its pulldown may lose an orphan field at a cut (a film frame
  shown in one field only, which `fieldmatch` pairs away).
- A 3:2 film edited after its pulldown (a cut at another place of the
  cadence), with a part in whole frames, under heavy grain (its repeats
  hidden) or animated on threes is field-matched at 29.97, not decimated,
  every film frame kept and one in five shown twice. A euro pulldown is
  field-matched at 25.
- A source marked progressive with fields in one order under the processing
  share is left as it is, `fields-left`; one that nothing names a field order
  for stays woven where it holds fields.
- Packets gone from the very end of a file that was written anew after, its
  length with them, leave nothing to miss them by.

### Closed captions

Closed captions carried in the video (A53 `cc_data`, which the decoder hands
on with each frame) come through every fields chain pair for pair: each
valid CEA-608 pair of the source is in the package once, in the order the
source shows them, or none is.

- Deinterlaced or field-matched, every frame is kept: `fieldmatch` makes one
  frame of each, with its own captions, and `bwdif` re-times them at its
  output rate through ffmpeg's caption fifo (`libavfilter/ccfifo.c`), or
  hands each frame's on as they are where that fifo has no table for the
  rate.
- Inverse telecined, `decimate` drops a frame with its captions, a fifth of
  them; in ffmpeg 7.1 the caption fifo serves `fps`, `bwdif`, `yadif`,
  `tinterlace` and `ccrepack` only, and a `ccrepack` after `decimate` finds
  them gone. So the frames are split ahead of it. Decimate's frames lose
  their own captions and are numbered on the film's grid; every frame before
  it is put a tenth of a frame ahead of the film frame at four fifths of its
  number, rounded up; `interleave` puts both in that order, and `fps` at the
  film's rate drops every one of those frames, its caption fifo keeping their
  captions for the film frame next out, and puts out each film frame once (a
  pad frame after the last keeps the last from fps's end). A pair comes out
  between one source frame (33 ms) early and a fifth of a film frame (8 ms)
  late. The pictures and their timestamps are decimate's, but where decimate
  drops the very first frame (no repeat among the first five), which fps then
  puts out in its own place ahead of them. The film's rate is 24000/1001 or
  24/1 (the rates the fifo has a table for), however the source's 29.97 or
  30 is written.
- At the field rate, bwdif re-times a frame's captions onto its two fields'
  frames only from 29.97 or 30 (to 59.94 or 60), the stream's rate and its
  average alike. At any other rate it would hand each frame's captions on
  with both, every pair twice: there they are left out
  (`sidedata=mode=delete:type=A53_CC` after bwdif, in `scan.filter`), the
  package carries none, and its original, which has them, is kept for them.

The deletion gate compares an original's valid pairs a second with its
package's, window by window (katalog-manager, through the analyzer's
read): a package's window shows the pairs its original's shows, to within
those of one source frame at each of its edges. `tests/test_fields_real.py`
counts them pair by pair on made clips whose every picture's captions are
numbered (`tests/fieldcode.py`): a 3:2 film inverse telecined, one cut at
every place of its cadence, a film with a video part field-matched, 60i at
the frame and at the field rate: every pair once and in order. 50i at the
field rate: none.
`decimate` alone, on the same 30 s film, loses a fifth of them.

### HEVC field pictures

HEVC coded as field pictures (a picture a field; ffmpeg 7.1 decodes them as
1920×540 frames at 50 a second, the stream marked progressive) is found by
its parameter sets, the VUI's `field_seq_flag` (`trace_headers` over the first
5 s of it, bounded by `-t` before `-i`, nothing decoded, for every HEVC
source), and copied as before, its record `fields-kept` whatever idet would
read in frames half as tall. The read is bounded on the input: `-frames:v 1`
on the output does not stop ffmpeg 7.1, which traced nearly every packet of a
feature-length remux through it, millions of lines. A check that times out
(120 s), fails, sees no sequence parameter set, or sees one without the VUI
that carries the flag can't tell, and fails safe: `unexamined`, with the safe
chain where the mark names a field order, the source copied where it names
none. A field-pictures source's copy has a `renditions.json` all the same,
every rung
`"file": null`: its source record says progressive (ffprobe's mark), so its
package's scan (found `field-pictures`) is what says it holds fields. A
stream that sets the flag on woven frames (an encoder told so) is found the
same way.

### The rate

`DEINTERLACE` (`frame`, the default, or `field`) is the rate video in
fields is deinterlaced at. At its field rate no motion is dropped, every
field becomes a frame; at its frame rate every second field's moment is
gone. A telecined film is brought back to its own
frames either way. The keyframes stay every `SEGMENT_SECONDS`, at the
encoded rate.

The default goes to `field` once a 1080p50 package plays everywhere it
must: the streaming side's live H.264 rendition at the level 50 or 59.94
frames need (it is encoded at Level 4.0, which 1080p50 is above), the
players asking for the HEVC level 1080p50 needs (4.1, where 25 frames fit
4.0; a 576-line one 3.1, where 25 fit 3.0), and NVENC's encode of 1080p50
within the caps.

### What it says

The step's details carry `scan=<found>:<by>:<done>@<frame rate>`, in the
contract's words: `scan=fields:pictures:deinterlaced-frame@25/1`,
`scan=fields:pictures:deinterlaced-field@50/1`,
`scan=telecine:pictures:inverse-telecine@24000/1001`,
`scan=film:pictures:inverse-telecine@25/1`,
`scan=mixed:pictures:field-matched@30000/1001`,
`scan=progressive:pictures:progressive@25/1`,
`scan=mixed:pictures:deinterlaced-frame@25/1` (made again: the read-through
found fields where the sample saw none), `scan=mixed:pictures:fields-left@25/1`
(the share),
`scan=unknown:failed:unexamined@25/1`,
`scan=field-pictures:bitstream:fields-kept@50/1`; nothing for a source
nothing was examined of. The reason of a rung that would have been a copy
is `<codec>_not_copyable:<found>`. `transcoder.item.fields` logs the mark,
the verdict, the order and idet's counts; `transcoder.fields.window_failed`
a window that could not be read.

## Caps

A source the packager would copy, HEVC Main or Main 10 4:2:0 up to 10
bits, is copied only within its cap. Above the cap it is encoded **once
at its own size**: NVENC, else libx265, its bit depth kept (Main 10 above
8 bits, HDR as HDR), the Dolby Vision rules first. The VBV maxrate is the
cap and the bufsize twice it. Every source-size HEVC encode takes the
same cap as its maxrate (an H.264 source on `source:hevc`, a re-encoded
Rext, the capped copy).

The cap goes by the item's kind and the size of its video (its tallest
and its widest stream, cover art aside). A source is in the **2160
bucket when it is 2000 lines tall or 3200 wide**, and in the 1080
bucket otherwise:

| Kind | 1080 bucket | 2160 bucket | File size |
| --- | --- | --- | --- |
| movie, extra | 8 Mbit/s | 14 Mbit/s | above 15 GiB: encoded, whatever its bit rate |
| episode | 6 Mbit/s | 8 Mbit/s | no rule |

| Picture | Bucket | Because |
| --- | --- | --- |
| 3840×2160, 4096×2160 | 2160 | its height |
| 3840×1600 scope, 4096×1716 DCI scope | 2160 | its width |
| 1920×1080, 1920×800, 2560×1440 | 1080 | |

So a 3840×1600 movie is copied at 12 Mbit/s (under 14) and encoded at
20 Mbit/s, with maxrate 14.

A source is above its cap when its video's bit rate is strictly above
it. That is the video stream's own rate, read from, in order:

1. ffprobe's `bit_rate` of the video stream (MP4, and TS when known);
2. the Matroska statistics tag, `BPS` or `BPS-eng`, unless it is stale;
3. the file's size × 8 ÷ the video's own duration (the shortest of the
   file's and the video's `DURATION` tags), less the audio streams' rates:
   each its `bit_rate`, else its `BPS` tag, and of a stream whose own
   `DURATION` ends before the video's only its share, its rate × its
   `DURATION` ÷ the video's (a 5.1 PCM track of 4.6 Mbit/s that ends half
   way through takes off 2.3). One with neither, or with a stale tag,
   counts 0, and so does every audio tag once the video's is stale;
4. else unknown: the bit rate rule breaks nothing.

A statistics tag that a re-encode or a remux kept from its source
(ffmpeg keeps `BPS` and `NUMBER_OF_BYTES` as they were, and writes only
`DURATION` anew) describes another stream. It is stale, and left out,
when it says its stream is bigger than the whole file, which no stream
is: a `NUMBER_OF_BYTES` more than 2 % above the file's size, or a `BPS`
more than 2 % above the file's size × 8 ÷ the stream's own duration. A
video's `BPS` is judged so only when the video has a `DURATION` tag of
its own: the file may run on past the video (a subtitle's last cue), and
on the file's duration a right tag would read stale (ffmpeg writing to a
pipe writes no `DURATION`). An audio stream's is judged on its own
`DURATION`, else on the file's duration: left out wrongly, it only makes
3 read high.
And once the video's tag is stale, no audio tag is taken off: the tool
that kept the video's kept theirs, a lossless track's on its lossy
re-encode, say.

So 3 errs high — the rest of the file goes with the video — as long as
the audio rates it takes off are those streams' own, no audio stream
without a `DURATION` tag ends well before the video, and the video has a
`DURATION` tag: a file that runs on past a video without one reads low. A
stream's share can only raise the estimate: it takes off at most the
stream's whole rate.

The step's details and the log line `transcoder.item.cap` say which one
it was, and for the 2160 bucket what put the source there
(`rate=12.7Mbps(size-minus-audio) cap=movie-1080:8Mbps over=bitrate`,
`rate=20.0Mbps(tag:BPS) cap=movie-2160(width):14Mbps over=bitrate`; the
log line's `bucket_by` is `height` or `width`), and the stale tags left
out (`rate=10.0Mbps(size-minus-audio, stale tag:BPS 24.0Mbps)`, an
audio stream's as `a:0 tag:BPS 30.0Mbps`; the log line's `stale_tags`).
The H.264 that a CPU host passes through, and the H.264 rungs, are not
capped this way: they keep the ladder's table.

`CAP_MOVIE_1080_MBPS`, `CAP_MOVIE_2160_MBPS`, `CAP_MOVIE_MAX_GIB`,
`CAP_EPISODE_1080_MBPS` and `CAP_EPISODE_2160_MBPS` set the table; `0`
switches a rule off. An encode whose cap is off takes 8 or 14 Mbit/s by
bucket. `NVENC_MAXRATE_1080P_MBPS` / `NVENC_MAXRATE_2160P_MBPS`, when
set, override the maxrate of every source-size HEVC encode in their
bucket, whatever the kind, but not whether a copy is kept. Leave them
unset to let the caps set it.

## Encoders

`ENCODER=auto` (default) opens `hevc_nvenc` / `h264_nvenc` once at
startup and falls back per codec to `libx265` / `libx264`. The same
image runs on GPU and CPU-only nodes. Without NVENC:

- HEVC Main or Main 10, 4:2:0, up to 10-bit, within its cap: stream copy
  (unchanged); above its cap, or any other HEVC: libx265
  ([Sources](#sources), [Caps](#caps)).
- Browser-friendly H.264 (8-bit 4:2:0, ≤ High): stream copy at the source
  rung instead of hours of libx265 — the CPU rule — unless the ladder
  names the rung's codec ([HEVC only](#hevc-only)): then libx265.
- Everything else (MPEG-2, VC-1, AV1, Hi10P, …): libx265.
- Scaled H.264 rungs: libx264.

`ENCODER=nvenc` fails startup if NVENC doesn't open; `ENCODER=cpu`
never probes.

## GPU decoding

On a host whose HEVC encoder is NVENC, the source of an encode is decoded
on the GPU too: NVDEC hands the frames on in GPU memory (CUDA frames), the
rungs are scaled there (`scale_cuda`), and NVENC takes them where they
are. The CPU only reads, parses and writes the files, so a 4K HEVC encode
no longer waits for the CPU's decoder.

`DECODER=auto` (the default) probes it once at startup and logs one line,
`transcoder.decoder.probe`: a few frames of HEVC Main 10, which
`hevc_nvenc` writes first, decoded by NVDEC, converted with `scale_cuda`
and encoded by NVENC from GPU memory. When the probe fails, or HEVC is
encoded with libx265, every source is decoded on the CPU. `DECODER=cpu`
never probes: every source is decoded on the CPU, as before.

| Source | Decoded |
| --- | --- |
| H.264 8-bit 4:2:0, Baseline to High; HEVC Main or Main 10, 4:2:0 (Dolby Vision 7 and 8.x: their base layer); VP9 profile 0 or 2; AV1 Main; 8 or 10 bits, progressive (whole frames by their pictures, marked progressive or not marked) | on the GPU |
| 4:2:2, 4:4:4 or 12-bit; H.264 High 10; MPEG-2, VC-1, …; interlaced (ffprobe's field order `tt`, `bb`, `tb` or `bt`, or found in fields by its pictures: [Fields](#fields)); Dolby Vision 5 (reshaped from system memory) | on the CPU |
| a source whose encode a CPU encoder takes part in (libx264 rungs on a host without `h264_nvenc`) | on the CPU |
| a source whose ladder has more than one HEVC rung (`source,1080p:hevc`; below) | on the CPU |
| a source NVDEC hands on at another size than its picture's: cropped at the top or the left (below) | on the CPU |

Per rung, the GPU's filters do what the CPU's do:

| Rung | CPU | GPU |
| --- | --- | --- |
| the source's size and bit depth | `format=p010le` (10-bit), `format=yuv420p` or none (8-bit) | `format=cuda` |
| the source's size, 10-bit of an 8-bit source | `format=p010le` | `scale_cuda=format=p010le` |
| scaled | `scale=W:H,setsar=1,format=…` | `scale_cuda=W:H:format=…:interp_algo=bilinear,setsar=1`, halved first while the picture is more than 3 times the rung's size (4K to 480p: 1920×1080, then 854×480) |
| 8-bit (H.264) of a 10-bit SDR source | the scale, then `format=yuv420p` (swscale's dither) | the scale on the GPU at 10 bits, then `hwdownload` and the same `format=yuv420p` |
| H.264 of an HDR source | the scale, then the tone-map | the scale on the GPU, then `hwdownload` and the same tone-map, at the rung's size |

One encoder of a run takes the frames in GPU memory as they are: the
first rung that needs nothing of the CPU (neither a tone-map nor a
reduction to 8 bits), the largest. Every other rung is scaled on the GPU
all the same and comes down (`hwdownload`) in the format the CPU path
gives its encoder (`p010le`, or `yuv420p` for 8 bits).

A source of whole frames is read through for fields in the same run
([The read-through](#the-read-through)) on the GPU's decode as on the
CPU's: the frames for the rungs stay in GPU memory, and three copies of each
come down (`hwdownload`, in the planar layout the CPU's decoders give) for
`idet`, whose filters are the CPU path's to the letter. NVDEC decodes
bit-exactly, so it reads the same frames; tried with another GPU decoder in
its place (VideoToolbox, 8 and 10 bits), the frames for the encoder and every
verdict were the CPU path's. The CPU then does the reading instead of the
decoding: `idet` on one thread for the whole frame, one for its middle and
one for its strips.

NVENC now and then sizes the DPB of an HEVC encode one frame larger than
its own and raises its level to fit it: a 720p rung from level 3.1 to
4.0, a 1080p one to 5.0, a 4K one to 6.0, which a decoder for 4.1 or 5.1
turns down. Neither `-dpb_size` nor `-level` holds it. Two HEVC encodes
opening at once did it in 1 of 6 runs, so a ladder of more than one HEVC
rung is decoded on the CPU. One HEVC rung beside H.264 rungs did it in 17
of 20 runs whose PTX cache (`CUDA_CACHE_PATH`, below) was empty, and in
none of 52 runs of four ladders once the cache held the kernels of
`scale_cuda`, as the startup probe leaves it. A second CUDA device for the
encoders of system memory frames, so that they open contexts of their
own, made no difference, and is not opened. Every NVENC output is checked
for it (below): a GPU run it happened in is made again on the CPU.

Before a source is decoded on the GPU, its first frame is (about 0.5 s):
it must come out of NVDEC as large as ffprobe says its picture is. A
picture cropped at its top or its left (H.264's frame cropping, HEVC's
conformance window) comes out of NVDEC uncropped there — libavutil crops a
hardware frame at its right and bottom only — and would be encoded as the
picture shifted by the rows or columns it drops (a 1920×1064 picture as
1920×1080, with exit 0). Such a source is decoded on the CPU
(`decode=cpu(nvdec_frame=1920x1080)`); so is one NVDEC turns down there
(`nvdec_preflight_failed`).

`format=cuda` converts nothing and takes CUDA frames only, as every GPU
chain here does (`scale_cuda` and `hwdownload` too): a source the decoder
hands on in system memory after all fails the run at its first frame.
Every run is watched, the GPU's, its CPU fallback and a run on the CPU's
decode: when its progress (frames, bytes written, time encoded) stands
still for 10 minutes, it is taken for a call into NVDEC, NVENC or CUDA
that will not return, and killed; a run on the CPU's decode then fails
its step. One that has not died 30 s after its kill fails its step, and
`/healthz` answers 503 from then on, for the kubelet to restart the pod.
A GPU run that fails, stands still, writes a decoder error (a frame it
did not decode: `Decoding error`, `hardware accelerator failed`, a CUDA
error), or makes an output that is not its rung's size or not what NVENC
makes of system memory frames (below), whatever its exit code, is logged
(`transcoder.encode.cuda_failed`, with why and ffmpeg's last words) and
made again at once with the CPU's command, the one the transcoder ran
before; only that run's failure fails the step.

Every NVENC output, of either path, is checked before it is handed off:
the profile it was asked for, a DPB no larger than NVENC's own for system
memory frames at any preset (HEVC 6 pictures, H.264 4 reference frames),
and a level no higher than the lowest the spec allows its coded size,
frame rate (its timestamps', or the one its VUI names, which NVENC was
given, when that is higher) and VBV maxrate with that DPB: the level
NVENC picks itself. On the CPU's decode an output that fails it fails the
step: `NVENC: v0 came out with a DPB of 7, NVENC's own is at most 6;
nothing handed off`. The DPB is read from the parameter sets
(`trace_headers`); one that cannot be read (another ffmpeg writes them
out in other words) sends a GPU run to the CPU, and on the CPU's decode
is logged as an error (`transcoder.encode.nvenc_unread`) and handed off.

At startup NVENC's own output is checked the same way (one log line,
`transcoder.nvenc.selftest`): 2 s of 720p encoded to a source-size HEVC
rung and a 480p H.264 rung, those whose encoder is NVENC, with the CPU
path's command and the settings every encode takes. When it fails the
check (another GPU or driver, whose NVENC picks another DPB, level or
profile), no item and no extra is taken and `/readyz` answers 503 with
why, rather than every NVENC encode failing its step on each retry. When
its DPB cannot be read, every source is decoded on the CPU, where the
check logs it.

Where the source was decoded is in the step's details, `decode=cuda`,
`decode=cpu(<why not>)` (`cpu(cuda off)`, `cpu(4:2:2)`, `cpu(interlaced)`,
`cpu(codec=mpeg2video)`, `cpu(encoder=libx264)`, `cpu(hevc_rungs=2)`,
`cpu(nvdec_frame=1920x1080)`, …) or `decode=cpu(cuda failed)`, and in the
log lines `transcoder.encode.start` and `transcoder.encode.done`
(`decoder`) and `transcoder.item.done` (`decode`).

A rung at the source's size is the CPU path's bit for bit: NVDEC decodes
bit-exactly and NVENC is deterministic. Every rung has the CPU path's
size, pixel format, colour tags, sample aspect ratio, level, DPB, frames,
timestamps and keyframes, rate control and closed captions. A scaled rung
is not the CPU path's: `scale_cuda`'s bilinear is softer than swscale's
bicubic. Against a lanczos reference (a test pattern with grain), PSNR
Y/U/V:

| Rung | CPU path | GPU |
| --- | --- | --- |
| 4K 10-bit to 1080p | 59.3 / 55.4 / 51.4 dB | 47.5 / 46.1 / 42.3 dB |
| 4K 10-bit to 480p | 58.3 / 49.9 / 45.8 dB | 48.1 / 42.4 / 38.9 dB |
| 1080p to 720p | 56.9 / 55.9 / 50.0 dB | 48.7 / 47.8 / 41.4 dB |
| 1080p to 360p | 57.2 / 54.8 / 49.5 dB | 46.8 / 43.6 / 39.8 dB |

(SSIM Y 0.993 to 0.999 for the GPU, 0.9995 or more for the CPU path.) An
encode at the rung's maxrate loses more than either: the GPU's and the CPU
path's encodes of a rung are at SSIM 0.988 to 0.995 to each other. No
other way of `scale_cuda` came closer: its bicubic and lanczos alias, and
its lanczos shifts the chroma. An 8-bit rung of a 10-bit source is taken
to 8 bits by swscale, with its dither, as on the CPU path: scale_cuda would
cut the two bits off, darken the picture by half a step on average, and
band a ramp.

On an RTX 3090, the container limited to 4 CPUs, 60 s of synthetic video
(a test pattern with grain), one source-size HEVC encode:

| Source | CPU decoding | GPU decoding |
| --- | --- | --- |
| 4K HEVC Main 10, 46 Mbit/s | 45.5 fps, 3.8 CPUs | 75.5 fps, 0.1 CPUs |
| 1080p H.264 High, 24 Mbit/s | 176 fps, 3.8 CPUs | 271 fps, 0.2 CPUs |

NVENC is then what limits an encode. The kernels of `scale_cuda` come as
PTX, which the driver compiles in about 5 s on first use, and keeps where
`CUDA_CACHE_PATH` says: the image sets it to `/tmp/cuda-cache` (the
container's home is not writable), so the startup probe pays for it once,
not every encode.

## Extras

The extras of a title (trailers, teasers, featurettes, making-ofs) are
catalog rows of their own, keyed by an extraId, and are packaged on
their own, never inside the title's package. A second consumer, on a
thread of its own, encodes them, so a feature's encode never holds a
two-minute trailer up behind it. One item encode and one extra encode
can therefore run at once per pod, sharing the GPU (every encoded rung
is an encoder session of its own) or the CPU.

| | Items | Extras |
| --- | --- | --- |
| Consumes | `CONSUME_TOPIC` | `<KAFKA_TOPIC_PREFIX>catalog.extra.queued` |
| Produces | `PRODUCE_TOPIC` | `<KAFKA_TOPIC_PREFIX>catalog.extra.transcoded` |
| Consumer group | `KAFKA_GROUP_ID` (`transcoder-workers`) | `EXTRAS_GROUP_ID` (`transcoder-extras`) |
| Ladder | `LADDER` (empty: one rendition) | `EXTRA_LADDER` (`720p:h264,480p:h264`) |
| [Inbox](#inbox) | v2: `<work root>/inbox/<itemId>/`; legacy: `_inbox/<itemId>/` | v2: `<work root>/inbox/extra-<extraId>/`; legacy: `_inbox/extra-<extraId>/` |
| Worker record | `GET /api/analyze/items/{id}` | `GET /api/analyze/extras/{id}` |
| Step | `PUT /api/analyze/items/{id}/steps/transcode` | `PUT /api/analyze/extras/{id}/steps/transcode` |

`KAFKA_TOPIC_PREFIX` is the tenant's topic prefix, `stube.` by default
(a missing trailing dot is added), so the extras' topics default to
`stube.catalog.extra.queued` and `stube.catalog.extra.transcoded`.

The extras' events carry `extraId`, `parentId` (the movie or series the
extra belongs to) and `kind` in place of `itemId`, and `"type": "extra"`:

```json
{"eventId": "9f2b…", "extraId": "1b5c2a8e-…", "parentId": "ea886f9b-…",
 "type": "extra", "kind": "trailer", "step": "transcode", "status": "queued",
 "occurredAt": "2026-10-06T08:00:00Z", "source": "api"}
```

They never carry an `itemId`, so an item worker pointed at an extras
topic skips them. The `catalog.extra.transcoded` the transcoder sends is
the same envelope with `"step": "package"`, `"status": "queued"` and
`"source": "transcoder"`. An extraId that is not a lower-case UUID makes
the event malformed: it is committed and skipped.

Per trigger:

1. `GET /api/analyze/extras/{id}`. A 404 (unknown or removed), a record
   with `removedAt`, or an extra in state `missing` (its file is gone) is
   skipped: no step write, no event.
2. An extra past its transcode (`transcoded`, `packaging` or `ready`)
   runs nothing. A redelivered or duplicate trigger sends
   `catalog.extra.transcoded` again, so a packager that missed it
   recovers. A retry (`"status": "retry"`) does the same while the extra
   is `transcoded`; once the packager has it (`packaging`, `ready`) it is
   acked with one log line (`transcoder.extra.retry.already_finished`)
   and nothing else, as for items.
3. Otherwise the transcode runs as for an item (probe, plan, one ffmpeg),
   with `EXTRA_LADDER`, into the extra's [inbox](#inbox), under the
   unchanged [rendition contract](#rendition-contract-transcoder--packager)
   (its `itemId` is the extraId; a `"file": null` rung is a copy of the
   extra's source). The step goes `in_progress`, then `done`,
   `not_applicable` or `failed`, with the body an item's step takes; on
   `done` or `not_applicable` the transcoder sends
   `catalog.extra.transcoded` (and commits once the broker has taken it,
   [Handing on](#handing-on)). The item types gate (movie, episode) does
   not apply.

The extras' default ladder has no source rung, so whatever the source,
the package is H.264. Keep `EXTRA_LADDER` to H.264 rungs while an extra
is served without an on-the-fly fallback (HEVC only: below). A rung at
the source's own size is a stream copy when the source is
browser-friendly H.264; VP9, Theora, HEVC and any other source is
encoded. With the default ladder:

| Source | v0 | v1 |
| --- | --- | --- |
| 1080p H.264 | 720p encode | 480p encode |
| 720p H.264 | the source, copied | 480p encode, on the source's keyframes |
| 480p VP9 | 480p encode (one rung: both boxes hold the source) | |
| 4K HEVC | 720p encode | 480p encode |
| 360p H.264 | the source, copied: `not_applicable`, no handoff | |

The rungs of an HDR source are tone-mapped to SDR BT.709, as H.264
rungs always are ([Ladder](#ladder)). Unset or empty `EXTRA_LADDER` is
the default, never the single HEVC source rung an empty `LADDER` means;
a typo fails startup. The [Sources](#sources) rules hold for an extra
too: a Dolby Vision 7 trailer's rungs are tone-mapped from its base
layer, and a profile 5 one is reshaped to HDR10 first, its rungs
tone-mapped from there (on a host without a Vulkan device, it fails its
step).

`EXTRA_LADDER=source:hevc` makes an extra's package HEVC only, as for
the items ([HEVC only](#hevc-only)): one rendition at the source's own
size, an HEVC source copied (`not_applicable`), any other encoded once.
Set it only once the streaming side transcodes extras on the fly from
their package; until then a device without HEVC cannot play them. The
platform chart does not pass `EXTRA_LADDER` (yet), so a chart install
runs the default.

## Rules report

The catalog holds every movie and episode against the rules its workers
run with now, to find the packages made before a rule came (a 4K
original's video copied as it was, before the [caps](#caps)), and knows
the rules only as a worker reports them. At startup and every ten minutes
the transcoder reports its own, on a thread and a client of its own:

```
PUT /api/analyze/rules/transcoder
{"version": "3f2a9c1", "rules": {
  "caps": {"movie1080Mbps": 8, "movie2160Mbps": 14, "movieMaxGiB": 15,
           "episode1080Mbps": 6, "episode2160Mbps": 8},
  "bucket2160": {"minHeight": 2000, "minWidth": 3200},
  "encoder": {"codec": "hevc_nvenc", "preset": "p5", "cq": 23,
              "maxrate1080Mbps": null, "maxrate2160Mbps": null},
  "ladder": "source:hevc", "extraLadder": "source:hevc",
  "ladderRungs": [{"name": "source", "codec": "hevc", "codecNamed": true, "maxrateBps": null}],
  "rungMaxrateMbps": {"360": {"h264": 0.8, "hevc": 0.6}, "480": {"h264": 1.5, "hevc": 1.2},
                      "540": {"h264": 2.0, "hevc": 1.6}, "720": {"h264": 3.0, "hevc": 2.5},
                      "1080": {"h264": 6.0, "hevc": 8.0}, "1440": {"h264": 9.0, "hevc": 8.0},
                      "2160": {"h264": 16.0, "hevc": 14.0}},
  "dolbyVision": {"profile5": "reshaped", "profile7": "baseLayer"},
  "interlacing": {"deinterlace": "frame", "inverseTelecine": true, "judgedBy": "pictures"}}}
```

Every value is the one the process runs with: the caps (`0` a rule
switched off), the 2160 bucket, the HEVC encoder the startup probe found
with its knobs (NVENC's preset and `cq`; libx265's preset and `crf`, `cq`
null), the `NVENC_MAXRATE_*` overrides (null: the caps), and each ladder
as its spec reads with every rung as the planner takes it — its codec
where the spec names it, its maxrate where it sets one — so an empty
`LADDER` is `source`, the same one rendition; `ladderRungs` is the item
ladder in parts, and `rungMaxrateMbps` the maxrate of a rung that sets
none, by the height of its box and its codec (a scaled rung's, and a
source-size H.264 encode's), so that the catalog counts every rung of a
package it estimates. `dolbyVision` is what becomes of an original of each
Dolby Vision profile, as the process can do it: `reshaped` (profile 5,
reshaped to HDR10 on the Vulkan device the startup preflight found:
`transcoder.vulkan.preflight`, [Dolby Vision 5](#dolby-vision-5)),
`baseLayer` (profile 7, packaged as its HDR10 base layer on any host,
[Dolby Vision 7](#dolby-vision-7)) or `refused` (the step fails and the
original is kept: profile 5 without such a device); the catalog offers no
title of a refused profile to be processed again. `interlacing` is what
becomes of a source in fields ([Fields](#fields)): deinterlaced at the rate
`deinterlace` names (`DEINTERLACE`), a telecined film brought back to its
own frames, judged by its pictures. `version` is the image's, `IMAGE_VERSION` (the image
build sets it to the release tag or the commit), else the package's.

A catalog older than the route answers 404 or 405: the transcoder says so
once (`transcoder.rules.unsupported`) and asks again every round. Any other
failure is logged (`transcoder.rules.refused`, `transcoder.rules.report_failed`)
and never stops the worker.

## Layout

```
src/transcoder/main.py         # entry point: encoder probe, worker threads, /healthz, /readyz
src/transcoder/config.py       # env-driven config
src/transcoder/decision.py     # ladder parsing + rendition planning
src/transcoder/ffmpeg.py       # ffprobe, NVENC / NVDEC detection, the encode command
src/transcoder/renditions.py   # the renditions.json handoff contract
src/transcoder/katalog.py      # HTTP client for the catalog step API
src/transcoder/rules.py        # the report of the rules it runs with
src/transcoder/worker.py       # Kafka consumer loop
src/transcoder/extras.py       # the extras' Kafka consumer loop
tests/                         # unit tests + real ffmpeg runs on lavfi clips
k8s/                           # Deployment, Service, ServiceAccount, ServiceMonitor, GrafanaDashboard
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `KATALOG_API_URL` | (required) | Base URL of the catalog step API |
| `OIDC_TOKEN_URL` | (required) | OIDC token endpoint (client-credentials) |
| `OIDC_CLIENT_ID` | (required) | OIDC client id |
| `OIDC_CLIENT_SECRET` | (required) | OIDC client secret |
| `PACKAGES_ROOT` | `/var/lib/katalog/packages` | Root of the legacy layout's `_inbox` handoff tree (a worker record without `library`, see [Inbox](#inbox)) |
| `LADDER` | (empty) | Rendition ladder, see above; empty = one rendition; `source:hevc` = [HEVC only](#hevc-only) |
| `ENCODER` | `auto` | `auto`, `nvenc` or `cpu` |
| `DECODER` | `auto` | `auto` (decode on the GPU when the startup probe finds NVDEC working and HEVC is encoded with NVENC) or `cpu`; see [GPU decoding](#gpu-decoding) |
| `SEGMENT_SECONDS` | `6` | Forced keyframe interval = packager segment length |
| `DEINTERLACE` | `frame` | The rate a source in fields is deinterlaced at: `frame` (25 or 29.97) or `field` (its field rate, 50 or 59.94); see [Fields](#fields) |
| `READ_THROUGH` | `on` | `off`: no title is read through for fields as it is made ([The read-through](#the-read-through)): faster with a quick encoder, and whole frames are then never found `progressive` |
| `NVENC_PRESET` | `p5` | NVENC preset |
| `NVENC_CQ` | `23` | NVENC constant quality |
| `NVENC_MAXRATE_1080P_MBPS` | (unset) | Override of a source-size HEVC encode's maxrate in the 1080 bucket, every kind; unset = the cap ([Caps](#caps)) |
| `NVENC_MAXRATE_2160P_MBPS` | (unset) | The same for the 2160 bucket |
| `CAP_MOVIE_1080_MBPS` | `8` | A movie's or an extra's cap in the 1080 bucket, Mbit/s of video; `0` = off |
| `CAP_MOVIE_2160_MBPS` | `14` | The same in the 2160 bucket (2000 lines tall or 3200 wide) |
| `CAP_MOVIE_MAX_GIB` | `15` | A movie or extra file above this many GiB is encoded; `0` = off |
| `CAP_EPISODE_1080_MBPS` | `6` | An episode's cap in the 1080 bucket; `0` = off |
| `CAP_EPISODE_2160_MBPS` | `8` | The same in the 2160 bucket |
| `X264_PRESET` / `X264_CRF` | `medium` / `23` | CPU H.264 rungs |
| `X265_PRESET` / `X265_CRF` | `medium` / `24` | CPU HEVC rungs |
| `KAFKA_BROKERS` | `kafka:9092` | Bootstrap brokers |
| `KAFKA_TOPIC_PREFIX` | `stube.` | Tenant topic prefix of the extras' topics |
| `EXTRA_LADDER` | `720p:h264,480p:h264` | The extras' ladder, see [Extras](#extras); empty = the default; `source:hevc` = HEVC only |
| `EXTRAS_GROUP_ID` | `transcoder-extras` | The extras' consumer group |
| `IMAGE_VERSION` | (the image's) | The version the [rules report](#rules-report) names; the image build sets it, empty = the package's |

## Local development

```bash
uv sync
uv run pytest
```

Unit tests need nothing installed. `tests/test_encode_real.py` runs real
encodes on generated clips when `ffmpeg` is on `PATH` (the HDR case also
needs the `zscale` filter). The Dolby Vision 5 reshaping runs only with
an ffmpeg that has the `libplacebo` and `zscale` filters, a Vulkan device
(a software one will do there, slowly) and a profile 5 file, which no
test ships: `TRANSCODER_DOVI5_SAMPLE=/path/to/dv5.mkv uv run pytest`.
`tests/test_fields_real.py` makes a clip of each kind of source in fields
(true 50i, 60i bottom field first, a telecined film, whole frames marked as
fields, an MPEG-2 film transfer with a logo in fields, mixed, film with a
60i part, HEVC field pictures) and runs each
end to end; it needs ffmpeg's `idet`, `bwdif`, `fieldmatch`, `decimate`,
`telecine`, `tinterlace` and `setfield` filters.

## Build the container

The image is based on `nvidia/cuda:*-runtime` and installs a pinned,
checksummed BtbN ffmpeg 7.1 static build (NVENC, libx264, libx265, zimg,
libplacebo and Vulkan), the Vulkan loader and the X11 libraries the
NVIDIA Vulkan driver links against; it asks the NVIDIA runtime for
`compute,video,utility,graphics` ([Dolby Vision 5](#dolby-vision-5)), and
keeps the CUDA kernels the driver compiles in `/tmp/cuda-cache`
(`CUDA_CACHE_PATH`, [GPU decoding](#gpu-decoding)).
GPU nodes need the NVIDIA device plugin (`nvidia.com/gpu: 1`); CPU-only
nodes run the same image without the GPU request.

```bash
docker build -t zaentrum/transcoder .
```

Build and push the image to your own registry, then update the image reference
in `k8s/deployment.yaml` for your environment.

## License

[MPL-2.0](LICENSE).
