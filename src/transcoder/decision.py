"""Skip-vs-encode decision and rendition-ladder planning for one source.

User rule (locked) for the default single rendition:
  * Source video is HEVC every HEVC device decodes — Main or Main 10,
    4:2:0, at most 10 bits — and within its cap -> SKIP (no re-encode).
    Any other HEVC (4:2:2, 4:4:4, 12-bit) -> ENCODE to 4:2:0 HEVC at its
    own size.
  * The cap ("wasteful" sources): by the item's type and the size of
    its video (the 2160 bucket from 2000 lines or 3200 wide), a movie's
    or an extra's video above 8 / 14 Mbit/s, or a movie file above
    15 GiB, an episode's video above 6 / 8 Mbit/s -> ENCODE once at its
    own size, capped there (VBV maxrate = the cap). Every source-size
    HEVC encode takes the same cap as its maxrate (Caps).
  * Anything else (H.264, AV1, MPEG-2, ...) -> ENCODE to HEVC.
  * An HEVC encode keeps the source's bit depth: Main 10 for a source
    with more than 8 bits (HDR as HDR, SDR as SDR with its colour tags),
    Main for an 8-bit one. Originals are deleted once packaged, so
    dropping a 10-bit source to 8 bits would lose it for good.
  * Dolby Vision is packaged as its base layer when other devices play
    that (profile 8.1 / 8.2 / 8.4 and the like). Profile 7 (dual layer,
    UHD Blu-ray) is packaged as its HDR10 base layer alone, its
    enhancement layer and RPU dropped: within its cap a copy the
    transcoder writes without them, above it an encode of the base layer.
    Profile 5 has no such base layer: its pictures only show right with
    their RPU applied, so it is never copied, and every rung is encoded
    from the picture libplacebo reshapes to HDR10 (PQ, BT.2020) on a
    Vulkan device. A host without one gives it no plan (SourceError):
    copied, or encoded as it is, it plays in the wrong colours. The step
    fails, the title stays unpackaged, and its original is kept.
  * A source that may hold fields, as its pictures show it (FIELDS_*,
    judge_fields), is never copied: it is encoded, video deinterlaced at its
    frame rate (the default) or its field rate (DEINTERLACE), a film field-
    matched back to its own frames (a 3:2 pulldown decimated), and film mixed
    with video field-matched where it can be, the rest deinterlaced. Whole
    frames, whatever the mark, are left as they are.

Hardware-tier checks are deliberately NOT here. The bitrate cap is the
one size rule: a copy is kept unless its video is wasteful for its kind
and resolution, so we don't ship a 50 Mbps remux of a 2160p Blu-ray
straight into HLS, and every encode is capped the same way.

On top of that rule sits the optional ladder (`LADDER` env, see the
README "Rendition contract"): extra, smaller renditions so a client that
cannot decode the top rung — or cannot sustain its bitrate — has
something to fall back to. `plan_renditions()` turns a ladder spec plus
the probed source into a concrete list of rungs: which ones are stream
copies, which ones are encodes, at what size, with which encoder.

The CPU rule: without NVENC, an HEVC encode is libx265 — hours per
title. A browser-friendly H.264 source therefore passes through
untouched at the source rung instead of being re-encoded to HEVC; only
sources nothing can play (MPEG-2, VC-1, AV1, Hi10P, ...) pay for x265.
A ladder that names the codec opts out: `source:hevc` is the HEVC-only
ladder, one rendition at the source's own size — the source's video
copied when it is HEVC, else ONE HEVC encode, NVENC or else libx265,
whatever the source.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby, zip_longest
from typing import Any

import structlog

log = structlog.get_logger(__name__)

# Codec names ffprobe reports for HEVC content. `hevc` is the canonical
# one; older mux toolchains occasionally tag it as `h265`. Both pass
# through the packager untouched, so both count as "no re-encode".
HEVC_CODEC_NAMES = {"hevc", "h265"}

# The HEVC a package carries as it is: what every HEVC decoder plays —
# ffprobe's "Main" or "Main 10", 4:2:0, at most 10 bits. The rest (Rext's
# 4:2:2 / 4:4:4 / 12-bit, SCC, ...) is re-encoded to 4:2:0.
HEVC_COPY_PROFILES = {"main", "main 10"}
HEVC_COPY_MAX_BITS = 10

# Dolby Vision. A stream's configuration record (ffprobe's stream side
# data "DOVI configuration record") names its profile and its base
# layer's signal compatibility: 1 HDR10, 2 SDR, 4 HLG, 6 Blu-ray HDR10,
# 0 none. A base layer other devices play (8.1, 8.2, 8.4, ...) is
# packaged as that base layer. Profile 5 has none: its pictures are
# IPT-PQ-c2, wrong colours on any device without Dolby Vision, and its
# colour tags say nothing. Each frame's RPU (the Dolby Vision metadata,
# which ffmpeg's HEVC decoder hands on with the frame) says how to reshape
# it, and libplacebo applies it on a Vulkan device: the result is HDR10,
# PQ and BT.2020, which every rung is encoded from. Any other base layer
# of compatibility 0 is refused: it needs a tone-mapping encode.
DOVI_SIDE_DATA = "DOVI configuration record"
DOVI_RESHAPED_PROFILES = {5}
# Profile 7, a UHD Blu-ray's dual layer in one track: an HDR10 base layer
# (PQ, BT.2020, the disc's HDR10 picture, whatever compatibility its
# record names), an enhancement layer in NAL units of type 63 and the RPU
# in type 62. It needs no tone-mapping: it is packaged as its base layer,
# the other two dropped, and so is no Dolby Vision any more. Within its
# cap the copy is the transcoder's to write (ffmpeg.DOVI_STRIP_BSF), above
# it the base layer is encoded (the decoders read no type 63, and no
# encoder here writes an RPU or a record). One whose stream is not tagged
# PQ is refused.
DOVI_BASE_LAYER_PROFILES = {7}
# The sample entries a stream whose base layer no other decoder plays
# is given (dvhe / dvh1 HEVC, dav1 AV1, dvav / dva1 AVC): Dolby Vision
# of that kind even when the record itself is missing.
DOVI_ONLY_SAMPLE_ENTRIES = {"dvhe", "dvh1", "dav1", "dvav", "dva1"}

# H.264 is only "browser-friendly" in 8-bit 4:2:0. High 10 / 4:2:2 /
# 4:4:4 decode almost nowhere in hardware, so those get re-encoded like
# any other exotic source.
H264_PASSTHROUGH_PIX_FMTS = {"yuv420p", "yuvj420p"}
H264_PASSTHROUGH_PROFILES = {"baseline", "constrained baseline", "main", "high", ""}

# Transfer characteristics that mark a source as HDR (PQ / HLG).
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}

# The sources NVDEC decodes, through ffmpeg's cuda hwaccel, into CUDA frames
# the filters and NVENC take where they are (SourceInfo.cuda_decode_blocker):
# H.264, HEVC, VP9 and AV1, 4:2:0, progressive, at 8 or 10 bits (H.264 at 8:
# NVDEC has no High 10). ffmpeg's own parsers pick the frames, NVDEC decodes
# them bit-exact with ffmpeg's software decoders, so the encodes are the same.
# What the GPU decodes beyond that (HEVC 4:4:4 or 12-bit, MPEG-2, VC-1) stays
# on the CPU, as before; so do interlaced sources, coded as fields.
CUDA_DECODE_CODECS = {"h264", "hevc", "h265", "vp9", "av1"}
CUDA_DECODE_BITS = {8, 10}
INTERLACED_FIELD_ORDERS = {"tt", "bb", "tb", "bt"}

# ------------------------------------------------------------ fields
# The master is progressive (ADR-0015). A source in fields is never copied:
# it is encoded, and made progressive at the start of the encode's filter
# chain, before any scale or format. What it is, is judged by its pictures,
# not by its mark alone (ffprobe's field order is the first picture's, or
# what a muxer wrote): a sample of its frames goes through ffmpeg's `idet`,
# as they are and after `fieldmatch` (ffmpeg.examine_fields), and
# judge_fields reads what idet says of each frame. The record (scan.found,
# Plan.scan_done) says fields wherever they are found, and a word that says
# the package lost nothing to them only where it has no combing and dropped
# no moment. No original's fate hangs on it (ADR-0015); it is kept honest
# for the people and rules that read it.
#
#   * which sources: every one at most FIELDS_MAX_HEIGHT lines tall (no
#     interlaced format is taller than 1080 lines), whatever its mark or its
#     codec, but Dolby Vision (no profile of it is interlaced); those two
#     only where they are marked as fields (SourceInfo.fields_examined);
#   * where: FIELDS_WINDOWS windows of FIELDS_WINDOW_FRAMES frames each, from
#     10, 30, 50, 70 and 90 % of the duration (none known: one from the
#     start), each read from the nearest keyframe before;
#   * what of the picture: its middle, FIELDS_CROP_X of its width off either
#     side and FIELDS_CROP_Y of its height off its top and bottom (offsets in
#     multiples of 4 lines, so each field stays the field it is), where a
#     broadcaster's logo, clock or ticker in fields and a letterbox's bars
#     are; and all of its height in strips as wide as it is, each by itself,
#     FIELDS_STRIP_Y of its height, one every FIELDS_STRIP_STEP (so a ticker
#     a twentieth of the height lies whole in one): a ticker in fields under a
#     moving film is lost in the sum over a larger picture;
#   * what idet says, of each frame: as it is (single-frame TFF, BFF,
#     progressive, undetermined, and repeated top or bottom field), and after
#     fieldmatch in either field order (what is still combed once the fields
#     are put back into whole frames where they can be);
#   * each window on its own (a part of the title): "blind" where idet
#     determines too few of its frames; "whole" where fewer than
#     FIELDS_MIN_SHARE of them (and FIELDS_MIN_FRAMES) are combed, as they are
#     and after fieldmatch; "detail" where they comb in both orders (under
#     FIELDS_MIN_ORDER_SHARE one way: the finest detail crawling by, or fields
#     of both orders); "doubtful" where the frames' own lines do not bear the
#     combing out (OWN_FIELDS_RUN: titles that roll in whole frames); else
#     "film" where fieldmatch leaves at most
#     FILM_MAX_RESIDUE of its determined frames combed, none in a run of
#     FILM_MAX_RESIDUE_RUN (orphan fields at cuts, grain: one here and
#     there); "video" where every sign of it holds (VIDEO_MIN_COMBED and the
#     constants after it); "unsure" for anything else;
#   * progressive: every window whole, and no strip in fields: one window that
#     is not rules it out, whatever the rest's share. A strip in fields
#     (STRIP_FIELDS_RUN) beside whole windows is fields seen and left as they
#     are (Fields.left_combed): no chain here takes a ticker apart from the
#     film over it. So is a doubtful window of a source that carries no mark
#     of fields (of one that does, it is an unsure one);
#   * a source marked progressive or not marked is made over only where its
#     fields in one order reach MARKED_PROGRESSIVE_MIN_SHARE of the
#     determined frames (and MARKED_PROGRESSIVE_MIN_FRAMES): below that it
#     is left as it is, its record keeping the original (Fields.left_combed:
#     the share chooses the processing, never the word);
#   * film: every window that sees is film or whole, one at least film. Its
#     fields are its own frames' (2:2, a film shifted by a field, a 3:2
#     pulldown);
#   * telecine: film at 29.97 or 30 frames a second (is_telecine_rate, as
#     numbers) whose 3:2 cadence holds in every 5-frame block idet sees a
#     repeat in (_blocks; at least TELECINE_MIN_BLOCKS). One block off it
#     and decimate would drop a film frame at it: field-matched instead.
#     Decimated, 29.97 to 23.976;
#   * video: every window that sees is video, the strips at the sides show it
#     in one at least (else it may be titles rolling over a held picture), and
#     no 3:2 cadence over VIDEO_MAX_CADENCE of the blocks: fields throughout,
#     deinterlaced
#     (DEINTERLACE). Video beside whole windows is mixed: a film body with
#     credits in fields would be deinterlaced whole, each of its frames
#     rebuilt from one field;
#   * mixed: any other mix (film or whole frames and video, a window unsure
#     or detail): the field-matched chain, at the source's rate, nothing
#     decimated;
#   * unknown: the pictures can't tell (fewer than FIELDS_MIN_DETERMINED
#     frames determined, or no fields in one order but some in both, whatever
#     the mark), or the examination failed (it read nothing, a window
#     gave a reason or read fewer frames than it should before the end, no
#     duration, a probe without the picture's size, an HEVC field-pictures
#     check that could not tell): the safe chain, found "unknown".
#
# The safe chain matches fields (fieldmatch), which knows 8 bits a sample and
# no more: ffmpeg cuts deeper pictures down for it without a word. So a source
# of more than FIELDMATCH_MAX_BITS never takes it: where every window that sees
# is in fields, film too, it is deinterlaced at the frame rate; where whole
# frames are among them, or may be (Fields.spared), only the frames idet marks
# as combed are. Its record says "deinterlaced-frame" either way, and which.
#
# Whole frames are never softened: a title whose sample is whole frames, with a
# part in fields, takes that last chain whatever its bits (fieldmatch marks
# every film frame under a ticker as combed), and what is doubtful is said
# ("mixed", "unexamined"), not repaired.
#
# A chain that takes a field order runs only where something names one (idet
# or the mark, below). Where nothing does, the order is not guessed: the
# source is left as it is, copied or encoded as any other, and its record
# says "unexamined" (the pictures could not tell) or "fields-left" (fields
# seen), found as above.
#
# The sample chooses the chain, never a word that says the package lost
# nothing to its fields: that stands only once the whole title is read
# through as it is encoded (verify_title).
FIELDS_WINDOWS = (0.1, 0.3, 0.5, 0.7, 0.9)
FIELDS_WINDOW_FRAMES = 200
FIELDS_CROP_X = 0.10
FIELDS_CROP_Y = 0.15
FIELDS_STRIP_Y = 0.15
FIELDS_STRIP_STEP = 0.10
# A strip is in fields where idet calls this many of its frames in a row one
# way, or half of FIELDS_WINDOW_FRAMES (video idet calls whole every now and
# then), by idet's own first verdict. A ticker holds for as long as it runs
# (the made clips': 89 frames at the least); whole frames' strips comb a few
# frames in a row at the most (8, titles rolling two lines a frame 13), and 86
# of 200 one way.
STRIP_FIELDS_RUN = 15
STRIP_FIELDS_SHARE = 0.5
# Titles that roll by whole or half lines a frame comb as video does, by one
# order from first to last or by their own lines too, there in every second
# frame; thin letters leave idet undetermined in most of them and comb in the
# rest. And letters of some sizes comb by their own lines in every frame, as
# video does (198 of 200): but they stand in the middle, and the strips at its
# sides comb with them in few frames or none, by their own lines (17 of 200 at
# the most), where video fills the picture (200 of 200). A window that combs is
# in fields only where this share of its frames is determined, their own lines
# comb this many frames in a row one way (FieldsWindow.own), and its sides comb
# the same way, by theirs (FieldsWindow.side_own), in this share as many frames
# as it does; or where it repeats fields as a 3:2 pulldown does. Else it is
# doubtful, and nothing is made over for it: sides that show nothing (black
# bars wider than they are) prove no fields. Titles that fill the width comb at
# the sides too, those that roll exactly ROLL_LINES a frame: there each frame is
# the one before it moved by as many lines, as no frame woven of two moments is.
# Where that holds in ROLL_MIN_SHARE of the frames that comb, those shown
# again left out (FieldsWindow.rolled), the window is doubtful as well. (Video in fields that
# tilts by about a line a field, up to 1.15 measured, cannot be told from them:
# left woven.)
OWN_MIN_DETERMINED = 0.5
OWN_FIELDS_RUN = 5
SIDE_MIN_OF_MIDDLE = 0.5
ROLL_LINES = 2
ROLL_MIN_SHARE = 0.5
# A frame is the one before it moved where the mean square of what is left between
# the two is less than this share of what it is between them as they are (a
# quarter, squared): titles 0.04 at the most, coded low or under grain of 8 levels
# (of 14: 0.10); video in fields 0.08 at the least, tilting by a line and a
# quarter a field.
ROLL_MAX_LEFT = 0.0625
FIELDS_MAX_HEIGHT = 1088
FIELDMATCH_MAX_BITS = 8
FIELDS_MIN_DETERMINED = 50
FIELDS_MIN_SHARE = 0.05
FIELDS_MIN_FRAMES = 10
MARKED_PROGRESSIVE_MIN_SHARE = 0.20
MARKED_PROGRESSIVE_MIN_FRAMES = 50
FIELDS_MIN_ORDER_SHARE = 0.8
FILM_MAX_RESIDUE = 0.05
FILM_MAX_RESIDUE_RUN = 5
# Video, only with every sign of it (the made clips' figures, README "Fields"):
# combed as it is (least of video 79 %, a film crawling by 63 %); left combed by
# fieldmatch (video 77 %, a film under rolling titles 60 %); no whole frames in
# a row (video 3, a part in whole frames 42); no more repeated fields within
# PULLDOWN_SPAN frames than cuts make (video 2, a 3:2 part 4); and the strips
# at its sides, FIELDS_SIDE_X of the middle's width each, combed (video 75 %,
# titles over a 3:2 film 41 %) where idet determines enough of their frames.
VIDEO_MIN_COMBED = 0.7
VIDEO_MIN_RESIDUE = 0.7
WHOLE_RUN = 10
PULLDOWN_SPAN = 10
PULLDOWN_REPEATS = 3
FIELDS_SIDE_X = 0.15
SIDE_MIN_DETERMINED = 0.5
SIDE_MIN_COMBED = 0.6
# A film field-matched at its own rate (2:2, shifted by a field) is released
# only where its sample is mostly determined: video whose motion is too small
# for idet to call most of its frames (a slow object over a still) looks
# whole once fieldmatch pairs its fields, every second moment gone.
FILM_MIN_DETERMINED_SHARE = 0.5
TELECINE_RATES = ("30000/1001", "30/1")
# How near 29.97 or 30 a rate must be, however written (an MP4's 7180812/239593,
# an AVI's 2997/100), to be a 3:2 pulldown's.
TELECINE_RATE_SLACK = 0.005
# A film at its own rate is released only where it repeats no fields: the
# repeats of a euro pulldown (one field in every 12 frames repeated) or of a
# 3:2 pulldown the rate does not name show a film not at its own frames.
FILM_MAX_REPEATS = 0.005
# The output of a title read through may hold no more combed
# frames than this share of those idet determines in it (and this many), never
# this many in a row: what idet misreads in a progressive frame, here and there.
VERIFY_MAX_COMBED_OUT = 0.002
VERIFY_MAX_COMBED_FRAMES = 2
VERIFY_MAX_COMBED_RUN = 2
# A part of a video in the other field order, too short to make a chunk's share:
# this many frames in a row combed that way (idet calls a lone frame of fine
# detail TFF or BFF; woven fields come in runs).
VERIFY_MAX_FIELDS_RUN = 5
# Found "progressive" only where nothing at all was seen and nothing hidden
# (verify_title): no frames combed this many in a row one way anywhere in the
# frame (fine detail comes alone, a woven insert or ticker in runs), and no
# stretch of this many frames in a row, neither black (blackframe: at least
# 98 % of the pixels under a luma of 32) nor determined by idet (woven flat
# colour reads undetermined): the eye of idet saw nothing there, which is no
# evidence of whole frames.
VERIFY_SEEN_RUN = 2
VERIFY_BLIND_RUN = 50
# decimate's drop in a cycle stands as a duplicate's only where its frame's
# mean difference from the one before it (scdet's lavfi.scd.mafd) is under
# this share of the cycle's next lowest, or that next lowest is this small
# (a still: nothing to lose).
DECIMATE_DUP_RATIO = 0.25
DECIMATE_STILL_MAFD = 0.002
TELECINE_CYCLE = 5
TELECINE_MIN_BLOCKS = 20
# Video repeats no fields: a source whose repeats keep a 3:2 cadence over half
# the blocks that see one is a film, also where fieldmatch could not put it
# back (grain over a soft picture): mixed, never deinterlaced as video.
VIDEO_MAX_CADENCE = 0.5
UNMARKED_FIELD_ORDERS = {"", "unknown"}
# The field order the deinterlacing takes is named, never left to the
# stream's own flag (a copy of a source may have lost the container's mark:
# it reads "unknown"; an unmarked stream's frames say bottom first by
# default). idet's, where it calls at least FIELDS_MIN_ORDER_SHARE of the
# frames it calls TFF or BFF one way (Fields.order_seen); else the mark's —
# the source's field order as ffprobe gives it, or a stored source record
# gives it (examine_fields' `mark`) — by the field it names first, tt and tb
# top first, bb and bt bottom first (ffmpeg writes tb for a top-field-first
# encode and bt for a bottom-field-first one); else none, and nothing that
# takes an order is run. A field-rate
# deinterlace is made, and recorded as one, only in idet's order: in a wrong
# order it costs about 7.5 dB, and moves every moment back and forth.
MARK_ORDERS = {"tt": "tff", "tb": "tff", "bb": "bff", "bt": "bff"}
# The rate a source in fields is deinterlaced at (DEINTERLACE): "field", its
# field rate (50 or 59.94 frames a second from 25 or 29.97), so no motion is
# dropped; or "frame", its frame rate, one frame of every two fields, the
# other field's moment dropped. A telecined film is brought back to its own
# frames either way (29.97 to 23.976). The default is "frame" until a
# 1080p50 package plays everywhere it must: the streaming side's live H.264
# rendition at the level 50 or 59.94 frames need (or at half the rate), the
# players asking for the HEVC level 1080p50 needs (4.1), and NVENC's encode
# of it within the caps.
DEINTERLACE_RATES = ("field", "frame")
DEFAULT_DEINTERLACE = "frame"
# What the pictures were found to be (Fields.found): "progressive", "film"
# (fields of whole frames, field-matched), "telecine" (film in a 3:2
# cadence, decimated), "fields" (video), "mixed" (film or whole frames, and
# video), "unknown" (the pictures can't tell), "field_pictures" (HEVC coded as
# field pictures, a picture a field: field_seq_flag in its parameter sets;
# ffmpeg decodes them as frames half as tall at the field rate, the stream
# marked progressive; no idet can weave those, and they are copied or encoded
# as they are, their fields kept as pictures).
FIELDS_FOUND = ("progressive", "film", "telecine", "fields", "mixed", "unknown",
                "field_pictures")
# scan.found for whole frames said on a partial basis (Plan.found_word): the
# sample's windows alone, a copy not read through, a source not examined
# (taller than FIELDS_MAX_HEIGHT, Dolby Vision), a read-through that did not
# reach the end, a stretch idet could not see. "progressive" is written only
# where the whole title, the whole frame, was read through with no failure
# and nothing was found.
FOUND_UNEXAMINED = "unexamined"
# What was done to a package's video as far as its source's fields go, in
# the words renditions.json's `scan.done` says it (Plan.scan_done):
# "inverse-telecine" (a film at its own frames: a 3:2 pulldown decimated, or
# 2:2 field-matched), "progressive" (whole frames, as found),
# "deinterlaced-field" (video, one frame a field, in the order idet saw:
# every moment of it), "deinterlaced-frame" (one frame of two fields: video,
# every second moment dropped; what fieldmatch cannot take for its bits; and
# whole frames with a part in fields: there, and in the deeper ones that hold
# whole frames, only the frames idet marks as combed: `filter` says which),
# "field-matched" (film and video mixed, or a film not
# decimated or not sure, at the source's rate: whole frames where fieldmatch
# found them, the rest deinterlaced at the frame rate), "fields-kept" (HEVC
# field pictures, as they are), "fields-left" (fields in one order too few to
# make a source marked progressive, or not marked, over, or in a strip of the
# picture alone, titles that roll and so comb by chance, or fields whose order
# nothing names: left as they are, woven, and found so), "unexamined" (the
# pictures could not tell, or were not read: the safe
# chain, or nothing where no order is named), "none" (marked progressive or
# not marked, whole frames: nothing done). No word decides an original's fate
# (ADR-0015).
SCAN_DONE = ("inverse-telecine", "progressive", "deinterlaced-field", "deinterlaced-frame",
             "field-matched", "fields-kept", "fields-left", "unexamined", "none")
# The words that say the package lost nothing of its source to its fields
# and holds none: each stands only where the whole title, read through as it
# was encoded, bears it out (verify_title); elsewhere the title is made again
# with the chain that is safe for what it holds (Plan.remade_done).
SCAN_RELEASES = ("inverse-telecine", "progressive", "deinterlaced-field")
# The words an encode is read through for (Plan.needs_verification): those,
# "none" (whole frames by the sample, marked progressive or not marked), so
# that fields anywhere in a title that is encoded are found, and
# "deinterlaced-frame" of video, so that whole frames and film anywhere in it
# are: they are never deinterlaced. "fields-left" is read through too where
# the sample's windows are whole frames (Plan.says_whole).
SCAN_READ_THROUGH = (*SCAN_RELEASES, "none", "deinterlaced-frame")

# A pixel format's chroma subsampling and bits per sample, read off the
# name ffprobe reports: planar `yuv420p10le` (4:2:0, 10), semi-planar
# `p010le` / `nv12` (4:2:0, 10 / 8), packed `y210le` (4:2:2, 10), grey
# `gray12le` (4:0:0, 12), planar RGB `gbrp10le` (4:4:4, 10). The chroma
# is "420", "422", "444", "440", "411", "410" or "400" (grey).
_PLANAR_YUV = re.compile(r"^yuv[aj]?(4[0-4][0-4]|41[01])p(\d+)?(?:le|be)?$")
_SEMI_PLANAR = re.compile(r"^p([024])(\d\d)(?:le|be)?$")
_SEMI_PLANAR_CHROMA = {"0": "420", "2": "422", "4": "444"}
_GREY = re.compile(r"^(?:gray|grey|ya)(\d+)?(?:le|be)?$")
_PLANAR_RGB = re.compile(r"^gbra?p(\d+)?(?:le|be)?$")
_NAMED_LAYOUTS: dict[str, tuple[str, int]] = {
    "nv12": ("420", 8), "nv21": ("420", 8), "nv16": ("422", 8), "nv20le": ("422", 10),
    "nv20be": ("422", 10), "nv24": ("444", 8), "nv42": ("444", 8),
    "yuyv422": ("422", 8), "uyvy422": ("422", 8), "yvyu422": ("422", 8),
    "y210le": ("422", 10), "y212le": ("422", 12), "xv30le": ("444", 10),
    "xv36le": ("444", 12), "vuya": ("444", 8), "vuyx": ("444", 8), "ayuv64le": ("444", 16),
}


def pix_fmt_layout(pix_fmt: str) -> tuple[str | None, int | None]:
    """(chroma, bits per sample) of an ffprobe pixel format name:
    "yuv422p10le" -> ("422", 10), "p010le" -> ("420", 10), "nv16" ->
    ("422", 8); (None, None) for a name it doesn't know."""
    name = (pix_fmt or "").lower()
    if name in _NAMED_LAYOUTS:
        return _NAMED_LAYOUTS[name]
    if m := _PLANAR_YUV.match(name):
        return m.group(1), int(m.group(2) or 8)
    if m := _SEMI_PLANAR.match(name):
        return _SEMI_PLANAR_CHROMA[m.group(1)], int(m.group(2))
    if m := _GREY.match(name):
        return "400", int(m.group(1) or 8)
    if m := _PLANAR_RGB.match(name):
        return "444", int(m.group(1) or 8)
    return None, None


def _int(raw: object) -> int | None:
    """An ffprobe integer (7, "10"), or None ("N/A", absent)."""
    try:
        return int(str(raw))
    except (TypeError, ValueError):
        return None


def _positive(raw: object) -> int | None:
    """An ffprobe integer above 0, or None."""
    value = _int(raw)
    return value if value is not None and value > 0 else None


# The statistics tags a Matroska muxer writes per track (mkvmerge's BPS,
# BPS-eng from older versions): the track's average bit rate, and with it
# the track's bytes and its duration.
STATISTICS_TAGS = ("BPS", "BPS-eng")
STATISTICS_BYTES_TAGS = {"BPS": "NUMBER_OF_BYTES", "BPS-eng": "NUMBER_OF_BYTES-eng"}
STATISTICS_DURATION_TAGS = ("DURATION", "DURATION-eng")
# The containers whose clock may jump, and whose jumps ffmpeg closes: a step of
# one stream's times forward by more than TS_JUMP_SECONDS (its
# dts_delta_threshold), or back by more than TS_BACK_SECONDS. It keeps one
# correction for the input file and adds it to every stream of it.
JUMPING_CONTAINERS = ("mpeg", "mpegts")
TS_JUMP_SECONDS = 10.0
TS_BACK_SECONDS = 0.1

# A statistics tag is only true of the stream it was written for. A tool
# that re-encodes or remuxes a file and keeps its tags leaves the old
# stream's on the new one (ffmpeg copies a stream's BPS and NUMBER_OF_BYTES
# as they were, and writes only its DURATION anew): a 24 Mbit/s remux's on
# a 10 Mbit/s re-encode, say. No stream is bigger than the file it is in,
# so a tag is stale, and left out, when it says so by more than
# STALE_TAG_SLACK: a NUMBER_OF_BYTES above the file's size, or a BPS above
# the file's size x 8 over the stream's own duration (the shortest of the
# file's and the stream's DURATION tags: a video that ends before a
# subtitle does runs above the file's average). A real stream stays under
# that by the rest of the file (a film's audio alone is a few percent of
# it), and a stale tag is far over it (the remux's: 2.4 times); the 2 % is
# room for rounding — whole bit/s and ms, and a DURATION a later remux
# wrote a frame apart from the one the BPS was taken over.
STALE_TAG_SLACK = 0.02

_DURATION_TAG = re.compile(r"^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$")


def _duration_tag_ms(raw: object) -> int | None:
    """A Matroska DURATION tag ("01:57:09.042000000") in ms; None for
    anything else, or 0."""
    m = _DURATION_TAG.match(str(raw or "").strip())
    if m is None:
        return None
    seconds = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return round(seconds * 1000) or None


def _tag_map(stream: dict[str, Any]) -> dict[str, tuple[str, object]]:
    """A stream's tags by their upper-case names: (the name as written, its
    value)."""
    return {str(k).upper(): (str(k), v) for k, v in (stream.get("tags") or {}).items()}


def _own_ms(tags: dict[str, tuple[str, object]], duration_ms: int | None) -> int | None:
    """A stream's own duration, ms, as its DURATION tags say it: the
    shortest of them and of the file's duration (no stream runs longer
    than its file). None without such a tag, or without the file's
    duration: the file's alone may run on past the stream."""
    if duration_ms is None:
        return None
    own = [ms for n in STATISTICS_DURATION_TAGS
           if (ms := _duration_tag_ms(tags.get(n.upper(), ("", None))[1])) is not None]
    return min([duration_ms, *own]) if own else None


def _stale(tags: dict[str, tuple[str, object]], name: str, rate: int,
           size: int | None, ms: int | None) -> bool:
    """Whether the statistics tag `name`, its rate `rate`, says its stream
    is bigger than a file of `size` bytes, by more than STALE_TAG_SLACK:
    the NUMBER_OF_BYTES written with it (NUMBER_OF_BYTES-eng with BPS-eng)
    above the size, or its rate above the size x 8 over `ms`, the duration
    it is judged over (None: its rate is not judged). What isn't known
    proves nothing."""
    if size is None:
        return False
    limit = size * (1 + STALE_TAG_SLACK)
    nbytes = _positive(tags.get(STATISTICS_BYTES_TAGS[name].upper(), ("", None))[1])
    if nbytes is not None and nbytes > limit:
        return True
    return ms is not None and rate * ms > limit * 8 * 1000


def _statistics_rate(tags: dict[str, tuple[str, object]], size: int | None,
                     ms: int | None) -> tuple[int | None, str, bool]:
    """A stream's BPS statistics tag, its name, and whether it is stale in
    a file of `size` bytes, its rate judged over `ms` (_stale)."""
    for name in STATISTICS_TAGS:
        if name.upper() in tags:
            key, value = tags[name.upper()]
            if (rate := _positive(value)) is not None:
                return rate, key, _stale(tags, name, rate, size, ms)
    return None, "", False


def video_duration_ms(probe: dict[str, Any]) -> int | None:
    """The video stream's own duration, ms: its DURATION tag (the shortest of
    them and of the file's), else its stream duration; None unknown."""
    video = probe.get("video") or {}
    own = _own_ms(_tag_map(video), _positive(probe.get("duration_ms")))
    if own:
        return own
    try:
        return round(float(video.get("duration")) * 1000) or None
    except (TypeError, ValueError):
        return None


def video_bit_rate(probe: dict[str, Any]) -> tuple[int | None, str, tuple[str, ...]]:
    """The video stream's own average bit rate, bit/s, where it was read,
    and the statistics tags left out on the way — the cap is judged on it,
    not on the whole file:

      1. "stream": ffprobe's bit_rate of the video stream (MP4, TS with a
         known rate, ...);
      2. "tag:BPS" / "tag:BPS-eng": the Matroska statistics tag, which a
         Matroska muxer writes per track and ffprobe does not turn into
         a bit_rate — unless it is stale (STALE_TAG_SLACK): then it is
         left out ("tag:BPS 24.0Mbps") and the rate read as in 3. Its BPS
         is judged over the video's own DURATION only: the file's
         duration may run on past the video (a subtitle's last cue), and
         a right tag left out on it would leave the rate to 3, which then
         reads low;
      3. "size-minus-audio": the file's size x 8 over the video's own
         duration (the file's, without a DURATION tag), less the audio
         streams' bit rates — each its bit_rate, else its BPS tag, judged
         over its own DURATION, else over the file's duration (an audio
         tag left out wrongly only makes the estimate err high). One with
         neither, or whose tag is stale, counts 0; and once the video's
         tag is stale, so does every audio stream read from a tag: the
         tool that kept the video's kept theirs, a lossless track's on its
         lossy re-encode, say. A stream with a DURATION of its own holds
         its rate over that only: it takes off its rate x its DURATION
         over the video's, at most its rate (a 5.1 PCM track of 4.6
         Mbit/s that ends at 4 s of an 8 s video takes off 2.3 Mbit/s,
         not 4.6, which read a 10.1 Mbit/s video as 7.8), and so can only
         raise the estimate. The rest of the file goes with the video, so
         the estimate errs high as long as the audio rates taken off are
         those streams' own, no audio stream without a DURATION of its
         own ends well before the video, and the video has a DURATION
         tag: without one, a file that runs on past its video reads low.
         An audio tag left out reads "a:1 tag:BPS 30.0Mbps", a:1 the
         second audio stream as ffmpeg counts them;
      4. "unknown": none of those (no size or duration) — the bit rate
         rule then breaks nothing.
    """
    video = probe.get("video") or {}
    if (rate := _positive(video.get("bit_rate"))) is not None:
        return rate, "stream", ()
    size = _positive(probe.get("size_bytes"))
    duration_ms = _positive(probe.get("duration_ms"))
    vtags = _tag_map(video)
    video_ms = _own_ms(vtags, duration_ms)
    stale: list[str] = []
    rate, tag, is_stale = _statistics_rate(vtags, size, video_ms)
    if rate is not None:
        if not is_stale:
            return rate, f"tag:{tag}", ()
        stale.append(f"tag:{tag} {rate / 1_000_000:.1f}Mbps")
    if size is not None and duration_ms is not None:
        carried = bool(stale)
        span = video_ms or duration_ms
        audio = 0
        for i, stream in enumerate(probe.get("audio") or []):
            atags = _tag_map(stream)
            own = _own_ms(atags, duration_ms)
            if (rate := _positive(stream.get("bit_rate"))) is None:
                rate, tag, is_stale = _statistics_rate(atags, size, own or duration_ms)
                if rate is not None and (is_stale or carried):
                    stale.append(f"a:{i} tag:{tag} {rate / 1_000_000:.1f}Mbps")
                    rate = None
            if rate is not None and own is not None and own < span:
                # It ends before the video: its share of the video's span.
                rate = rate * own // span
            audio += rate or 0
        rate = round(size * 8 * 1000 / span) - audio
        if rate > 0:
            return rate, "size-minus-audio", tuple(stale)
    return None, "unknown", tuple(stale)

# The rung codec each ladder token gets when the spec doesn't name one:
# the source-resolution rung stays HEVC (the catalog rule above), every
# scaled rung is H.264 because that is what every device decodes.
DEFAULT_SOURCE_CODEC = "hevc"
DEFAULT_SCALED_CODEC = "h264"
RUNG_CODECS = {"hevc", "h264"}

# Bitrate caps (VBV maxrate, Mbps) for scaled rungs by box height. The
# encoders run capped-quality (CRF / CQ), so these bound the peaks, not
# the average — film content usually lands well below. A source-size
# HEVC rung takes its cap from Caps instead (NVENC_MAXRATE_* override).
_RUNG_MAXRATE_MBPS: dict[int, dict[str, float]] = {
    2160: {"h264": 16.0, "hevc": 14.0},
    1440: {"h264": 9.0, "hevc": 8.0},
    1080: {"h264": 6.0, "hevc": 8.0},
    720: {"h264": 3.0, "hevc": 2.5},
    540: {"h264": 2.0, "hevc": 1.6},
    480: {"h264": 1.5, "hevc": 1.2},
    360: {"h264": 0.8, "hevc": 0.6},
}

_RUNG_TOKEN = re.compile(r"^(source|\d{3,4}p)$")
_MAXRATE_TOKEN = re.compile(r"^(\d+(?:\.\d+)?)([km])$")

# ---------------------------------------------------------------- the cap
# A source's bucket, from its video streams (cover art aside): 2160 when
# one is 2000 lines tall or 3200 wide — so a 3840x1600 scope picture and a
# 4096-wide DCI one are 2160 — and 1080 otherwise (1920x800 is 1080).
UHD_MIN_HEIGHT = 2000
UHD_MIN_WIDTH = 3200
GIB = 1024 ** 3

# The maxrate of a source-size HEVC encode whose cap is switched off
# (0) and that NVENC_MAXRATE_* does not set: the movies' default caps.
FALLBACK_MAXRATE_BPS = {1080: 8_000_000, 2160: 14_000_000}


def cap_bucket(width: int, height: int) -> tuple[int, str | None]:
    """The cap bucket of a picture this wide and tall, and what put it in
    the 2160 one: (2160, "height") from 2000 lines, (2160, "width") from
    3200 wide, else (1080, None)."""
    if height >= UHD_MIN_HEIGHT:
        return 2160, "height"
    if width >= UHD_MIN_WIDTH:
        return 2160, "width"
    return 1080, None


def cap_kind(item_type: str) -> str:
    """The caps an item takes: an episode's, or a movie's (a movie, an
    extra, or anything else)."""
    return "episode" if item_type == "episode" else "movie"


@dataclass(frozen=True)
class Caps:
    """The bitrate caps of a package's video, bit/s, by the item's kind
    (cap_kind) and its source's bucket (cap_bucket), and the movies'
    file-size rule, bytes. A source the packager would copy is copied only within
    them, and every source-size HEVC encode takes the cap as its VBV
    maxrate (bufsize twice that). 0 switches a rule off."""
    movie_1080: int = 8_000_000
    movie_2160: int = 14_000_000
    movie_max_bytes: int = 15 * GIB
    episode_1080: int = 6_000_000
    episode_2160: int = 8_000_000

    def rate(self, item_type: str, bucket: int) -> int:
        """The bitrate cap, bit/s; 0 = none."""
        if cap_kind(item_type) == "episode":
            return self.episode_2160 if bucket == 2160 else self.episode_1080
        return self.movie_2160 if bucket == 2160 else self.movie_1080

    def max_bytes(self, item_type: str) -> int:
        """The file-size rule, bytes; 0 = none (episodes never have one)."""
        return self.movie_max_bytes if cap_kind(item_type) == "movie" else 0


@dataclass(frozen=True)
class CapCheck:
    """The cap rules as they apply to one source: its kind and bucket, the
    two rules (0 = off), and which one the source breaks — "bitrate" or
    "size" — if any. `bucket_by` says what made it 2160: "height" or
    "width" (None in the 1080 bucket)."""
    item_type: str
    bucket: int
    rate_bps: int
    max_bytes: int
    over: str | None
    bucket_by: str | None = None


DEFAULT_CAPS = Caps()
# A plan's cap when it was made without any (rules off).
NO_CAP = CapCheck("movie", 1080, 0, 0, None)


@dataclass(frozen=True)
class Decision:
    """Outcome of `_should_transcode_video(probe)`."""
    skip: bool
    reason: str
    source_codec: str
    width: int
    height: int


def decide(probe: dict[str, Any]) -> Decision:
    """Take a parsed ffprobe payload (shape from `transcoder.ffmpeg.ffprobe`)
    and return the skip-vs-encode decision plus a one-line reason for
    the audit row.

    Defensive: a missing/empty video stream -> encode (so we go through
    NVENC and produce a known-good prepared.mkv) rather than skip with
    bad data. If the file really is video-less, ffmpeg will fail
    loudly downstream.

    The codec check only: the encode path plans with plan_renditions,
    whose copy rule is the authority (HEVC Main or Main 10, 4:2:0, at
    most 10 bits; see SourceInfo.hevc_copy_blocker).
    """
    video = probe.get("video") or {}
    codec = (video.get("codec_name") or "").lower()
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)

    if not codec:
        return Decision(
            skip=False,
            reason="no_video_stream_in_probe",
            source_codec="",
            width=width,
            height=height,
        )

    if codec in HEVC_CODEC_NAMES:
        return Decision(
            skip=True,
            reason=f"source_already_hevc:{codec}",
            source_codec=codec,
            width=width,
            height=height,
        )

    return Decision(
        skip=False,
        reason=f"non_hevc_source:{codec}",
        source_codec=codec,
        width=width,
        height=height,
    )


# ------------------------------------------------------------------ ladder
class LadderError(ValueError):
    """Raised for an unparseable LADDER spec. Surfaces at startup so a
    typo never silently degrades to the single-rendition default."""


class SourceError(ValueError):
    """A source no ladder packages as it is: copied, or encoded without a
    tone-map, its package would play in the wrong colours (Dolby Vision
    profile 5 on a host without a Vulkan device, a base layer of
    compatibility 0, say). The
    transcode step fails with this message and nothing is handed off, so
    the title stays unpackaged and its original is never retired."""


@dataclass(frozen=True)
class VulkanDevice:
    """The Vulkan device ffmpeg's libplacebo filter renders on, as the
    startup preflight found it (ffmpeg.vulkan_preflight). `index` is the
    device's place in ffmpeg's listing, which the encode names in
    `-init_hw_device vulkan=vk:<index>` ("" = ffmpeg's default device);
    None means there is none, and `error` says why. `name` is the device
    as ffmpeg lists it, `loader` the Vulkan loader's version."""
    index: str | None = None
    name: str = ""
    loader: str | None = None
    error: str = "no Vulkan preflight was run"

    @property
    def ok(self) -> bool:
        return self.index is not None


NO_VULKAN = VulkanDevice()


@dataclass(frozen=True)
class RungSpec:
    """One token of the LADDER env var, e.g. `720p:h264:3M`."""
    name: str                   # "source" or "<height>p"
    height: int | None          # None for "source"
    codec: str                  # "hevc" | "h264"
    maxrate_bps: int | None     # explicit cap, None = defaults table
    # The token names its codec (`source:hevc`) instead of leaving it to
    # the default: a requirement, which the CPU rule never trades for an
    # H.264 pass-through (plan_renditions, rule 3).
    codec_named: bool = False


def parse_ladder(spec: str | None) -> list[RungSpec]:
    """Parse `LADDER`. Grammar: comma-separated rungs, each
    `<source|NNNp>[:<hevc|h264>][:<maxrate, e.g. 3M or 1500k>]`.

    Empty / unset -> the single source rung (today's behaviour), so an
    install that never sets LADDER keeps exactly one rendition per item.
    `source:hevc` is that rung with its codec named, which makes HEVC a
    requirement: the HEVC-only ladder, on a CPU host too.
    """
    tokens = [t.strip().lower() for t in (spec or "").split(",") if t.strip()]
    if not tokens:
        return [RungSpec("source", None, DEFAULT_SOURCE_CODEC, None)]
    rungs: list[RungSpec] = []
    for tok in tokens:
        parts = [p.strip() for p in tok.split(":")]
        name = parts[0]
        if not _RUNG_TOKEN.match(name):
            raise LadderError(f"bad ladder rung {tok!r}: expected 'source' or e.g. '720p'")
        height = None if name == "source" else int(name[:-1])
        if height is not None and not 144 <= height <= 4320:
            raise LadderError(f"bad ladder rung {tok!r}: height out of range")
        codec = DEFAULT_SOURCE_CODEC if height is None else DEFAULT_SCALED_CODEC
        codec_named = False
        maxrate: int | None = None
        for extra in parts[1:]:
            if extra in RUNG_CODECS:
                codec, codec_named = extra, True
            elif m := _MAXRATE_TOKEN.match(extra):
                scale = 1_000_000 if m.group(2) == "m" else 1_000
                maxrate = int(float(m.group(1)) * scale)
            else:
                raise LadderError(
                    f"bad ladder rung {tok!r}: {extra!r} is neither a codec "
                    f"({'/'.join(sorted(RUNG_CODECS))}) nor a maxrate like 3M"
                )
        rungs.append(RungSpec(name, height, codec, maxrate, codec_named))
    return rungs


@dataclass(frozen=True)
class SourceInfo:
    """The probe facts the planner needs, pulled out of the raw ffprobe
    stream dict once so the rest of the code doesn't re-parse it."""
    codec: str
    width: int
    height: int
    pix_fmt: str
    profile: str
    fps: float
    frame_rate: str      # ffprobe's fraction string, e.g. "24000/1001"
    hdr: bool
    bit_rate: int | None
    start_time: float | None = None  # first video timestamp in the source
    sar: float = 1.0                 # sample (pixel) aspect ratio
    # Bits per sample (the pixel format's, else ffprobe's
    # bits_per_raw_sample; 8 when neither says) and chroma subsampling
    # ("420", "422", "444", ...; None when the pixel format is unknown).
    bit_depth: int = 8
    chroma: str | None = None
    # Dolby Vision, from the stream's configuration record: its profile
    # and base-layer compatibility id (None without a record), and the
    # stream's sample entry (ffprobe's codec_tag_string, lower-case).
    dv_profile: int | None = None
    dv_compat: int | None = None
    codec_tag: str = ""
    # ffprobe's colour transfer, lower-case ("smpte2084"; "" when unset).
    transfer: str = ""
    # ffprobe's field order ("progressive", "tt", "bb", ...; "" when it
    # says none): an interlaced source is decoded on the CPU.
    field_order: str = ""
    # What the cap is judged on (cap_check): the tallest and the widest
    # video stream's height and width, the file's size (bytes, None
    # unknown), and the video's own bit rate (bit/s, None unknown) with
    # where it was read and the statistics tags left out as stale
    # (video_bit_rate).
    max_height: int = 0
    max_width: int = 0
    size_bytes: int | None = None
    # The container's duration, seconds (None unknown), and the video's own
    # (its stream's DURATION tag, else its duration; else the container's):
    # what a read-through must cover (ffmpeg.read_verification).
    duration_s: float | None = None
    video_duration_s: float | None = None
    # Where the video's first picture lies after ffmpeg shifts the file to
    # start at 0 (its start less the file's): a timeline made from 0 is put
    # back there (ffmpeg.carry_captions).
    video_offset_s: float = 0.0
    # An MPEG stream (JUMPING_CONTAINERS): a jump of its clock is closed, but
    # for the frame it is met at (ffmpeg.LONE_CLOCK_JUMP).
    clock_jumps: bool = False
    video_bit_rate: int | None = None
    video_bit_rate_from: str = "unknown"
    stale_tags: tuple[str, ...] = ()
    # ffprobe's r_frame_rate ("" when it has none): the rate ffmpeg's own
    # filters are told, where frame_rate is the average.
    stream_rate: str = ""

    @property
    def display_width(self) -> int:
        """Width in square pixels: a 720x576 16:9 DVD (SAR 64:45) is
        1024 wide on screen. Rungs are sized from this, with square
        pixels, so a scaled rung never inherits an odd SAR."""
        if abs(self.sar - 1.0) < 1e-3:
            return self.width
        return max(2, round(self.width * self.sar / 2) * 2)

    @classmethod
    def from_probe(cls, probe: dict[str, Any]) -> SourceInfo:
        v = probe.get("video") or {}
        rate = v.get("avg_frame_rate") or ""
        if not _fraction(rate):
            rate = v.get("r_frame_rate") or ""
        sar = _fraction((v.get("sample_aspect_ratio") or "").replace(":", "/")) or 1.0
        try:
            bit_rate = int(v.get("bit_rate")) if v.get("bit_rate") else None
        except (TypeError, ValueError):
            bit_rate = None
        raw_start = v.get("start_time")
        try:
            start_time = float(raw_start) if raw_start not in (None, "N/A") else None
        except (TypeError, ValueError):
            start_time = None
        pix_fmt = (v.get("pix_fmt") or "").lower()
        chroma, depth = pix_fmt_layout(pix_fmt)
        dovi = next((sd for sd in v.get("side_data_list") or []
                     if isinstance(sd, dict) and sd.get("side_data_type") == DOVI_SIDE_DATA), {})
        dv_profile = _int(dovi.get("dv_profile"))
        videos = [s for s in probe.get("videos") or [v] if isinstance(s, dict)]
        video_rate, video_rate_from, stale_tags = video_bit_rate(probe)
        return cls(
            codec=(v.get("codec_name") or "").lower(),
            width=int(v.get("width") or 0),
            height=int(v.get("height") or 0),
            pix_fmt=pix_fmt,
            profile=(v.get("profile") or "").lower(),
            fps=_fraction(rate) or 24.0,
            frame_rate=rate or "24/1",
            stream_rate=(v.get("r_frame_rate") or "") if _fraction(v.get("r_frame_rate") or "")
            else "",
            # Dolby Vision 5 is PQ inside its IPT-PQ-c2 pictures, whatever
            # (usually nothing) its colour tags say: HDR, reshaped to HDR10.
            hdr=((v.get("color_transfer") or "").lower() in HDR_TRANSFERS
                 or dv_profile in DOVI_RESHAPED_PROFILES),
            bit_rate=bit_rate,
            start_time=start_time,
            sar=sar,
            bit_depth=depth or _int(v.get("bits_per_raw_sample")) or 8,
            chroma=chroma,
            dv_profile=dv_profile,
            dv_compat=_int(dovi.get("dv_bl_signal_compatibility_id")),
            codec_tag=str(v.get("codec_tag_string") or "").lower(),
            transfer=str(v.get("color_transfer") or "").lower(),
            field_order=str(v.get("field_order") or "").lower(),
            max_height=max((_int(s.get("height")) or _int(s.get("coded_height")) or 0
                            for s in videos), default=0),
            max_width=max((_int(s.get("width")) or _int(s.get("coded_width")) or 0
                           for s in videos), default=0),
            size_bytes=_positive(probe.get("size_bytes")),
            duration_s=(_positive(probe.get("duration_ms")) or 0) / 1000 or None,
            video_duration_s=((video_duration_ms(probe) or _positive(probe.get("duration_ms"))
                               or 0) / 1000 or None),
            video_offset_s=max(0.0, (start_time or 0.0) - _float(probe.get("start_time"))),
            clock_jumps=any(c in JUMPING_CONTAINERS
                            for c in (probe.get("container") or "").split(",")),
            video_bit_rate=video_rate,
            video_bit_rate_from=video_rate_from,
            stale_tags=stale_tags,
        )

    def cap_check(self, item_type: str, caps: Caps) -> CapCheck:
        """The cap rules for this source as an item of `item_type`, and the
        one it breaks: "bitrate" when its video is above the cap of its
        kind and bucket, "size" when it is a movie (or an extra) whose
        file is above the size rule. Both strictly above; an unknown bit
        rate or size breaks nothing. The bucket: cap_bucket of the tallest
        and the widest video stream."""
        bucket, bucket_by = cap_bucket(self.max_width, self.max_height)
        rate, max_bytes = caps.rate(item_type, bucket), caps.max_bytes(item_type)
        over = None
        if rate and self.video_bit_rate is not None and self.video_bit_rate > rate:
            over = "bitrate"
        elif max_bytes and self.size_bytes is not None and self.size_bytes > max_bytes:
            over = "size"
        return CapCheck(cap_kind(item_type), bucket, rate, max_bytes, over, bucket_by)

    @property
    def h264_browser_friendly(self) -> bool:
        return (
            self.codec == "h264"
            and self.pix_fmt in H264_PASSTHROUGH_PIX_FMTS
            and self.profile in H264_PASSTHROUGH_PROFILES
        )

    @property
    def dovi_reshape(self) -> bool:
        """Dolby Vision whose pictures only show right with their RPU
        applied (profile 5): every rung is encoded from the picture
        libplacebo reshapes to HDR10."""
        return self.dv_profile in DOVI_RESHAPED_PROFILES

    @property
    def dovi_base_layer(self) -> bool:
        """Dolby Vision packaged as its HDR10 base layer alone, its
        enhancement layer and RPU dropped (profile 7): a copy of it is the
        transcoder's to write (RungPlan.strip_dovi)."""
        return self.dv_profile in DOVI_BASE_LAYER_PROFILES

    @property
    def hevc_copy_blocker(self) -> str | None:
        """Why this HEVC source's video can't go into a package as it is
        ("dolby_vision_5", "4:2:2", "12-bit", "profile=rext", ...), or
        None when it can: Main or Main 10, 4:2:0, at most 10 bits, and no
        Dolby Vision that must be reshaped. A profile ffprobe left empty is
        judged by the pixel format alone; with neither known, nothing is
        copied blind."""
        if self.dovi_reshape:
            return f"dolby_vision_{self.dv_profile}"
        if self.chroma is not None and self.chroma != "420":
            return ":".join(self.chroma)
        if self.bit_depth > HEVC_COPY_MAX_BITS:
            return f"{self.bit_depth}-bit"
        if self.profile and self.profile not in HEVC_COPY_PROFILES:
            return "profile=" + self.profile.replace(" ", "_")
        if self.chroma is None and not self.profile:
            return "pix_fmt=unknown"
        return None

    @property
    def cuda_decode_blocker(self) -> str | None:
        """Why this source is decoded on the CPU rather than by NVDEC into
        CUDA frames ("codec=mpeg2video", "4:2:2", "12-bit", "profile=rext",
        "interlaced", "dolby_vision_5", ...), or None when NVDEC decodes it
        (CUDA_DECODE_CODECS): H.264 Baseline to High at 8 bits, HEVC Main or
        Main 10, VP9 profile 0 or 2, AV1 Main, 4:2:0 at 8 or 10 bits, and not
        interlaced. A Dolby Vision 5 source stays on the CPU: its reshaping
        takes the frames from system memory (DOVI_RESHAPE_CHAIN)."""
        if self.dovi_reshape:
            return f"dolby_vision_{self.dv_profile}"
        if self.codec not in CUDA_DECODE_CODECS:
            return f"codec={self.codec or 'unknown'}"
        if self.chroma != "420":
            return ":".join(self.chroma) if self.chroma else "pix_fmt=unknown"
        if self.bit_depth not in CUDA_DECODE_BITS or (self.codec == "h264"
                                                      and self.bit_depth != 8):
            return f"{self.bit_depth}-bit"
        allowed = (H264_PASSTHROUGH_PROFILES if self.codec == "h264"
                   else HEVC_COPY_PROFILES if self.codec in HEVC_CODEC_NAMES else None)
        if allowed is not None and self.profile and self.profile not in allowed:
            return "profile=" + self.profile.replace(" ", "_")
        if self.field_order in INTERLACED_FIELD_ORDERS:
            return "interlaced"
        return None

    @property
    def dolby_vision_blocker(self) -> str | None:
        """Why this source can't be packaged without a tone-mapping encode
        — Dolby Vision whose base layer no other device plays, but for
        profile 5, which is reshaped (dovi_reshape) — or None. The record
        decides when there is one; without it, a Dolby Vision-only sample
        entry (dvh1, ...) does. Profile 7 is packaged as its base layer
        (dovi_base_layer), whatever compatibility its record names, when
        the stream says it is PQ, as an HDR10 base layer is."""
        if self.dv_profile is not None:
            if self.dovi_reshape:
                return None
            if self.dovi_base_layer:
                if self.transfer == "smpte2084":
                    return None
                what = f"profile {self.dv_profile} without a PQ base layer"
            elif self.dv_compat == 0:
                what = f"profile {self.dv_profile}.0"
            else:
                return None
        elif self.codec_tag in DOVI_ONLY_SAMPLE_ENTRIES:
            what = f"({self.codec_tag}, no compatible base layer)"
        else:
            return None
        return f"Dolby Vision {what} needs a tone-mapping encode; kept the original"

    @property
    def may_be_in_fields(self) -> bool:
        """Whether a format in fields exists for a picture like it: at most
        FIELDS_MAX_HEIGHT lines tall, and no Dolby Vision (whose profiles are
        all progressive)."""
        dolby_vision = self.dv_profile is not None or self.codec_tag in DOVI_ONLY_SAMPLE_ENTRIES
        return 0 < self.height <= FIELDS_MAX_HEIGHT and not dolby_vision

    def fields_examined(self, mark: str | None = None) -> bool:
        """Whether the source's pictures are examined for fields before it is
        planned (FIELDS_*): whatever its mark or codec where it may be in
        fields; any other (a UHD picture, Dolby Vision) where its mark says
        fields, `mark` or its own: the container's mistake, as good as
        always, which its pictures show."""
        marked = {self.field_order, (mark or "").lower()} & INTERLACED_FIELD_ORDERS
        return self.may_be_in_fields or (self.height > 0 and bool(marked))


@dataclass(frozen=True)
class Fields:
    """What a source is as far as fields go, and what said so (FIELDS_*).

    `found`: one of FIELDS_FOUND. `by`: "pictures" (idet over a sample,
    judge_fields), "mark" (ffprobe's field order alone: not examined, or the
    pictures could not tell), "bitstream" (HEVC field pictures, by the
    parameter sets) or "failed" (the examination read no frame). `mark` is
    that field order as ffprobe says it, or as a stored source record gives
    it ("" for none). `order`: the field order the filters take, "tff" or
    "bff"; `order_by` what named it, "pictures" (idet), "mark" or "default"
    (neither: `order_named` is False, and no filter that takes an order is
    run; `order` then only says which the sample was measured in);
    `order_seen`: idet saw it so (the only order a
    field-rate deinterlace is made in). The rest is what idet counted over
    the sample: the frames it read, its single-frame verdicts, its repeated
    fields; the frames still combed after fieldmatch in `order`, of those it
    determines there, and their longest run; the windows found film, video,
    whole and unsure (judge_fields); and of the 5-frame blocks, those on a
    3:2 cadence, those off one, and those blind to one."""
    found: str = "progressive"
    by: str = "mark"
    mark: str = ""
    order: str = "tff"
    order_by: str = "default"
    order_seen: bool = False
    frames: int = 0
    tff: int = 0
    bff: int = 0
    progressive: int = 0
    undetermined: int = 0
    repeated_top: int = 0
    repeated_bottom: int = 0
    matched_combed: int = 0
    matched_determined: int = 0
    matched_run: int = 0
    # Whether every window that read a frame was read after fieldmatch too: the
    # three counts above are no counts without it.
    matched_read: bool = True
    film_windows: int = 0
    video_windows: int = 0
    whole_windows: int = 0
    unsure_windows: int = 0
    detail_windows: int = 0
    # Those of the unsure ones that were doubtful (_window_kind).
    doubtful_windows: int = 0
    # Fields in one order, too few to make a source marked progressive (or
    # not marked) over, or in a strip of whole frames alone (a ticker): left
    # as it is, its record keeping the original.
    left_combed: bool = False
    cadence_blocks: int = 0
    other_blocks: int = 0
    blind_blocks: int = 0

    # Its sample was whole frames, though a part of the title is in fields
    # (worker._remade).
    whole: bool = False

    @property
    def spared(self) -> bool:
        """Whether whole frames are, or may be, among its pictures, which no
        chain may take for combed ones untold (bwdif's deint=all): only those
        idet marks as combed may be deinterlaced then."""
        return (self.whole or self.found == "unknown"
                or self.whole_windows + self.detail_windows + self.doubtful_windows > 0)

    @property
    def order_named(self) -> bool:
        """Whether idet or the mark names the field order."""
        return self.order_by != "default"

    @property
    def may_hold_fields(self) -> bool:
        """What was found is fields, or may be."""
        return self.found in ("film", "telecine", "fields", "mixed", "unknown")

    @property
    def in_fields(self) -> bool:
        """The source is made progressive, so it is never copied: it holds
        fields, or may, in an order something names."""
        return self.may_hold_fields and self.order_named

    @property
    def residue(self) -> float:
        """The share of the frames idet determines after fieldmatch that it
        still calls TFF or BFF."""
        return self.matched_combed / self.matched_determined if self.matched_determined else 0.0

    @property
    def coverage(self) -> float:
        """The share of the 5-frame blocks idet can see a repeat in that hold
        to a 3:2 cadence."""
        seen = self.cadence_blocks + self.other_blocks
        return self.cadence_blocks / seen if seen else 0.0


# A plan's verdict when none was given: progressive, by no mark.
NO_FIELDS = Fields()


def fields_by_mark(mark: str) -> Fields:
    """The verdict of the mark alone: a source marked as fields (tt, bb, tb,
    bt) is "unknown" — it may hold anything a source in fields holds, and gets
    the safe chain and a keeping record — any other progressive."""
    mark = (mark or "").lower()
    found = "unknown" if mark in INTERLACED_FIELD_ORDERS else "progressive"
    order = MARK_ORDERS.get(mark)
    return Fields(found=found, by="mark", mark=mark, order=order or "tff",
                  order_by="mark" if order else "default")


# idet's words for its verdicts (frame metadata lavfi.idet.single.current_frame
# and lavfi.idet.repeated.current_frame).
IDET_SINGLE = ("tff", "bff", "progressive", "undetermined")
IDET_REPEATED = ("neither", "top", "bottom")
COMBED = ("tff", "bff")


@dataclass(frozen=True)
class FieldsWindow:
    """What idet said of one window of the sample, frame by frame: its
    single-frame verdicts and its repeated fields as the frames are, and its
    single-frame verdicts after fieldmatch in either field order (`matched`,
    by "tff" and "bff"), and whether its read failed."""
    single: tuple[str, ...] = ()
    repeated: tuple[str, ...] = ()
    matched: dict[str, tuple[str, ...]] | None = None
    # The read failed (timed out, did not start, exited non-zero): what it
    # read, if anything, is no verdict, and the examination fails safe.
    failed: bool = False
    # The single-frame verdicts of the strips at its sides (FIELDS_SIDE_X),
    # where titles rolling over a film are not.
    side: tuple[str, ...] = ()
    # Those of the strips over the picture's height, each by itself.
    strips: tuple[tuple[str, ...], ...] = ()
    # `single` with every frame whole that its own lines show whole, however
    # long idet calls it and its neighbours one order (None: not read).
    own: tuple[str, ...] | None = None
    # The same of `side`.
    side_own: tuple[str, ...] = ()
    # Whether each frame is the one before it moved by ROLL_LINES; None for
    # one that is the one before it shown again.
    rolled: tuple[bool | None, ...] = ()


def _blocks(single: tuple[str, ...], repeated: tuple[str, ...]) -> tuple[int, int, int]:
    """(on a 3:2 cadence, off one, blind) 5-frame blocks of one window.

    A 3:2 pulldown repeats one top and one bottom field in every 5 frames, at
    the same two places while its cadence holds; a cut moves the places. The
    places are the cadence's phase, taken from a block that repeats exactly
    one top and one bottom field. Walking the blocks in order, a block is on
    the cadence when every field it repeats sits on the phase's place for
    its kind: both, or one (a held picture shows idet no repeat where the
    film frame does not change). A block that repeats a pair at other places
    is a new phase, on when the next such block confirms it (a cut), off
    when not, and off after blind blocks whatever confirms it (a cut where
    idet saw nothing: decimate may drop a film frame there); a window's only
    pair, in its last block, is blind (nothing to confirm it by). A block
    with a repeat off the phase, with combed frames and no repeat (video), or
    with frames idet calls progressive and no repeat (whole moving frames,
    which decimate would thin), is off; only one whose every frame idet
    leaves undetermined (a held picture, a still) is blind: it counts
    neither way."""
    blocks: list[tuple[list[int], list[int], bool]] = []
    for i in range(0, len(repeated) - TELECINE_CYCLE + 1, TELECINE_CYCLE):
        rep, sin = repeated[i:i + TELECINE_CYCLE], single[i:i + TELECINE_CYCLE]
        blocks.append(([j for j, v in enumerate(rep) if v == "top"],
                       [j for j, v in enumerate(rep) if v == "bottom"],
                       any(v != "undetermined" for v in sin)))
    pairs = [(t[0], b[0]) if len(t) == 1 and len(b) == 1 else None for t, b, _ in blocks]
    on = off = blind = 0
    phase: tuple[int, int] | None = None
    after_blind = False
    for k, (tops, bottoms, seen) in enumerate(blocks):
        if not tops and not bottoms:
            if seen:
                off += 1          # combed, or whole moving frames: no repeat to drop
            else:
                blind += 1
                after_blind = True
            continue
        pair = pairs[k]
        if pair is not None and pair != phase:
            ahead = next((p for p in pairs[k + 1:] if p is not None), None)
            behind = next((p for p in reversed(pairs[:k]) if p is not None), None)
            moved = phase is not None and after_blind
            phase, after_blind = pair, False
            if moved:
                # The cadence moved where idet saw nothing.
                off += 1
            elif pair in (ahead, behind):
                on += 1
            elif ahead is None and behind is None and k == len(blocks) - 1:
                # A window's one pair, in its last block (a window cut short
                # by the end of the title): nothing to confirm it by, nor to
                # call it a cut. Blind.
                blind += 1
            else:
                off += 1
            continue
        after_blind = False
        if phase is None and len(tops) + len(bottoms) == 1:
            # Before the window's first pair: idet sees no repeat in its first
            # frame (it has none before it), so the first block may show one
            # repeat of two. Blind, not off.
            blind += 1
        elif phase is not None and all(j == phase[0] for j in tops) and all(
                j == phase[1] for j in bottoms) and len(tops) <= 1 and len(bottoms) <= 1:
            on += 1
        else:
            off += 1
    return on, off, blind


def _longest_run_of(values: Sequence[str], kind: str) -> int:
    """The longest run of frames idet calls `kind` ("tff", "bff" or
    "progressive")."""
    best = run = 0
    for v in values:
        run = run + 1 if v == kind else 0
        best = max(best, run)
    return best


def _longest_run(values: tuple[str, ...]) -> int:
    best = run = 0
    for v in values:
        run = run + 1 if v in COMBED else 0
        best = max(best, run)
    return best


@dataclass(frozen=True)
class FieldsVerification:
    """What the whole title said, read through frame by frame (the encode's
    idet branches, or a copy's own: ffmpeg.read_verification, verify_copy):
    whether the sample's word stands (`ok`), why not, and the counts read:
    what each counts, of which stream, and the limit verify_title judges it
    by is said at the record's `verified` (renditions.py). `sample_done`,
    `sample_found`: what the sample said, which the record keeps where the
    title is made again. A count is None where it was not made, never 0."""
    ok: bool
    why: str = ""
    frames: int | None = None
    chunks_in_fields: int | None = None
    other_order: int | None = None
    off_cadence: int | None = None
    repeats: int | None = None
    matched_unsure: int | None = None
    combed_out: int | None = None
    combed_out_run: int | None = None
    dropped_distinct: int | None = None
    sample_done: str = ""
    sample_found: str = ""
    # False where the read did not reach the end (no file, fewer frames than
    # the title holds, a run that failed): no verdict on the title at all.
    complete: bool = True
    # A picture of the source was not decoded, or not whole (a decoder error,
    # a frame missing past the start): the frames that were read are judged as
    # ever, but no word stands on them, and the record's `complete` is false.
    undecoded: bool = False
    # Whether what it found calls for another chain (the title made again);
    # False where the package stands as made and only the record changes.
    remake: bool = True
    # What the whole title showed where it differs from the sample ("mixed",
    # "unexamined", "film"; "" for nothing new).
    found: str = ""
    # Frames combed in runs one way in any part of the picture, the longest
    # stretch idet could not see (not black), and decimate's cycles whose
    # drop is no clear duplicate.
    seen: int | None = None
    blind_run: int | None = None
    uncertain_cycles: int | None = None
    # The field order the whole title's own frames name ("tff", "bff"; "" for
    # none), which a remake takes where the sample named none.
    order: str = ""


def _order_seen(tff: int, bff: int) -> str:
    """The field order idet's counts name: the one of FIELDS_MIN_ORDER_SHARE
    of at least FIELDS_MIN_FRAMES combed frames, else ""."""
    either = tff + bff
    if either >= FIELDS_MIN_FRAMES and tff >= FIELDS_MIN_ORDER_SHARE * either:
        return "tff"
    if either >= FIELDS_MIN_FRAMES and bff >= FIELDS_MIN_ORDER_SHARE * either:
        return "bff"
    return ""


def verify_title(plan: Plan, raw: list[str], repeated: list[str], matched: list[str] | None,
                 out: list[str] | None, kept: int | None = None,
                 full: list[str] | None = None, black: list[bool] | None = None,
                 mafd: list[float] | None = None,
                 strips: Sequence[list[str]] = (),
                 own: list[str] | None = None,
                 side_own: Sequence[str] = (),
                 rolled: Sequence[bool | None] = ()) -> FieldsVerification:
    """Whether the whole title bears out the sample's word (plan.sample_done),
    from idet's verdicts of every frame: as the frames are (`raw`,
    `repeated`), after fieldmatch (`matched`, for a film's chain) and of the
    output (`out`, None for a copy). Read in chunks of FIELDS_WINDOW_FRAMES,
    as the sample's windows: the word stands only where no chunk says
    otherwise. `kept`: the frames decimate's twin in mixed mode put out (a
    decimated plan's), which drops a frame only in a cycle that has a
    near-duplicate. `full`, `strips`: whole frames' readings of the whole
    frame and of the strips over its height.

      * whole frames by the sample (Plan.says_whole: progressive, none,
        fields-left): nothing seen anywhere, no chunk in fields, no more
        combed frames than VERIFY_MAX_COMBED_OUT, however far apart (a film
        cut between two fields), no stretch idet could not see. Made again
        only for a chunk in fields by its frames' own lines too, and by those
        of the strips at its sides, whose frames do not roll (`own`,
        `side_own`, `rolled`: FieldsWindow); anything less is said and left as
        it is;
      * deinterlaced-field: every chunk in fields combs in the order taken,
        and nowhere VERIFY_MAX_FIELDS_RUN frames in a row in the other, nor
        film among it (_film_in_video: shown twice, each of its frames made
        from one field);
      * deinterlaced-frame: no film among it, which would lose half of its
        lines: the title is made again, field-matched;
      * inverse-telecine decimated: every frame decimate dropped a
        near-duplicate of the one before it (the output as many frames as
        its twin kept), no 5-frame block off the cadence, and every chunk
        fieldmatch puts back (film or whole);
      * inverse-telecine at its own rate: no repeated fields beyond
        FILM_MAX_REPEATS, and every chunk fieldmatch puts back;
      * every word but whole frames, whose output is the source: the output
        holds no combed frames beyond VERIFY_MAX_COMBED_OUT of them, never
        VERIFY_MAX_COMBED_RUN in a row."""
    word, f = plan.sample_done, plan.fields
    said = dict(sample_done=word, sample_found=plan.sample_found)
    if not raw:
        return FieldsVerification(ok=False, why="the title was not read", complete=False,
                                  **said)
    size = FIELDS_WINDOW_FRAMES
    chunks = [tuple(raw[i:i + size]) for i in range(0, len(raw), size)]
    m_chunks = ([tuple(matched[i:i + size]) for i in range(0, len(matched), size)]
                if matched is not None else [() for _ in chunks])
    # Of whole frames, the chunks their own lines and sides show in fields too.
    whole, sure = plan.says_whole, 0
    in_fields = other = unsure = 0
    for n, c in enumerate(chunks):
        at = slice(n * size, (n + 1) * size)
        kind = _window_kind(c, m_chunks[n] if n < len(m_chunks) else (), tuple(repeated[at]),
                            own=tuple(own[at]) if whole and own else None,
                            side_own=tuple(side_own[at]), rolled=rolled[at])
        if kind in ("whole", "blind"):
            continue
        in_fields += 1
        sure += kind not in ("detail", "doubtful")
        t, b = c.count("tff"), c.count("bff")
        if (b if f.order == "tff" else t) >= FIELDS_MIN_ORDER_SHARE * (t + b):
            other += 1
        if kind not in ("film",):
            unsure += 1
    on, off, _blind = _blocks(tuple(raw), tuple(repeated))
    other_way = "bff" if f.order == "tff" else "tff"
    run_other = _longest_run_of(tuple(raw), other_way)
    repeats = sum(v in ("top", "bottom") for v in repeated)
    combed_out = sum(v in COMBED for v in out) if out else 0
    run_out = _longest_run(tuple(out)) if out else 0
    out_det = sum(v != "undetermined" for v in out) if out else 0
    too_many_combed = combed_out > max(VERIFY_MAX_COMBED_FRAMES, VERIFY_MAX_COMBED_OUT * out_det)
    decimated = plan.made_progressive == "inverse_telecine"
    # Nothing is dropped of a title that is not decimated: none, counted.
    distinct = (0 if not decimated else max(0, kept - len(out))
                if kept is not None and out else None)
    uncertain = 0 if not decimated else _uncertain_cycles(mafd) if mafd is not None else None
    # Titles that roll name an order by chance: not theirs.
    named = ([o for o, r in zip_longest(own, rolled[:len(own)]) if not r] if whole and own
             else raw)
    facts = dict(frames=len(raw), chunks_in_fields=in_fields, other_order=other,
                 off_cadence=off, repeats=repeats, matched_unsure=unsure,
                 combed_out=combed_out if out is not None else None,
                 combed_out_run=run_out if out is not None else None,
                 dropped_distinct=distinct, uncertain_cycles=uncertain,
                 order=_order_seen(named.count("tff"), named.count("bff")), **said)
    if whole:
        seen = _seen(raw) + sum(map(_strip_in_fields, strips))
        if full:
            seen += _seen(full) + _in_fields(full)
        blind = _blind_run(full if full else raw, black)
        facts.update(seen=seen, blind_run=blind)
        # The output is the source: made again only for a part of it in
        # fields. Everything less, or less sure, is said: a run of a few
        # frames, one woven frame at each cut, titles that roll, a part of the
        # picture (a ticker), a stretch idet could not see. The package stands
        # as made, woven as the source was: no worse than weaving, and no
        # whole frame touched.
        if sure:
            return FieldsVerification(ok=False, why="fields in the title", found="mixed", **facts)
        if seen or in_fields or f.left_combed or too_many_combed:
            return FieldsVerification(ok=False, why="woven frames in the title", remake=False,
                                      found="mixed", **facts)
        if blind >= VERIFY_BLIND_RUN:
            return FieldsVerification(ok=False, why="a stretch idet could not see",
                                      remake=False, found=FOUND_UNEXAMINED, **facts)
        return FieldsVerification(ok=True, **facts)
    if out is not None and (too_many_combed or run_out >= VERIFY_MAX_COMBED_RUN):
        # Deinterlaced throughout already: the field-matched chain, which
        # leaves whole what it takes for whole, would leave more.
        return FieldsVerification(ok=False, why="the output is combed",
                                  remake=word != "deinterlaced-frame", **facts)
    if word == "deinterlaced-field":
        if other or run_other >= VERIFY_MAX_FIELDS_RUN:
            return FieldsVerification(ok=False, why="fields in the other order", **facts)
        # Shown twice a frame, each made from one field: softer than the
        # frames were, no moment lost. The package stands; found "mixed".
        if film := _film_in_video(raw, repeated):
            return FieldsVerification(ok=False, why=f"{film} at the field rate", remake=False,
                                      found="mixed", **facts)
    if word == "deinterlaced-frame" and (film := _film_in_video(raw, repeated)):
        # Each of its frames made from one of its two fields: half of its
        # lines gone. Made again, whole frames left whole.
        return FieldsVerification(ok=False, why=f"{film} in the title", found="mixed", **facts)
    if word == "inverse-telecine":
        if decimated and (kept is None or not out or mafd is None):
            return FieldsVerification(ok=False, why="decimate's drops were not read", found="film",
                                      **facts)
        if distinct:
            return FieldsVerification(ok=False, found="film",
                                      why=f"decimate dropped {distinct} frames no near-duplicate",
                                      **facts)
        if uncertain:
            return FieldsVerification(
                ok=False, found="film",
                why=f"decimate's drop is no clear duplicate in {uncertain} cycles", **facts)
        if unsure:
            return FieldsVerification(ok=False, why="fieldmatch did not put a part back",
                                      found="film" if decimated else "mixed", **facts)
        if decimated and off:
            return FieldsVerification(ok=False, why="the 3:2 cadence breaks", found="film",
                                      **facts)
        if (plan.made_progressive == "field_matched"
                and repeats > FILM_MAX_REPEATS * len(raw)):
            return FieldsVerification(ok=False, why="repeated fields", **facts)
    return FieldsVerification(ok=True, **facts)


def _seen(verdicts: list[str]) -> int:
    """Frames idet calls TFF or BFF in runs of VERIFY_SEEN_RUN or more one
    way (a lone one is fine detail misread)."""
    total = run = 0
    last = None
    for v in [*verdicts, "end"]:
        if v in COMBED and v == last:
            run += 1
            continue
        if run >= VERIFY_SEEN_RUN:
            total += run
        run, last = (1, v) if v in COMBED else (0, None)
    return total


def _in_fields(verdicts: list[str]) -> int:
    """Frames of the chunks of FIELDS_WINDOW_FRAMES that comb one way
    (_window_kind), of a picture no fieldmatch was read of."""
    size = FIELDS_WINDOW_FRAMES
    chunks = [tuple(verdicts[i:i + size]) for i in range(0, len(verdicts), size)]
    return sum(len(c) for c in chunks if _window_kind(c, ()) not in ("whole", "blind", "detail"))


def _strip_in_fields(verdicts: Sequence[str]) -> int:
    """Frames of a strip of the picture in which it is in fields: those idet
    calls TFF or BFF in runs of STRIP_FIELDS_RUN or more one way, or those of
    the chunks of FIELDS_WINDOW_FRAMES it calls so in STRIP_FIELDS_SHARE of
    it, whichever are more."""
    size = FIELDS_WINDOW_FRAMES
    runs = ((v, sum(1 for _ in run)) for v, run in groupby(verdicts))
    chunks = (verdicts[i:i + size] for i in range(0, len(verdicts), size))
    one_way = (max(c.count("tff"), c.count("bff")) for c in chunks)
    return max(sum(n for v, n in runs if v in COMBED and n >= STRIP_FIELDS_RUN),
               sum(n for n in one_way if n >= STRIP_FIELDS_SHARE * size))


def _blind_run(verdicts: list[str], black: list[bool] | None) -> int:
    """The longest run of frames idet leaves undetermined that are not
    black."""
    best = run = 0
    for i, v in enumerate(verdicts):
        if v == "undetermined" and not (black and i < len(black) and black[i]):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _uncertain_cycles(mafd: list[float]) -> int:
    """decimate's 5-frame cycles (from its first frame, the last short one
    left out, which it passes whole) whose lowest mean difference from the
    frame before (the drop) is not under DECIMATE_DUP_RATIO of the next
    lowest, where that is more than DECIMATE_STILL_MAFD."""
    count = 0
    for c in range(len(mafd) // TELECINE_CYCLE):
        lowest, second = sorted(mafd[TELECINE_CYCLE * c:TELECINE_CYCLE * (c + 1)])[:2]
        if second > DECIMATE_STILL_MAFD and lowest > DECIMATE_DUP_RATIO * second:
            count += 1
    return count


def is_telecine_rate(frame_rate: str) -> bool:
    """Whether a frame rate is 29.97 or 30 a second however it is written
    (30000/1001, 2997/100, 7180812/239593): a 3:2 pulldown's."""
    try:
        rate = float(Fraction(frame_rate))
    except (ValueError, ZeroDivisionError, TypeError):
        return False
    return any(abs(rate - r) < TELECINE_RATE_SLACK for r in (30000 / 1001, 30.0))


def judge_fields(mark: str, windows: list[FieldsWindow], frame_rate: str = "") -> Fields:
    """What the sample says of the source (FIELDS_*). `windows`: what idet
    said of each window; `frame_rate` the source's, as ffprobe gives it
    (29.97 or 30 however written: a 3:2 pulldown may be decimated)."""
    mark = (mark or "").lower()
    single = [v for w in windows for v in w.single]
    tff, bff = single.count("tff"), single.count("bff")
    prog, und = single.count("progressive"), single.count("undetermined")
    repeated = [v for w in windows for v in w.repeated]
    frames = len(single)
    determined = tff + bff + prog
    seen = _order_seen(tff, bff) or None
    named = MARK_ORDERS.get(mark)
    if seen is not None:
        order, order_by = seen, ("mark" if seen == named else "pictures")
    elif named is not None:
        order, order_by = named, "mark"
    else:
        order, order_by = "tff", "default"
    matched = [w.matched.get(order, ()) if w.matched else () for w in windows]
    m_combed = sum(sum(v in COMBED for v in m) for m in matched)
    m_determined = sum(sum(v != "undetermined" for v in m) for m in matched)
    m_run = max((_longest_run(m) for m in matched), default=0)
    on = off = blind = 0
    for w in windows:
        a, b, c = _blocks(w.single, w.repeated)
        on, off, blind = on + a, off + b, blind + c
    marked_fields = mark in INTERLACED_FIELD_ORDERS

    def judged(alone: bool) -> Counter[str]:
        return Counter(_window_kind(w.single, m, w.repeated, w.side, w.own,
                                    w.side_own if alone else None, w.rolled if alone else ())
                       for w, m in zip(windows, matched, strict=True))

    kinds = judged(True)
    if marked_fields or kinds["film"] or kinds["video"]:
        # Its mark, or another window, says fields: a window whose sides stand
        # still, or that tilts, is one of them.
        kinds = judged(False)
    facts = dict(mark=mark, order=order, order_by=order_by, order_seen=seen == order,
                 frames=frames, tff=tff, bff=bff, progressive=prog, undetermined=und,
                 repeated_top=repeated.count("top"), repeated_bottom=repeated.count("bottom"),
                 matched_combed=m_combed, matched_determined=m_determined, matched_run=m_run,
                 matched_read=all(m for w, m in zip(windows, matched, strict=True) if w.single),
                 film_windows=kinds["film"], video_windows=kinds["video"],
                 whole_windows=kinds["whole"],
                 unsure_windows=kinds["unsure"] + kinds["doubtful"],
                 detail_windows=kinds["detail"], doubtful_windows=kinds["doubtful"],
                 cadence_blocks=on, other_blocks=off, blind_blocks=blind)
    if frames == 0 or any(w.failed for w in windows):
        return Fields(found="unknown", by="failed", **facts)
    # A ticker in fields over whole frames, say.
    strips = any(_strip_in_fields(strip) for w in windows for strip in w.strips)
    if strips and (determined < FIELDS_MIN_DETERMINED or not (
            kinds["film"] or kinds["video"] or kinds["unsure"] or kinds["whole"]
            or kinds["doubtful"])):
        # Nothing but the strips could be judged.
        return Fields(found="mixed", by="pictures", **facts)
    if determined < FIELDS_MIN_DETERMINED:
        # The pictures can't tell, whatever the mark.
        return Fields(found="unknown", by="mark", **facts)
    # Doubtful windows alone make no source over that carries no mark of
    # fields: said, not repaired. Beside a mark, or windows in fields, they are
    # unsure ones.
    said = strips or kinds["doubtful"] > 0
    in_fields = kinds["film"] + kinds["video"] + kinds["unsure"]
    if in_fields or marked_fields:
        kinds["unsure"] += kinds["doubtful"]
        in_fields += kinds["doubtful"]
    if not in_fields:
        # No window in fields in one order. Combed in both: the finest detail
        # crawling by, or fields of both orders side by side. Not certain, so
        # not called whole; and without a mark of fields nothing is done to it
        # either, whatever order a few frames elsewhere name.
        if kinds["detail"]:
            if not marked_fields:
                facts.update(order="tff", order_by="default", order_seen=False)
            return Fields(found="mixed" if said else "unknown", by="pictures", **facts)
        return Fields(found="progressive", by="pictures", left_combed=said, **facts)
    f = Fields(found="progressive", by="pictures", **facts)
    if not marked_fields and max(tff, bff) < max(MARKED_PROGRESSIVE_MIN_FRAMES,
                                                 MARKED_PROGRESSIVE_MIN_SHARE * determined):
        # Marked progressive, or not marked, and its fields too few to make
        # it over: left as it is ("fields-left"), found "mixed" (the share
        # chooses what is done, never what is found).
        return replace(f, left_combed=True)
    if kinds["detail"]:
        return replace(f, found="mixed")
    if kinds["film"] and not (kinds["video"] or kinds["unsure"]):
        # Whole windows are a film's frames already whole (a held picture, a
        # part in phase, or a part in whole frames at 29.97): fieldmatch
        # passes them as they are. Decimated only where the cadence holds in
        # every block that sees a repeat, with no whole window beside it.
        telecine = (is_telecine_rate(frame_rate) and on >= TELECINE_MIN_BLOCKS and off == 0
                    and not kinds["whole"])
        return replace(f, found="telecine" if telecine else "film")
    cadence = on >= TELECINE_MIN_BLOCKS and f.coverage >= VIDEO_MAX_CADENCE
    # Sides that show nothing in any window: titles rolling over a held picture
    # look like that too, so not certain.
    sides = any(_sides_seen(w.side) for w in windows)
    if (kinds["video"] and sides
            and not (kinds["film"] or kinds["unsure"] or kinds["whole"] or cadence)):
        return replace(f, found="fields")
    return replace(f, found="mixed")


def _film_in_video(single: Sequence[str], repeated: Sequence[str]) -> str:
    """What frames combed throughout as video's hold that video does not:
    "whole frames" (WHOLE_RUN of them with no combed one between, whatever
    idet leaves undetermined: a progressive part), "repeated fields"
    (PULLDOWN_REPEATS of them within PULLDOWN_SPAN frames: a part in 3:2
    pulldown, which repeats four in ten; video repeats one at a cut), or ""
    for neither."""
    if _longest_run_of([v for v in single if v != "undetermined"], "progressive") >= WHOLE_RUN:
        return "whole frames"
    return "repeated fields" if _repeats_fields(repeated) else ""


def _repeats_fields(repeated: Sequence[str]) -> bool:
    """Whether fields repeat as a 3:2 pulldown repeats them: PULLDOWN_REPEATS
    within PULLDOWN_SPAN frames."""
    at = [i for i, v in enumerate(repeated) if v in ("top", "bottom")]
    n = PULLDOWN_REPEATS - 1
    return any(last - first < PULLDOWN_SPAN for first, last in zip(at, at[n:], strict=False))


def _sides_seen(side: Sequence[str]) -> bool:
    """Whether idet determines enough of the strips at a window's sides."""
    return bool(side) and (sum(v != "undetermined" for v in side)
                           >= SIDE_MIN_DETERMINED * len(side))


def _window_kind(single: tuple[str, ...], matched: tuple[str, ...],
                 repeated: tuple[str, ...] = (), side: tuple[str, ...] = (),
                 own: tuple[str, ...] | None = None,
                 side_own: tuple[str, ...] | None = None,
                 rolled: Sequence[bool | None] = ()) -> str:
    """One window (or one chunk of a whole title) of idet's verdicts as the
    frames are, after fieldmatch, its repeated fields and the strips at its
    sides (FieldsWindow): "blind" (too few determined), "whole" (fewer combed
    frames than FIELDS_MIN_SHARE of the determined and FIELDS_MIN_FRAMES, and
    after fieldmatch too), "detail" (combed in both orders), "doubtful" (one
    order throughout, and yet each frame's own lines, `own`, show it whole, or,
    where they are asked, those of the strips at its sides, `side_own`, do not
    comb with it, or its frames are each the one before moved, `rolled`: titles
    that roll are that, and a slow video coded low), "film"
    (fieldmatch leaves at most FILM_MAX_RESIDUE combed, never
    FILM_MAX_RESIDUE_RUN in a row), "video" (every sign of it at once:
    VIDEO_MIN_COMBED of all its frames combed, VIDEO_MIN_RESIDUE left so by
    fieldmatch, no film among them (_film_in_video), its sides combed where
    they show anything) or "unsure"."""
    w_tff, w_bff = single.count("tff"), single.count("bff")
    w_either = w_tff + w_bff
    w_det = sum(v != "undetermined" for v in single)
    m_det = sum(v != "undetermined" for v in matched)
    m_combed = sum(v in COMBED for v in matched)
    if w_det < FIELDS_MIN_FRAMES or (matched and m_det < FIELDS_MIN_FRAMES):
        return "blind"
    if w_either < max(FIELDS_MIN_FRAMES, FIELDS_MIN_SHARE * w_det):
        if m_combed >= max(FIELDS_MIN_FRAMES, FIELDS_MIN_SHARE * m_det):
            # Whole frames stay whole through fieldmatch: these are fields
            # too dark or too faint to be seen as they are.
            return "unsure"
        # Too few combed frames to be fields; but a short window (one cut
        # short by the end of the title) whose few frames comb is no whole one.
        return "whole" if w_either <= FIELDS_MIN_SHARE * w_det or w_either < 2 else "blind"
    if max(w_tff, w_bff) < FIELDS_MIN_ORDER_SHARE * w_either:
        return "detail"
    if own is not None:
        by_sides = side_own is None or (
            side_own.count("tff" if w_tff > w_bff else "bff") >= SIDE_MIN_OF_MIDDLE * w_either)
        sure = _repeats_fields(repeated) or (
            w_det >= OWN_MIN_DETERMINED * len(single) and by_sides
            and max(_longest_run_of(own, o) for o in COMBED) >= OWN_FIELDS_RUN)
        own_combed = sum(v in COMBED for v in own)
        # Of the frames that comb, those shown again left out (None).
        moved = [r for v, r in zip(single, rolled, strict=False) if v in COMBED and r is not None]
        if (not sure or (moved and sum(moved) >= ROLL_MIN_SHARE * len(moved))
                or own_combed < max(FIELDS_MIN_FRAMES, FIELDS_MIN_SHARE * w_det)):
            return "doubtful"
    if not matched:
        return "unsure"
    residue = m_combed / m_det
    if residue <= FILM_MAX_RESIDUE and _longest_run(matched) < FILM_MAX_RESIDUE_RUN:
        return "film"
    sides_too = not _sides_seen(side) or (
        sum(v in COMBED for v in side)
        >= SIDE_MIN_COMBED * sum(v != "undetermined" for v in side))
    video = (w_either >= VIDEO_MIN_COMBED * len(single) and residue >= VIDEO_MIN_RESIDUE
             and not _film_in_video(single, repeated) and sides_too)
    return "video" if video else "unsure"


def _float(value: object) -> float:
    """A number ffprobe gave, 0.0 for none ("N/A", missing)."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _fraction(rate: str) -> float | None:
    """'24000/1001' -> 23.976; '0/0' / '' -> None."""
    try:
        num, _, den = rate.partition("/")
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 and math.isfinite(value) else None


@dataclass(frozen=True)
class Encoders:
    """Which encoder serves each rung codec on this host. NVENC when the
    startup probe found a working one, the CPU encoder otherwise."""
    hevc: str = "hevc_nvenc"
    h264: str = "h264_nvenc"

    def for_codec(self, codec: str) -> str:
        return self.hevc if codec == "hevc" else self.h264

    @property
    def backend(self) -> str:
        nv = [e.endswith("_nvenc") for e in (self.hevc, self.h264)]
        return "nvenc" if all(nv) else ("cpu" if not any(nv) else "mixed")


CPU_ENCODERS = Encoders(hevc="libx265", h264="libx264")
NVENC_ENCODERS = Encoders()


@dataclass(frozen=True)
class RungPlan:
    """One concrete rendition the transcoder will hand to the packager."""
    id: str                  # v0, v1, ... (v0 = top rung, carries audio + subs)
    name: str                # ladder token it came from ("source", "720p")
    codec: str               # output codec: "hevc" | "h264"
    mode: str                # "copy" (stream copy of the source) | "encode"
    encoder: str             # "copy" | hevc_nvenc | h264_nvenc | libx265 | libx264
    width: int
    height: int
    scaled: bool             # True when the encode resizes the frame
    box_width: int           # the fit-within box (scaled rungs only)
    box_height: int
    maxrate_bps: int | None  # VBV cap for encodes
    tonemap: bool            # HDR source -> SDR BT.709 (H.264 rungs)
    ten_bit: bool            # HEVC Main 10: an HDR source, or one above 8 bits
    reason: str              # audit trail for copy-vs-encode
    # A copy the transcoder writes into the inbox: the source's video as it
    # is but for its Dolby Vision enhancement layer and RPU, which it drops
    # (a profile 7 source's base layer, SourceInfo.dovi_base_layer).
    strip_dovi: bool = False

    @property
    def file(self) -> str | None:
        """Inbox-relative output file name; None for a stream copy (the
        packager then reads the item's original source), but for one the
        transcoder writes (strip_dovi). v0 keeps the legacy `prepared.mkv`
        name so an older packager still finds it."""
        if self.mode == "copy" and not self.strip_dovi:
            return None
        return "prepared.mkv" if self.id == "v0" else f"{self.id}.mkv"


@dataclass(frozen=True)
class Plan:
    source: SourceInfo
    rungs: list[RungPlan]
    segment_seconds: int
    # The cap rules as they applied to this source.
    cap: CapCheck = NO_CAP
    # What the source is as far as fields go, and the rate a source in
    # fields is deinterlaced at (DEINTERLACE_RATES).
    fields: Fields = NO_FIELDS
    deinterlace: str = DEFAULT_DEINTERLACE
    # A decimated title whose frames are numbered by count, as decimate numbers
    # them, and not put on the grid of their times (ffmpeg.ON_THE_GRID): where
    # the times ffmpeg hands on are not to be trusted (ffmpeg.sound_first).
    by_count: bool = False
    # What the whole title said once it was read through (the encode's
    # branches, or a read of its own for a copy); None: not verified.
    verification: FieldsVerification | None = None
    # Whether it is read through at all (READ_THROUGH).
    read_through: bool = True
    # The source's sound streams, by index, that the encode's top rung does not
    # carry (worker._encode), and why its proof is not ok whatever a
    # read-through says and where none ran: it was made without any sound.
    sound_left_out: tuple[int, ...] = ()
    unproven: str = ""

    @property
    def made_progressive(self) -> str:
        """What the encode does about fields, at the start of its filter
        chain: "deinterlaced" (video, at `deinterlace_rate`),
        "marked" (whole frames by the sample with a part in fields, and,
        above FIELDMATCH_MAX_BITS, any whole ones among fields: the frames
        idet marks combed deinterlaced, no other),
        "inverse_telecine" (a 3:2 film, field-matched and decimated),
        "field_matched" (a film at its own rate, film and video mixed, or a
        source the pictures could not tell of: fields put back into whole
        frames where they can be, the rest deinterlaced at the frame rate),
        "as_found" (whole frames of a source marked as fields or not marked:
        encoded marked progressive, or copied), "fields_kept" (HEVC field
        pictures, as they are), or "none" (marked progressive, nothing found
        by its pictures). "none" too where fields are, or may be, and
        nothing names their order: not guessed, nothing is done. No source of
        more than FIELDMATCH_MAX_BITS is field-matched, nor decimated: it is
        "deinterlaced" where every part of it that was judged is in fields,
        else "marked". And a film is decimated only where the read-through may
        say what decimate dropped."""
        found, f = self.fields.found, self.fields
        if found == "field_pictures":
            return "fields_kept"
        if f.may_hold_fields and not f.order_named:
            return "none"
        if f.may_hold_fields and (f.whole or self.source.bit_depth > FIELDMATCH_MAX_BITS):
            return "marked" if f.spared else "deinterlaced"
        if found == "telecine" and self.read_through:
            return "inverse_telecine"
        if found == "fields":
            return "deinterlaced"
        if found in ("film", "telecine", "mixed", "unknown"):
            return "field_matched"
        if f.mark != "progressive" and (f.by == "pictures" or f.mark in INTERLACED_FIELD_ORDERS):
            return "as_found"
        return "none"

    @property
    def deinterlace_rate(self) -> str:
        """The rate a source is deinterlaced at: the setting's, but the field
        rate only for video throughout, in a field order idet saw
        (Fields.order_seen)."""
        return ("field" if self.deinterlace == "field" and self.fields.order_seen
                and self.fields.found == "fields" else "frame")

    @property
    def scan_done(self) -> str:
        """What was done, in the words of renditions.json's `scan.done`
        (SCAN_DONE): the sample's word, or, where the whole title did not
        bear it out, the word it is made again as (remade_done). A film
        field-matched at its own rate is "inverse-telecine" only off the 3:2
        rates and where its sample is mostly determined
        (FILM_MIN_DETERMINED_SHARE); otherwise "field-matched"."""
        return self.remade_done or self.sample_done

    @property
    def remade_done(self) -> str | None:
        """The word the title is made again as where the read-through did not
        bear the sample's word out (`verification` not ok): video with a part
        in the other order at the frame rate ("deinterlaced-frame"); whole
        frames with a part in fields, and what has more than
        FIELDMATCH_MAX_BITS, with the frames idet marks combed deinterlaced
        and no other ("deinterlaced-frame"; as it is where it was made so);
        anything else with the field-matched chain, never decimated
        ("field-matched").
        A decimated plan not read through at all is made again too (it is
        decimated only where its output shows every dropped frame a
        near-duplicate); any other one not read through, or not to its end
        (`verification.complete` False), stays as it was made, its record
        saying so (verified.ok false; found "unexamined" for whole frames).
        None where the word
        stands, or nothing was to be read through."""
        v, word = self.verification, self.sample_done
        if v is None or v.ok or not (self.says_whole or word in SCAN_READ_THROUGH):
            return None
        if v.sample_done and v.sample_done != word:
            # The read-through of the plan this one is the remake of.
            return None
        if not (v.frames and v.complete) and self.made_progressive != "inverse_telecine":
            return None
        if not v.remake:
            return None
        if not (self.fields.order_named or v.order):
            # Neither the sample nor the whole title names an order: the
            # package stands as made.
            return None
        if word == "deinterlaced-field" and v.why == "fields in the other order":
            return "deinterlaced-frame"
        if self.says_whole or self.source.bit_depth > FIELDMATCH_MAX_BITS:
            return "deinterlaced-frame" if word != "deinterlaced-frame" else None
        return "field-matched"

    @property
    def says_whole(self) -> bool:
        """Whether the sample's windows are whole frames, so that the source's
        frames go to the rungs as they are read: "progressive", "none", or
        "fields-left" for what little it saw beside them
        (Fields.left_combed)."""
        return self.fields.found == "progressive"

    @property
    def found_word(self) -> str:
        """scan.found: what the pictures hold (FIELDS_FOUND, "_" as "-"), and
        "mixed" for a source left as it is with fields in one order too few
        to make it over (Fields.left_combed): fields are found wherever the
        sample saw them. "progressive" only where the whole title was read
        through and bore it out (`verification` ok); whole frames on any
        partial basis (the sample's windows alone, a copy not read through,
        a source not examined, a read-through that did not reach the end)
        are "unexamined" (FOUND_UNEXAMINED)."""
        f, v = self.fields, self.verification
        if f.left_combed:
            return "mixed"
        if v is not None and v.found:
            return v.found
        if f.found == "progressive" and (
                self.unproven or v is None or not (v.ok and v.frames and v.complete)):
            return FOUND_UNEXAMINED
        return self.sample_found

    @property
    def sample_found(self) -> str:
        """found_word as the sample alone says it."""
        return "mixed" if self.fields.left_combed else self.fields.found.replace("_", "-")

    @property
    def sample_done(self) -> str:
        """scan_done as the sample alone says it, before the whole title is
        verified (FieldsVerification)."""
        done, f = self.made_progressive, self.fields
        if done == "marked":
            return "deinterlaced-frame"
        if done == "deinterlaced":
            return f"deinterlaced-{self.deinterlace_rate}"
        if done == "inverse_telecine":
            return "inverse-telecine"
        if done == "fields_kept":
            return "fields-kept"
        if done == "field_matched":
            if f.found == "unknown":
                return "field-matched" if f.by == "pictures" else "unexamined"
            repeats = f.repeated_top + f.repeated_bottom
            if (f.found == "film" and self.read_through and f.frames
                    and not is_telecine_rate(self.source.frame_rate) and f.cadence_blocks == 0
                    and repeats <= FILM_MAX_REPEATS * f.frames
                    and (f.tff + f.bff + f.progressive) >= FILM_MIN_DETERMINED_SHARE * f.frames):
                return "inverse-telecine"
            return "field-matched"
        if f.may_hold_fields and not f.order_named:
            return "unexamined" if f.found == "unknown" else "fields-left"
        if f.left_combed:
            return "fields-left"
        if done == "as_found" and f.mark in INTERLACED_FIELD_ORDERS:
            return "progressive"
        # Marked progressive or not marked, whole frames: their record never
        # needs to let an original in fields go.
        return "none"

    @property
    def needs_verification(self) -> bool:
        """Whether the whole title is read through (FieldsVerification): an
        encode of a source the sample read whose windows are whole frames
        (`says_whole`, "fields-left" too: what the sample saw in a strip says
        nothing of the rest), or whose word is one of SCAN_READ_THROUGH
        (fields anywhere in it are found, and a decimate is kept only where
        every frame it dropped was a near-duplicate); a copy of whole frames
        marked as fields (decoded once through). A copy of a source marked
        progressive, or not marked, is the original's video bit for bit:
        not read through. Nor is a title made again (its plan carries the
        read-through that refused the first one), nor film or a mixture of
        more than FIELDMATCH_MAX_BITS, whose word is no word of nothing lost;
        nor any title with READ_THROUGH off."""
        if self.verification is not None:
            return False
        if not self.read_through:
            return False
        if self.all_copy:
            return self.says_whole and self.fields.mark in INTERLACED_FIELD_ORDERS
        if self.fields.by != "pictures" or not self.fields.frames:
            return False
        if self.made_progressive in ("deinterlaced", "marked"):
            return self.fields.found == "fields"
        return self.says_whole or self.sample_done in SCAN_READ_THROUGH

    @property
    def frame_rate(self) -> str:
        """The frame rate of the encoded rungs, as a fraction: the source's;
        twice it deinterlaced at the field rate (25 -> 50, 30000/1001 ->
        60000/1001); four fifths of it inverse telecined, the film's rate
        (30000/1001 or 2997/100 -> 24000/1001, 30/1 -> 24/1)."""
        try:
            rate = Fraction(self.source.frame_rate)
        except (ValueError, ZeroDivisionError):
            rate = Fraction(round(self.source.fps * 1000), 1000)
        if rate <= 0:
            rate = Fraction(round(self.source.fps * 1000), 1000)
        if self.made_progressive == "deinterlaced" and self.deinterlace_rate == "field":
            rate *= 2
        elif self.made_progressive == "inverse_telecine":
            # The film's own, as ffmpeg's caption fifo knows it (24000/1001 or
            # 24/1), however the source's 29.97 or 30 is written.
            rate = min((Fraction(24000, 1001), Fraction(24)),
                       key=lambda film: abs(film - rate * (TELECINE_CYCLE - 1) / TELECINE_CYCLE))
        return f"{rate.numerator}/{rate.denominator}"

    @property
    def fps(self) -> float:
        """frame_rate as a number."""
        return float(Fraction(self.frame_rate))

    @property
    def all_copy(self) -> bool:
        """Nothing for the transcoder to write: every rung is the original's
        own stream, which the packager reads (no copy it writes)."""
        return all(r.file is None for r in self.rungs)

    @property
    def keyframes(self) -> str:
        """How the encoded rungs place their keyframes:
          * "interval" — every rung is encoded: IDR forced every
            segment_seconds, identical across rungs -> fixed-length,
            aligned segments.
          * "source" — a rung is a stream copy whose keyframes we can't
            move: the encoded rungs copy the SOURCE keyframe positions
            (and nothing else) so the packager cuts every rung at the
            same instants.
          * "none" — nothing is encoded.
        """
        modes = {r.mode for r in self.rungs}
        if modes == {"copy"}:
            return "none"
        return "source" if "copy" in modes else "interval"


def box_for_height(height: int) -> tuple[int, int]:
    """16:9 box for a ladder height: 720 -> 1280x720, 480 -> 854x480."""
    width = int(math.ceil(height * 16 / 9 / 2)) * 2
    return width, height


def fit_within(src_w: int, src_h: int, box_w: int, box_h: int) -> tuple[int, int]:
    """Largest even size of the source's aspect ratio inside the box —
    the same numbers ffmpeg's scale=w=BW:h=BH:force_original_aspect_ratio
    =decrease:force_divisible_by=2 picks (the other side rounded to the
    NEAREST even number: 1918x802 into 854x480 -> 854x358; verified
    identical in ffmpeg 7.1 and 8.1). The encode scales to exactly this
    size, so the plan, the encode and renditions.json agree."""
    if src_w <= 0 or src_h <= 0:
        return box_w, box_h
    tmp_w = (box_h * src_w + src_h) // (2 * src_h) * 2
    tmp_h = (box_w * src_h + src_w) // (2 * src_w) * 2
    w, h = min(tmp_w, box_w), min(tmp_h, box_h)
    return max(2, w - w % 2), max(2, h - h % 2)


def _source_maxrate(height: int, codec: str, cap: CapCheck,
                    overrides_mbps: tuple[int | None, int | None]) -> int:
    """VBV maxrate of a source-size encode. HEVC: the NVENC_MAXRATE_*
    override of the source's bucket when one is set, else the cap of its
    kind and bucket, else (a cap switched off) the movies' default cap;
    the H.264 table otherwise."""
    if codec != "hevc":
        return _table_maxrate(height, codec)
    override = overrides_mbps[1] if cap.bucket == 2160 else overrides_mbps[0]
    if override:
        return int(override * 1_000_000)
    return cap.rate_bps or FALLBACK_MAXRATE_BPS[cap.bucket]


def rung_maxrates_mbps() -> dict[str, dict[str, float]]:
    """The VBV maxrate of a rung the ladder sets none for, Mbit/s, by the
    height of its box and its codec, as _table_maxrate reads it: a height
    between two rows takes the next one up, one above the last the last.
    The rules report gives it (rules.py), so the catalog's estimate of a
    package counts each rung at the maxrate this planner gives it."""
    return {str(h): dict(_RUNG_MAXRATE_MBPS[h]) for h in sorted(_RUNG_MAXRATE_MBPS)}


def _table_maxrate(height: int, codec: str) -> int:
    for h in sorted(_RUNG_MAXRATE_MBPS):
        if height <= h:
            return int(_RUNG_MAXRATE_MBPS[h][codec] * 1_000_000)
    return int(_RUNG_MAXRATE_MBPS[2160][codec] * 1_000_000)


def plan_renditions(
    probe: dict[str, Any],
    ladder: list[RungSpec],
    encoders: Encoders,
    *,
    segment_seconds: int = 6,
    nvenc_caps_mbps: tuple[int | None, int | None] = (None, None),
    item_type: str = "movie",
    caps: Caps = DEFAULT_CAPS,
    vulkan: VulkanDevice = NO_VULKAN,
    fields: Fields | None = None,
    deinterlace: str = DEFAULT_DEINTERLACE,
    read_through: bool = True,
) -> Plan:
    """Turn the ladder into concrete rungs for this source, an item of
    `item_type` ("movie", "episode", "extra"), under `caps`.
    `nvenc_caps_mbps` are the NVENC_MAXRATE_1080P / 2160P overrides of a
    source-size HEVC encode's maxrate (None: the cap's). `vulkan` is the
    device a Dolby Vision 5 source is reshaped on. `fields` is what the
    source's pictures were found to be (judge_fields; None: its mark alone
    decides, fields_by_mark), `deinterlace` the rate a source in fields
    is deinterlaced at (DEINTERLACE_RATES), and `read_through` whether the
    whole title may be read through as it is made (Plan.needs_verification).

    Raises SourceError, before any rung, for a source no rung may copy or
    encode as it is: a Dolby Vision base layer of compatibility 0, a Dolby
    Vision-only sample entry (dvh1, ...) without a record, profile 7 whose
    stream is not tagged PQ, and profile 5 when there is no Vulkan device.
    Dolby Vision with a compatible base layer (8.1, 8.2, 8.4) is planned as
    that base layer. Profile 7 is planned as its HDR10 base layer alone: a
    copy of it is one the transcoder writes, without the enhancement layer
    and the RPU (RungPlan.strip_dovi), and an encode reads the base layer.
    Profile 5 is planned as the HDR10 source it is reshaped to: an HDR
    source no rung copies (SourceInfo.hevc_copy_blocker).

    Rules, in order:
      1. A rung never upscales: a box the source already fits in collapses
         to the source size.
      2. A rung at source size whose codec the source already has is a
         stream copy (HEVC source, HEVC rung -> the locked skip rule):
         HEVC only when every HEVC decoder plays it (Main or Main 10,
         4:2:0, at most 10 bits, no Dolby Vision 5; else it is re-encoded
         to 4:2:0 at its own size) and the source is within its cap
         (SourceInfo.cap_check: else it is re-encoded at its own size, the
         cap its maxrate), H.264 only when it is browser-friendly.
      3. CPU rule: an HEVC source-size rung that would need libx265 on a
         browser-friendly H.264 source is a stream copy of the H.264 —
         unless the ladder names the rung's codec (`source:hevc`): then
         HEVC is a requirement and libx265 encodes it.
      4. Duplicates (same size + codec) collapse to the first one.
      5. Rungs sort largest first; v0 is the top and carries the audio
         and subtitle tracks for the packager.
      6. Bit depth: an HEVC encode is Main 10 when the source is HDR or
         has more than 8 bits — an SDR source stays SDR, its colour tags
         passed through (ffmpeg takes them from the decoded frames, and
         nothing here re-tags them) — and Main when it is 8-bit SDR.
         H.264 rungs are 8-bit; an HDR source's are tone-mapped. A Dolby
         Vision 5 source is HDR: its rungs are those of the HDR10 picture
         it is reshaped to.
      7. Maxrate: a scaled rung takes the table's; a source-size HEVC
         encode its kind's and bucket's cap (_source_maxrate); a maxrate
         the ladder names wins over both.
      8. Fields: a source in fields (Fields.in_fields: interlaced, or a
         telecined film) is never copied, whatever its codec: every rung is
         an encode of its frames made progressive (Plan.made_progressive),
         the CPU rule's H.264 pass-through included. Its rungs are those of
         any other source of its size; their frame rate is Plan.frame_rate.
    """
    src = SourceInfo.from_probe(probe)
    if deinterlace not in DEINTERLACE_RATES:
        raise LadderError(f"deinterlace must be one of {', '.join(DEINTERLACE_RATES)} "
                          f"(got {deinterlace!r})")
    if fields is None:
        fields = fields_by_mark(src.field_order)
    if (refused := src.dolby_vision_blocker) is not None:
        raise SourceError(refused)
    if src.dovi_reshape and not vulkan.ok:
        raise SourceError(
            f"Dolby Vision profile {src.dv_profile} is reshaped to HDR10 on a Vulkan "
            f"device, and this host has none ({vulkan.error[:240]}); kept the original"
        )
    cap = src.cap_check(item_type, caps)
    planned: list[RungPlan] = []
    seen: set[tuple[int, int, str]] = set()
    disp_w = src.display_width
    for spec in ladder:
        if spec.height is None or (src.width and src.height and src.height <= spec.height
                                   and disp_w <= box_for_height(spec.height)[0]):
            # Source-size rung: either the explicit "source" token or a box
            # the source already fits in (never upscale). Keeps the source's
            # SAR if it has one.
            width, height, scaled = src.width, src.height, False
            box_w, box_h = width, height
        else:
            box_w, box_h = box_for_height(spec.height)
            width, height = fit_within(disp_w, src.height, box_w, box_h)
            scaled = True

        codec = spec.codec
        hevc_at_source = not scaled and src.codec in HEVC_CODEC_NAMES and codec == "hevc"
        # A source that must be reshaped is never a copy, whatever its codec.
        h264_copyable = src.h264_browser_friendly and not src.dovi_reshape
        if hevc_at_source and src.hevc_copy_blocker is None and cap.over is None:
            mode, encoder, reason = "copy", "copy", f"source_already_hevc:{src.codec}"
            if src.dovi_base_layer:
                # Its base layer, copied without the other two layers.
                reason = f"dolby_vision_{src.dv_profile}_base_layer"
        elif not scaled and codec == "h264" and h264_copyable:
            mode, encoder, reason = "copy", "copy", "source_already_h264"
        elif (not scaled and codec == "hevc" and not spec.codec_named
              and encoders.hevc == "libx265" and h264_copyable):
            # The CPU rule: keep the H.264 instead of hours of libx265.
            # Only for a codec left to the default; a named one is kept.
            codec, mode, encoder = "h264", "copy", "copy"
            reason = "cpu_passthrough_h264"
        else:
            mode, encoder = "encode", encoders.for_codec(codec)
            if scaled:
                reason = f"scale_to_{height}p"
            elif hevc_at_source and src.hevc_copy_blocker is not None:
                reason = f"hevc_not_copyable:{src.hevc_copy_blocker}"
            elif hevc_at_source:
                reason = f"hevc_over_cap:{cap.over}"
            else:
                reason = f"{src.codec or 'unknown'}_to_{codec}"
        if mode == "copy" and fields.in_fields:
            # Copyable but for its fields (rule 8): encoded in the rung's own
            # codec, the CPU rule's H.264 left to the HEVC the rung asked for.
            codec = spec.codec
            mode, encoder = "encode", encoders.for_codec(codec)
            reason = f"{src.codec}_not_copyable:{fields.found}"

        key = (width, height, codec)
        if key in seen:
            continue
        seen.add(key)

        if mode == "encode":
            maxrate = spec.maxrate_bps or (
                _table_maxrate(height, codec) if scaled
                else _source_maxrate(height, codec, cap, nvenc_caps_mbps)
            )
        else:
            maxrate = None
        planned.append(RungPlan(
            id="", name=spec.name, codec=codec, mode=mode, encoder=encoder,
            width=width, height=height, scaled=scaled, box_width=box_w,
            box_height=box_h, maxrate_bps=maxrate,
            tonemap=mode == "encode" and src.hdr and codec == "h264",
            ten_bit=mode == "encode" and codec == "hevc" and (src.hdr or src.bit_depth > 8),
            reason=reason,
            strip_dovi=mode == "copy" and src.dovi_base_layer,
        ))

    # Largest first; at equal size HEVC before H.264 (the better codec is
    # the top rung). Stable for equal keys, so ladder order breaks ties.
    planned.sort(key=lambda r: (-(r.width * r.height), r.codec != "hevc"))
    rungs = [replace(r, id=f"v{i}") for i, r in enumerate(planned)]
    return Plan(source=src, rungs=rungs, segment_seconds=segment_seconds, cap=cap,
                fields=fields, deinterlace=deinterlace, read_through=read_through)
