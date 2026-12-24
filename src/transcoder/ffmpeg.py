"""ffprobe + ffmpeg invocations.

Responsibilities:
  1. `ffprobe()` — parse the source into a small dict (container,
     duration_ms, video, audio[], subtitles[]) used by the decision
     layer and by the encode pipeline.
  2. `detect_encoders()` — find out at startup whether NVENC actually
     works on this host (a GPU-less box has the encoder compiled in but
     no driver), and fall back to libx265 / libx264 per codec.
     `detect_decoder()` — find out at startup whether NVDEC decodes into
     CUDA frames that scale_cuda and NVENC take (README "GPU decoding").
  3. `vulkan_preflight()` — find out at startup whether ffmpeg can open a
     Vulkan device and run libplacebo on it, which a Dolby Vision 5
     source is reshaped with; it logs one line naming the Vulkan loader.
  4. `build_encode_command()` + `run_encode()` — ONE ffmpeg invocation
     per item: decode the source once (by NVDEC into GPU memory where it
     can, `decoder="cuda"`, else on the CPU, which a failed CUDA run falls
     back to), `split` it into one branch per encoded rung of the plan,
     and write one intermediate MKV per rung:
        - v0 (`prepared.mkv`, the top rung) carries every audio track
          and every Matroska-copyable subtitle track verbatim (the
          packager re-encodes audio downstream — doing it here would
          waste GPU time on a CPU-only operation), including image
          formats (PGS, VobSub) and rich text (ASS, SSA) that MP4 can't
          carry — the whole reason we use MKV for the intermediate —
          and MP4's own text captions (`mov_text`) written as SubRip;
        - v1..vN are video-only.
     Keyframes are forced identically on every encoded rung (see
     `_keyframe_args`) so the packager cuts all rungs at the same
     instants. A Dolby Vision 5 source is reshaped to HDR10 once, before
     the split (DOVI_RESHAPE_CHAIN), and a source in fields is made
     progressive there first (fields_chain; `examine_fields` says what its
     pictures are).

The atomic-rename pattern matters: every output is written to
`<name>.partial` first and `os.replace`d into place only after ffmpeg
exits 0. The packager's worker treats the existence of `prepared.mkv`
as proof of a complete handoff: the worker puts it into the inbox last,
after the lower rungs and `renditions.json`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from array import array
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median
from typing import Any

import structlog

from . import storage, sync
from .decision import (
    CPU_ENCODERS,
    DEFAULT_CAPS,
    DEFAULT_DEINTERLACE,
    FIELDS_CROP_X,
    FIELDS_CROP_Y,
    FIELDS_SIDE_X,
    FIELDS_STRIP_STEP,
    FIELDS_STRIP_Y,
    FIELDS_WINDOW_FRAMES,
    FIELDS_WINDOWS,
    HEVC_CODEC_NAMES,
    IDET_REPEATED,
    IDET_SINGLE,
    INTERLACED_FIELD_ORDERS,
    NO_VULKAN,
    NVENC_ENCODERS,
    ROLL_LINES,
    ROLL_MAX_LEFT,
    TS_BACK_SECONDS,
    TS_JUMP_SECONDS,
    Caps,
    Encoders,
    Fields,
    FieldsVerification,
    FieldsWindow,
    Plan,
    RungPlan,
    RungSpec,
    SourceInfo,
    VulkanDevice,
    fields_by_mark,
    judge_fields,
    parse_ladder,
    plan_renditions,
    verify_title,
    video_duration_ms,
)

log = structlog.get_logger(__name__)


# Subtitle codecs Matroska can carry losslessly via stream-copy. We
# stream-copy these into prepared.mkv so the packager downstream can
# extract them. The list is the intersection of "supported by ffmpeg's
# matroska muxer" and "documented in the Matroska spec" — any other
# source codec gets dropped from the intermediate, but for the text
# codecs below.
MATROSKA_SUBTITLE_COPY_CODECS = {
    "subrip", "srt", "ass", "ssa", "webvtt",
    "hdmv_pgs_subtitle", "dvb_subtitle", "dvd_subtitle",
    "microdvd",
}

# Text subtitle codecs Matroska cannot carry as they are, written into
# prepared.mkv as SubRip instead: `mov_text`, the MP4-native captions
# codec. Dropped, an MP4 whose video is encoded here was packaged without
# any of its subtitles (the packager reads them from prepared.mkv); text
# to text costs no GPU and next to no CPU, and the packager writes WebVTT
# from either.
MATROSKA_SUBTITLE_AS_SUBRIP_CODECS = {"mov_text"}

# HDR (PQ/HLG) -> SDR BT.709 for H.264 rungs: linearise, hable tone-map,
# back to BT.709 limited range. Same chain chino-stream's on-demand CPU
# path uses, so a packaged 720p looks like a live-transcoded one.
TONEMAP_CHAIN = (
    "zscale=transfer=linear:npl=100,format=gbrpf32le,"
    "tonemap=tonemap=hable:desat=0,"
    "zscale=primaries=709:transfer=709:matrix=709:range=tv,format=yuv420p"
)

# Dolby Vision 5 -> HDR10 (decision.DOVI_RESHAPED_PROFILES), once per
# source, before the split. ffmpeg's HEVC decoder hands each frame on
# with its RPU (frame side data "Dolby Vision Metadata"); the frames go up
# to the Vulkan device (in ffmpeg 7.1 hwupload takes no CUDA frames, so
# they come from system memory), libplacebo applies the RPU and renders
# PQ, BT.2020, limited range, and they come back down, still 10-bit, in
# `{fmt}`: what the top rung's encoder takes.
#
# The picture is the one the RPU composes, as it is (DOVI_AS_COMPOSED):
# libplacebo's tone mapping is off. Left at its defaults, it maps the
# composed picture once more, from the RPU's own black (source_min_pq)
# and scene peak (L1) to a display of 10,000 nits and no black: below the
# highlights darker than the RPU composes it (a profile 5 picture by 11
# 10-bit codes at 0.1 nits, 8 at 5 nits, 5 at 90 nits) and clipped above
# the L1 peak. Off, every patch of a test picture comes out within 1.5
# codes of the RPU's composition as ETSI GS CCM 001 defines it.
DOVI_AS_COMPOSED = ("tonemapping=clip:peak_detect=0:contrast_recovery=0"
                    ":extra_opts=tone_map_metadata=none")
DOVI_RESHAPE_CHAIN = (
    "format=yuv420p10le,hwupload,"
    "libplacebo=apply_dolbyvision=1:colorspace=bt2020nc:color_primaries=bt2020"
    ":color_trc=smpte2084:range=tv:" + DOVI_AS_COMPOSED + ":format={fmt},"
    "hwdownload,format={fmt}"
)
# The colour tags every rung of a reshaped source must come out with: the
# HDR10 rungs', and the tone-mapped H.264 rungs' (TONEMAP_CHAIN), limited
# range both (the source is full range). Checked on the outputs before
# they are handed off.
HDR10_TAGS = {"color_primaries": "bt2020", "color_transfer": "smpte2084",
              "color_space": "bt2020nc", "color_range": "tv"}
SDR_TAGS = {"color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709",
            "color_range": "tv"}
# The frame side data an RPU is exported as, and how many of the first
# frames must carry it before a Dolby Vision 5 source is encoded.
DOVI_FRAME_METADATA = "Dolby Vision Metadata"
DOVI_CHECK_FRAMES = 8
# What ffmpeg's HEVC decoder logs when it cannot read a frame's RPU. That
# frame, and those up to the next RPU it reads, carry no Dolby Vision
# metadata: libplacebo would leave them as they are, in the wrong colours.
DOVI_RPU_ERROR = "Error parsing DOVI NAL unit"

# Dolby Vision 7 to its HDR10 base layer, on a copy the transcoder writes
# (decision.DOVI_BASE_LAYER_PROFILES): filter_units drops the enhancement
# layer's and the RPU's NAL units (types 63 and 62) and leaves every other
# unit as it is, the base layer's SEI (its HDR10 static metadata) among
# them; dovi_rpu=strip=1 drops the configuration record, so the copy
# claims no Dolby Vision.
DOVI_EL_RPU_NAL_TYPES = (62, 63)
DOVI_STRIP_BSF = "filter_units=remove_types=62|63,dovi_rpu=strip=1"

# A source that may hold fields (decision.Plan.made_progressive), made
# progressive at the start of the filter chain, before the split and every
# scale and format, from the frames the CPU decodes (it is never decoded on
# the GPU). `{order}` is the field order the examination named
# (decision.Fields.order: tff or bff, never the frames' own flag):
#   * deinterlaced (video): bwdif, every frame (deint=all), at the field rate
#     (mode=send_field, one frame a field: 25 -> 50, 29.97 -> 59.94 frames a
#     second) or at the frame rate (mode=send_frame), Plan.deinterlace_rate;
#   * field-matched (a film at its own rate, film and video mixed, a source
#     the pictures could not tell of): fieldmatch puts the fields back into
#     whole frames where it can (2:2, a film shifted by a field, the film of
#     a 3:2 pulldown); bwdif deinterlaces the frames fieldmatch marks still
#     combed (deint=interlaced: an orphan field at a cut), then idet marks
#     the frames it still finds combed and a second bwdif deinterlaces those
#     (fieldmatch's marks miss most of a soft or slow picture's video: 208 of
#     240 frames of a slow pan stayed combed, none with idet; and idet alone,
#     which marks a frame only once its last few agree, left the lone orphan
#     field after a cut combed); at the source's rate, whole frames passing
#     through it as they are. For that, idet is asked for sums 1.25 times
#     each other: at its default, 1.04, it takes a whole frame of a moving
#     film for a combed one by chance, and up to 235 of 240 of them were
#     deinterlaced; at 1.25 none is, and video's sums are far more apart.
#     The price: titles in fields rolling over a film, a small part of the
#     picture, stay combed in some frames (69 of 240). A lower combpel, for
#     which fieldmatch marks more of those, is no way out: at 20 (its default
#     is 80) it marks every whole frame of a finely detailed moving picture;
#   * marked (a title whose sample is whole frames, with a part in fields; whole
#     frames with fields among them, of more bits a sample than fieldmatch
#     reads): the end of that chain alone, idet's marks at 1.25 and bwdif on
#     the frames that carry one. A frame idet misses stays combed; no whole one
#     is made from half of its lines, as fieldmatch's marks have it for every
#     film frame under a ticker in fields (51 dB to 40);
#   * inverse telecine (a 3:2 film whose cadence holds): the same, and
#     decimate drops the one duplicate in every 5 (29.97 -> 23.976), its
#     closed captions carried to the frames it keeps (CARRY_CAPTIONS_GRAPH).
#     decimate numbers what it keeps by count, as the captions' graph does
#     again, so the times are used up ahead of it (ON_THE_GRID);
#   * as found (whole frames, marked as fields or not marked): setfield=prog,
#     so that the encode is not marked as fields where its frames are whole.
DEINTERLACE_CHAIN = "bwdif=mode=send_{rate}:parity={order}:deint=all"
FIELDMATCH_FILTER = "fieldmatch=order={order}:combmatch=full"
MARKED_CHAIN = ("copy,idet=intl_thres=1.25,"
                "bwdif=mode=send_frame:parity={order}:deint=interlaced")
FIELDMATCH_CHAIN = (FIELDMATCH_FILTER + ","
                    "bwdif=mode=send_frame:parity={order}:deint=interlaced," + MARKED_CHAIN)
# decimate's threshold of a duplicate, in its own units (a share of the
# largest possible block difference, %): its default 1.1 calls a 3:2 film's
# repeat a distinct frame where coding noise lifts it (a made MPEG-2 film:
# up to 1.15); a frame decimate should not drop differs far more (the
# made clips' least: 21). The encode's decimate and its twin
# (DECIMATE_TWIN) take the same, so that they drop alike.
DECIMATE_DUPTHRESH = 4
# The frames of a film that is decimated, put on the grid of the source's rate
# by their times, one frame a slot: after decimate a gap in the picture's times
# is gone, and the picture would run ahead of the sound by its length from
# there on. Over a gap the frame before is held (fps), so the rungs keep a
# steady rate, their keyframes on the grid and nothing for a player to jump.
# A frame takes the slot after the one before it while its time is within
# GRID_SLACK slots of that (a time written to the millisecond, or a clock a
# little off, moves nothing), else the slot of its time: a frame lost is a
# slot held, and a time that falls back, frames dropped up to it. Slot 0 is
# the video's first time (`{first}`, seconds: SourceInfo.video_offset_s), or
# the first frame's where that comes earlier; where it comes later (a
# recording begun inside a group of pictures) it is held from slot 0 on. On a
# source without any of that, every frame passes as it is. `{rate}`: the
# source's, five fourths of the film's.
GRID_SLACK = 0.75
# What a proof allows of it (off_the_grid).
GRID_PROOF_SLACK = 0.7
ON_THE_GRID = (
    "settb=AVTB,"
    "setpts='(st(1,if(N,ld(1),min({first},PTS*TB)))*0"
    "+st(0,if(N*lte(abs((PTS*TB-ld(1))*{rate}-ld(0)-1),{slack}),"
    "ld(0)+1,round((PTS*TB-ld(1))*{rate}))))/({rate})/TB',"
    # fps leaves a time base of one frame, in which decimate's four fifths of
    # them have no times of their own (CARRY_CAPTIONS_GRAPH).
    "fps={rate}:start_time=0,settb=AVTB")
INVERSE_TELECINE_CHAIN = (FIELDMATCH_CHAIN + "," + ON_THE_GRID
                          + f",decimate=dupthresh={DECIMATE_DUPTHRESH}")
# The same with the frames numbered by count (Plan.by_count).
COUNTED_TELECINE_CHAIN = FIELDMATCH_CHAIN + f",decimate=dupthresh={DECIMATE_DUPTHRESH}"
FIELDS_PROGRESSIVE_CHAIN = "setfield=prog"

# ffmpeg closes a jump of an MPEG stream's clock (more than TS_JUMP_SECONDS)
# for every frame but the one it meets it at, which keeps its own time, far
# ahead of all that follow: a deinterlace lost the picture after it, and the
# grid would too. So that one frame is left out, ahead of all else that reads
# the times: one far from the frame before it and from the one before it that
# was kept, so that a step ffmpeg leaves takes one frame and no more. No step
# ffmpeg leaves in place is that long, and a real gap as long as that or
# shorter keeps every picture. `select`, since `setpts` would leave the filters
# behind it without the frame rate. `{jump}`: seconds.
CLOCK_JUMP_SECONDS = TS_JUMP_SECONDS
# How much further a sound's clock may step back than the picture's (sound_back)
# before the picture's times are not trusted: about a frame.
SOUND_BACK_SECONDS = 0.05
LONE_CLOCK_JUMP = ("select='not(gt(abs(t-prev_t),{jump})"
                   "*gt(abs(t-prev_selected_t),{jump}))'")

# Closed captions (A53 cc_data, which the decoder hands on with each frame)
# through the fields chains, pair for pair. fieldmatch keeps one frame for
# each, with its own captions, and bwdif re-times them at its output rate
# (ffmpeg 7.1's caption fifo, libavfilter/ccfifo.c) or, at a rate that fifo
# has no table for, leaves each frame's as they are. decimate drops a frame
# with its captions (a fifth of them); so the inverse telecine carries them
# around it. Its frames (`[p]`) lose their own captions after decimate and
# are numbered on the film's grid, by frame, from 0; every frame before
# decimate (`[c]`) is put just ahead of the film frame at four fifths of its
# own number, rounded up (ceil(4N/5), a tenth of a frame before it, on the
# same grid); interleave puts them in that order, and fps at the film's rate
# drops every one of them, its caption fifo keeping their captions for the
# film frame next out, each film frame once: one pad frame after the last
# (tpad) keeps the last from fps's end. Every pair comes out once, in order,
# from a source frame early (fps reads a frame ahead) to a fifth of a film
# frame late. The film's frames are decimate's, one a film frame, put back
# at the source's first picture to the microsecond (`{start_us}`,
# SourceInfo.video_offset_s), not rounded to the film's grid. `{rate}` is the
# film's (Plan.frame_rate, one fifo knows: 24000/1001 or 24/1).
CARRY_CAPTIONS_GRAPH = (
    "[{inp}]split=2[{p}c][{p}p];"
    "[{p}p]decimate=dupthresh={dup},sidedata=mode=delete:type=A53_CC,tpad=stop=1:stop_mode=clone,"
    "setpts=round(N/({rate})/TB)[{p}d];"
    "[{p}c]setpts=round((ceil(N*4/5)-0.1)/({rate})/TB)[{p}k];"
    "[{p}k][{p}d]interleave,fps={rate},settb=AVTB,setpts=PTS+{start_us}[{out}]")
# At the field rate, bwdif's fifo re-times a frame's captions onto its two
# fields' frames only at a rate it has a table for (59.94 or 60 out); at any
# other it hands the frame's captions on with both, each pair twice. There
# they are left out (CAPTIONS_LEFT_OUT): the package carries none, and the
# original, which has them, is kept for them.
CAPTION_FIELD_RATES = ("30000/1001", "30/1")
CAPTIONS_LEFT_OUT = "sidedata=mode=delete:type=A53_CC"

# The startup preflight: one generated frame through the reshaping chain.
VULKAN_PREFLIGHT_SOURCE = "color=c=black:s=256x144:r=25:d=0.2"
# ffmpeg's Vulkan device choice, at -v verbose: "Device 0 selected:
# NVIDIA GeForce RTX 3090 (discrete) (0x2204)".
_VULKAN_SELECTED = re.compile(r"Device (\d+) selected: (.+) \((\w+)\) \(0x[0-9a-fA-F]+\)")
# The lines of a failed preflight that say why (the loader's own, with
# VK_LOADER_DEBUG, and ffmpeg's), minus ffmpeg's generic option errors.
_VULKAN_WHY = re.compile(r"error|fail|unable|could not|not found|incompatible", re.IGNORECASE)
_VULKAN_NOISE = ("Failed to set value", "Error parsing global options", "Device creation failed")
_LOG_PREFIX = re.compile(r"^\[[^\]]+ @ 0x[0-9a-fA-F]+\] ")

# With source-aligned keyframes the encoders must not add keyframes of
# their own — one landing early in a segment window would move that
# rung's cut. The GOP ceiling only matters for sources with GOPs longer
# than this many seconds.
SOURCE_ALIGNED_MAX_GOP_SECONDS = 60

# GPU decoding (README "GPU decoding"): NVDEC, through ffmpeg's cuda
# hwaccel, hands its frames on in GPU memory, as CUDA frames, and the
# filters (scale_cuda) and NVENC take them there; no picture crosses to the
# CPU. With -hwaccel cuda ffmpeg picks the decoder that has it (its own av1
# decoder rather than libdav1d). One CUDA device: a second beside the
# decoder's, so that the encoders of system memory frames open contexts of
# their own, kept none of NVENC_LEVEL_RACE away (_nvenc_failure catches
# it) and cost every run about 0.8 GB of GPU memory and 0.2 s to start. The
# frames' layout, by the source's bits, is a 4:2:0 one NVENC takes as it is:
CUDA_DECODE_ARGS = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
CUDA_FRAME_FORMATS = {8: "nv12", 10: "p010le"}
# A rung that needs neither a scale nor another layout gets the frames
# through `format=cuda`, which converts nothing and takes CUDA frames only:
# frames the decoder handed on in system memory after all (NVDEC turned
# the source down) fail the run at its first frame, and run_encode makes
# it again on the CPU, rather than encoding them unnoticed.
CUDA_GUARD = "format=cuda"
# The planar twin of each, which the CPU's tone-mapping (zscale) is fed, as
# the CPU path feeds it straight from the software decoder.
PLANAR_FORMATS = {"nv12": "yuv420p", "p010le": "yuv420p10le"}
# How scale_cuda scales. Its bicubic and lanczos read a fixed 4x4 texels
# whatever the ratio, so a downscale skips detail and aliases; its bilinear
# widens with the ratio, up to 3x (taps {w, 1, w}). A rung further down than
# 3x is scaled in halves until it is within 3x of its size
# (_cuda_scale_steps). It stays softer than the CPU path's swscale bicubic:
# against a lanczos reference (a test pattern with grain; PSNR Y/U/V) 4K to
# 1080p 47.5/46.1/42.3 dB where the CPU path's is 59.3/55.4/51.4, 1080p to
# 720p 48.7/47.8/41.4 (CPU 56.9/55.9/50.0); bicubic, lanczos, or halves to
# 2x were no closer, and scale_cuda's lanczos shifts the chroma (U 26 dB).
CUDA_SCALE_ALGO = "bilinear"
CUDA_SCALE_MAX_RATIO = 3
# The startup probe's clip, encoded with hevc_nvenc as HEVC Main 10 (NVDEC
# decodes no HEVC under 144 lines).
CUDA_PROBE_SOURCE = "testsrc2=s=320x180:r=25:d=0.2"
# An encode whose progress (frames, bytes written, time encoded) stands
# still this long is taken for hung (in NVDEC, NVENC, CUDA or anywhere) and
# killed (_run_watched): a GPU run is made again on the CPU, any other run
# fails its step. Its progress comes every PROGRESS_SECONDS. One that has
# not died KILL_WAIT_SECONDS after its kill (a call into the driver that
# does not return) fails its step and leaves the pod unhealthy
# (unkillable(), /healthz), for the kubelet to restart it.
STALL_SECONDS = 600
PROGRESS_SECONDS = 5
KILL_WAIT_SECONDS = 30
# The ffmpeg runs that had not died after their kill (_run_watched).
_UNKILLED: list[str] = []
# What ffmpeg writes when a frame was not decoded (the CLI's "Decoding
# error", a hwaccel that failed a picture, a CUDA call that failed): a GPU
# run that writes any of it, whatever its exit code, is made again on the
# CPU, which conceals what it cannot decode as it always has. Matched
# without regard to case.
GPU_DECODE_ERRORS = ("decoding error", "error while decoding", "hardware accelerator failed",
                     "error submitting packet to decoder", "cuda_error")

# What every NVENC output is checked against (_nvenc_failure), on either
# path, before it is handed off: the profile it was asked for, a DPB no
# larger than NVENC's own for system memory frames at any preset (HEVC 6
# pictures, sps_max_dec_pic_buffering_minus1 5 (p1: 4); H.264 4 reference
# frames (p1: 3)), and a level no higher than the lowest the spec allows for
# its coded size, frame rate (the highest of its average, its base rate and
# the one its VUI names, which NVENC was given) and VBV maxrate with that
# DPB, the level NVENC picks itself (the VBV buffer, twice the maxrate,
# does not raise it). Six pictures fit any HEVC level at any size it
# allows, so an HEVC level above it is NVENC_LEVEL_RACE's.
NVENC_MAX_HEVC_DPB = 6
NVENC_MAX_H264_REFS = 4
# general_level_idc, MaxLumaPs, MaxLumaSr, MaxBR (Main tier, kbit/s): H.265
# table A.8 / A.9.
HEVC_LEVELS = (
    (30, 36_864, 552_960, 128), (60, 122_880, 3_686_400, 1_500),
    (63, 245_760, 7_372_800, 3_000), (90, 552_960, 16_588_800, 6_000),
    (93, 983_040, 33_177_600, 10_000), (120, 2_228_224, 66_846_720, 12_000),
    (123, 2_228_224, 133_693_440, 20_000), (150, 8_912_896, 267_386_880, 25_000),
    (153, 8_912_896, 534_773_760, 40_000), (156, 8_912_896, 1_069_547_520, 60_000),
    (180, 35_651_584, 1_069_547_520, 60_000), (183, 35_651_584, 2_139_095_040, 120_000),
    (186, 35_651_584, 4_278_190_080, 240_000),
)
# level_idc, MaxMBPS, MaxFS, MaxDpbMbs, MaxBR (kbit/s, x1.25 for High): H.264
# table A-1.
H264_LEVELS = (
    (10, 1_485, 99, 396, 64), (11, 3_000, 396, 900, 192), (12, 6_000, 396, 2_376, 384),
    (13, 11_880, 396, 2_376, 768), (20, 11_880, 396, 2_376, 2_000),
    (21, 19_800, 792, 4_752, 4_000), (22, 20_250, 1_620, 8_100, 4_000),
    (30, 40_500, 1_620, 8_100, 10_000), (31, 108_000, 3_600, 18_000, 14_000),
    (32, 216_000, 5_120, 20_480, 20_000), (40, 245_760, 8_192, 32_768, 20_000),
    (41, 245_760, 8_192, 32_768, 50_000), (42, 522_240, 8_704, 34_816, 50_000),
    (50, 589_824, 22_080, 110_400, 135_000), (51, 983_040, 36_864, 184_320, 240_000),
    (52, 2_073_600, 36_864, 184_320, 240_000), (60, 4_177_920, 139_264, 696_320, 240_000),
    (61, 8_355_840, 139_264, 696_320, 480_000), (62, 16_711_680, 139_264, 696_320, 800_000),
)


# How long the source's probe may take, seconds.
PROBE_TIMEOUT = 300


class TranscodeError(RuntimeError):
    """Raised when ffprobe/ffmpeg fail. Message is captured into the
    transcode step's `error` column for operator triage."""


class PictureTimesMoved(TranscodeError):
    """A decimated title whose frames went on the grid of times that are not
    the picture's own (sound_first): made again with them counted."""


def ffprobe(path: Path) -> dict[str, Any]:
    """Run ffprobe and return a normalised payload:

        {
          "container": "matroska,webm",
          "duration_ms": 5400000,
          "video": {"codec_name": "h264", "width": 1920, "height": 1080,
                    "bit_rate": "8000000", ...},
          "video_index": 0,
          "audio": [{"codec_name": "ac3", "channels": 6, ...}, ...],
          "subtitles": [{"codec_name": "hdmv_pgs_subtitle", ...}, ...],
        }

    `video` is the first video stream that is NOT an attached picture
    (cover art some MP4/MKV rips carry as a "video" stream), and
    `video_index` its absolute stream index, so the encode maps the
    real picture even when the poster comes first. `videos` are all the
    video streams but cover art (the cap's bucket is the tallest's and the
    widest's),
    and `size_bytes` the file's size (the cap's size rule, its bit rate
    fallback, and the check of a statistics tag against the file).

    We pass exactly the same flags as packager/_ffprobe so any future
    debugging that compares the two services' probes is reading the
    same raw payload.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=PROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        # A probe that does not answer plans nothing: the step fails, and the
        # original is kept. Where the file cannot be read either, it waits.
        storage.judge("ffprobe", None, path, failed=True)
        raise TranscodeError(f"ffprobe gave no answer in {PROBE_TIMEOUT} s") from None
    storage.judge("ffprobe", result.stderr, path, failed=result.returncode != 0)
    if result.returncode != 0:
        raise TranscodeError(
            f"ffprobe exited {result.returncode}: "
            f"{(result.stderr or '').strip()[:500] or '(no stderr)'}"
        )
    raw = json.loads(result.stdout or "{}")
    fmt = raw.get("format", {})
    try:
        duration_ms = int(float(fmt.get("duration", "0")) * 1000)
    except (TypeError, ValueError):
        duration_ms = 0
    streams = raw.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    pictures = [s for s in videos if not (s.get("disposition") or {}).get("attached_pic")]
    main_video = next(iter(pictures), videos[0] if videos else {})
    try:
        size_bytes = int(fmt.get("size")) if fmt.get("size") else None
    except (TypeError, ValueError):
        size_bytes = None
    try:
        start_time = float(fmt.get("start_time") or 0.0)
    except (TypeError, ValueError):
        start_time = 0.0
    return {
        "container": fmt.get("format_name", ""),
        "duration_ms": duration_ms,
        # Earliest timestamp over all streams. ffmpeg shifts every input
        # timestamp by -start_time before encoding; the contract records
        # that shift so the packager can put the original on the same
        # timeline (renditions.py, "timestampOffset").
        "start_time": start_time,
        "bit_rate": fmt.get("bit_rate"),
        "size_bytes": size_bytes,
        "video": main_video,
        "videos": pictures,
        "video_index": main_video.get("index") if main_video else None,
        "audio": [s for s in streams if s.get("codec_type") == "audio"],
        "subtitles": [s for s in streams if s.get("codec_type") == "subtitle"],
    }


# An MP4 whose start was cut off without converting it has an edit list that
# starts inside a group of pictures: what came before the cut is still in the
# file, at times before its start, marked as not to be shown. A decoder drops
# those pictures. Sound and subtitles would be written with the rest, and
# ffmpeg 7.1 moves an output that begins before 0 up to 0, its picture with it,
# but not one without them: the sound was heard before the first picture, and
# the lower rungs ran ahead of it.
#
# An audio encoder's priming is before the start and marked so too, and how much
# there is depends on the codec: none for FLAC, ALAC, PCM, DTS and TrueHD, two
# packets for HE-AAC, for Opus what the stream says is skipped (its
# initial_padding), else three (AAC's 2112 samples at most). More than that of a
# track, or any beside pictures that are hidden, is of the part cut off; so is
# any hidden subtitle. A stream the probe says less of gets the three.
PRIMING_PACKETS = 3
HE_AAC_PRIMING_PACKETS = 2
UNPRIMED_CODECS = ("flac", "alac", "dts", "truehd", "mlp")  # and every pcm_*
# A pre-skip is a number of samples, a packet's time rounded to the file's unit.
PRE_SKIP_ROUNDING = 0.001
HIDDEN_LOOK_SECONDS = 3
# A track's packets from the output's start on, none before it: a bitstream
# filter, which what is encoded again (MP4's captions) goes through too.
_FROM_0 = r"noise=drop=lt(pts\,0)"
FROM_ITS_START = ["-bsf:a", _FROM_0, "-bsf:s", _FROM_0]


def _more_than_priming(stream: dict[str, Any], hidden: list[float], start: float) -> bool:
    """Whether a sound `stream`'s packets before the `start`, shown at `hidden`,
    are more than what its encoder primes with."""
    codec = str(stream.get("codec_name") or "")
    if codec == "opus":
        skipped, rate = (_seconds(stream.get(k)) for k in ("initial_padding", "sample_rate"))
        if skipped is not None and rate:
            return start - min(hidden) > skipped / rate + PRE_SKIP_ROUNDING
    if codec in UNPRIMED_CODECS or codec.startswith("pcm_"):
        return True
    if codec == "aac" and str(stream.get("profile") or "").startswith("HE-AAC"):
        return len(hidden) > HE_AAC_PRIMING_PACKETS
    return len(hidden) > PRIMING_PACKETS


def hides_its_start(path: Path, probe: dict[str, Any]) -> bool:
    """Whether the file at `path`, `probe` its ffprobe(), holds sound or
    subtitles from before its start that are not to be played: an MP4's edit
    list's (no other container's reader puts a packet there). Its packets up
    to HIDDEN_LOOK_SECONDS after its start are listed: what is before the
    start comes first, a track at most a second behind the others."""
    if "mov" not in (probe.get("container") or "").split(","):
        return False
    start = probe.get("start_time") or 0.0
    pictures = subtitles = False
    sound: dict[str, list[float]] = {}  # when the hidden packets are, by sound stream
    heard: set[str] = set()             # the streams listed at or after the start
    for kind, index, at in _first_packets(path, start):
        if at >= start:
            heard.add(index)
            continue
        if kind == "video":
            pictures = True
        elif kind == "subtitle":
            subtitles = True
        elif kind == "audio":
            sound.setdefault(index, []).append(at)
    streams = {str(s.get("index")): s for s in probe.get("audio") or []}
    if subtitles or any(pictures or _more_than_priming(streams.get(i, {}), times, start)
                        for i, times in sound.items()):
        return True
    # A track that holds nothing but what is hidden ended before the cut,
    # however long before: no priming, which sound follows.
    alone = sound.keys() - heard
    return bool(alone) and any(str(i) in alone for i in sound_over_before_start(path, probe))


def sound_over_before_start(path: Path, probe: dict[str, Any]) -> tuple[int, ...]:
    """The sound streams, by their index, of a file that hides its start
    (hides_its_start) with nothing from that start on: tracks that ended before
    the cut. Left in, such a stream comes out with no packet at all, which the
    packager fails a title for."""
    start = probe.get("start_time") or 0.0
    heard = {index for kind, index, at in _first_packets(path, start)
             if kind == "audio" and at >= start}
    return tuple(
        s["index"] for s in probe.get("audio") or []
        # One not heard in the first seconds may begin later than that.
        if str(s["index"]) not in heard and not any(
            at >= start for _, _, at in _packets_of(path, "-select_streams", str(s["index"]))))


def _first_packets(path: Path, start: float) -> list[tuple[str, str, float]]:
    """_packets_of the file up to HIDDEN_LOOK_SECONDS after its `start`."""
    return _packets_of(path, "-read_intervals", f"%{start + HIDDEN_LOOK_SECONDS:.6f}")


def _packets_of(path: Path, *narrowed: str) -> list[tuple[str, str, float]]:
    """(what it is of, its stream, when it is shown) for each packet of the file
    at `path` that has a time; `narrowed`: ffprobe's arguments for which."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *narrowed, "-show_entries",
             "packet=codec_type,stream_index,pts_time", "-of", "compact", str(path)],
            capture_output=True, text=True, errors="replace", timeout=PACKETS_TIMEOUT,
            stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        storage.judge("ffprobe", None, path, failed=True)
        raise TranscodeError(f"ffprobe gave no answer in {PACKETS_TIMEOUT} s") from None
    storage.judge("ffprobe", result.stderr, path, failed=result.returncode != 0)
    if result.returncode != 0:
        raise TranscodeError(f"ffprobe exited {result.returncode}: "
                             f"{(result.stderr or '').strip()[:500] or '(no stderr)'}")
    packets = []
    for line in result.stdout.splitlines():
        said = dict(p.split("=", 1) for p in line.split("|")[1:] if "=" in p)
        at = _seconds(said.get("pts_time"))
        if at is not None:
            packets.append((said.get("codec_type", ""), said.get("stream_index", ""), at))
    return packets


@dataclass(frozen=True)
class EncodeProfile:
    """Resolved per-resolution rate-control numbers + identifying
    label. The label goes into the step `details` column so the
    Processing tile can show 'nvenc-1080p' vs 'nvenc-2160p' without
    parsing the maxrate string."""
    label: str
    maxrate_mbps: int


def pick_profile(
    width: int,
    height: int,
    maxrate_1080p_mbps: int,
    maxrate_2160p_mbps: int,
) -> EncodeProfile:
    """Map the source resolution onto one of two profiles. Anything
    wider than 1920 counts as UHD; anything else uses the HD/SD cap.
    This two-bucket split is a common shape for hardware-accelerated
    transcoders — narrower buckets risk visibly dropping bitrate on,
    say, 1440p uploads that aren't quite 4K.

    The worker no longer uses it: an encode's maxrate and its step label
    follow the cap's bucket, 2160 from 2000 lines or 3200 wide
    (decision.cap_bucket)."""
    if max(width, height) > 1920:
        return EncodeProfile(label="nvenc-2160p", maxrate_mbps=maxrate_2160p_mbps)
    return EncodeProfile(label="nvenc-1080p", maxrate_mbps=maxrate_1080p_mbps)


# ------------------------------------------------------------- settings
@dataclass(frozen=True)
class EncodeSettings:
    """Everything the encode path needs, resolved once at startup."""
    ladder: tuple[RungSpec, ...] = field(default_factory=lambda: tuple(parse_ladder("")))
    encoders: Encoders = NVENC_ENCODERS
    # Forced keyframe interval == the packager's HLS segment duration.
    segment_seconds: int = 6
    nvenc_preset: str = "p5"
    nvenc_cq: int = 23
    # NVENC_MAXRATE_1080P / 2160P: overrides of a source-size HEVC encode's
    # maxrate, by bucket; None leaves it to the caps.
    maxrate_1080p_mbps: int | None = None
    maxrate_2160p_mbps: int | None = None
    caps: Caps = DEFAULT_CAPS
    x264_preset: str = "medium"
    x264_crf: int = 23
    x265_preset: str = "medium"
    x265_crf: int = 24
    # The Vulkan device a Dolby Vision 5 source is reshaped on (the
    # startup preflight's); none: such a source fails its step.
    vulkan: VulkanDevice = NO_VULKAN
    # Where a source is decoded: "cuda" (NVDEC into GPU memory, for the
    # sources and rungs it serves: cuda_decode_blocker) when the startup
    # probe found it working (detect_decoder), else "cpu", as before.
    decoder: str = "cpu"
    # The rate a source in fields is deinterlaced at (DEINTERLACE): "field"
    # or "frame" (decision.DEINTERLACE_RATES).
    deinterlace: str = DEFAULT_DEINTERLACE
    # Whether whole titles are read through for fields (READ_THROUGH).
    read_through: bool = True


# ------------------------------------------------------- NVENC detection
def _nvenc_works(encoder: str, ffmpeg_bin: str = "ffmpeg") -> tuple[bool, str]:
    """Encode one black frame with `encoder`. The BtbN build always has
    NVENC compiled in, so `-encoders` can't tell; only opening the
    encoder does ("Cannot load libcuda.so.1" without a driver, "No
    capable devices found" without a GPU). ~1 s, startup only."""
    try:
        result = subprocess.run(
            [
                ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x144:r=25:d=0.2",
                "-frames:v", "1", "-c:v", encoder, "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)[:300]
    return result.returncode == 0, (result.stderr or "").strip()[-300:]


def detect_encoders(mode: str = "auto", ffmpeg_bin: str = "ffmpeg") -> Encoders:
    """Resolve the ENCODER setting into concrete encoders.

      * `cpu`   — libx265 / libx264, no probe.
      * `nvenc` — NVENC for both codecs; raises if the probe fails, so a
                  host that was promised a GPU fails loudly at startup.
      * `auto`  — probe each NVENC encoder, fall back to the CPU encoder
                  per codec (the default; a GPU-less box just works).
    """
    mode = (mode or "auto").strip().lower()
    if mode == "cpu":
        return CPU_ENCODERS
    if mode not in ("auto", "nvenc"):
        raise TranscodeError(f"ENCODER must be auto, nvenc or cpu (got {mode!r})")
    probes = {enc: _nvenc_works(enc, ffmpeg_bin) for enc in ("hevc_nvenc", "h264_nvenc")}
    for enc, (ok, err) in probes.items():
        log.info("transcoder.encoder.probe", encoder=enc, ok=ok, error=None if ok else err)
    if mode == "nvenc":
        failed = [enc for enc, (ok, _) in probes.items() if not ok]
        if failed:
            raise TranscodeError(
                f"ENCODER=nvenc but {', '.join(failed)} failed to open: "
                f"{probes[failed[0]][1]}"
            )
        return NVENC_ENCODERS
    return Encoders(
        hevc="hevc_nvenc" if probes["hevc_nvenc"][0] else CPU_ENCODERS.hevc,
        h264="h264_nvenc" if probes["h264_nvenc"][0] else CPU_ENCODERS.h264,
    )


# ------------------------------------------------------- NVDEC detection
def _cuda_decode_works(ffmpeg_bin: str = "ffmpeg") -> tuple[bool, str]:
    """Decode a few frames of HEVC Main 10, which hevc_nvenc writes first,
    with NVDEC into CUDA frames, take them to 8 bits with scale_cuda and
    encode them with hevc_nvenc: the pieces a CUDA-decoded encode runs on,
    once (the driver's NVDEC, the CUDA kernels of the filters, NVENC from
    GPU memory). Frames that came out of the decoder in system memory fail
    the scale_cuda. About 1 s, startup only, and once more the 5 s in which
    the driver compiles scale_cuda's kernels from their PTX when its cache
    (CUDA_CACHE_PATH, which the image sets) has none of them yet: the first
    encode that scales then finds them there."""
    with tempfile.TemporaryDirectory(prefix="transcoder-cuda-") as tmp:
        clip = str(Path(tmp) / "probe.mkv")
        runs = [
            ["-f", "lavfi", "-i", CUDA_PROBE_SOURCE, "-c:v", "hevc_nvenc",
             "-profile:v", "main10", "-pix_fmt", "p010le", clip],
            [*CUDA_DECODE_ARGS, "-i", clip, "-filter_complex", "[0:v]scale_cuda=format=nv12[o]",
             "-map", "[o]", "-c:v", "hevc_nvenc", "-f", "null", "-"],
        ]
        for args in runs:
            try:
                result = subprocess.run(
                    [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error", *args],
                    capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                return False, str(e)[:300]
            if result.returncode != 0:
                return False, ((result.stderr or "").strip()[-300:]
                               or f"ffmpeg exited {result.returncode}")
    return True, ""


def detect_decoder(mode: str = "auto", encoders: Encoders = NVENC_ENCODERS,
                   ffmpeg_bin: str = "ffmpeg") -> str:
    """Resolve the DECODER setting into where the sources are decoded, and
    log it in one line (`transcoder.decoder.probe`):

      * `cpu`  — ffmpeg's software decoders, no probe (as before).
      * `auto` — "cuda" when HEVC is encoded with NVENC and the probe
                 (_cuda_decode_works) decodes on the GPU, else "cpu" (the
                 default; a host without a GPU just works).

    "cuda" decodes only the sources and rungs NVDEC serves
    (cuda_decode_blocker), and a CUDA run that fails is run again on the
    CPU (run_encode)."""
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "cpu"):
        raise TranscodeError(f"DECODER must be auto or cpu (got {mode!r})")
    # ok: the probe's verdict, None when none was run.
    ok: bool | None = None
    error = ""
    if mode == "cpu":
        reason: str | None = "DECODER=cpu"
    elif encoders.hevc != "hevc_nvenc":
        reason = f"HEVC is encoded with {encoders.hevc}"
    else:
        ok, error = _cuda_decode_works(ffmpeg_bin)
        reason = None if ok else "the probe failed"
    decoder = "cuda" if ok else "cpu"
    emit = log.warning if ok is False else log.info
    emit("transcoder.decoder.probe", decoder=decoder, ok=ok, reason=reason, error=error or None)
    return decoder


# ------------------------------------------------------- Vulkan preflight
def vulkan_loader_version() -> str | None:
    """The Vulkan loader's version ("1.3.204"), as the loader reports it
    (vkEnumerateInstanceVersion), or None when there is no loader. Only
    the loader is asked: it loads no driver for this call."""
    try:
        loader = ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return None
    query = getattr(loader, "vkEnumerateInstanceVersion", None)
    if query is None:
        return "1.0"  # a Vulkan 1.0 loader has no version query
    version = ctypes.c_uint32(0)
    if query(ctypes.byref(version)) != 0:
        return None
    v = version.value
    return f"{v >> 22 & 0x7F}.{v >> 12 & 0x3FF}.{v & 0xFFF}"


def _vulkan_why(stderr: str) -> str:
    """Why a preflight run failed, from its stderr: the loader's messages
    and ffmpeg's errors, last four, without ffmpeg's generic option-parsing
    lines."""
    lines: list[str] = []
    for raw in (stderr or "").splitlines():
        line = _LOG_PREFIX.sub("", raw.strip())
        if (line and _VULKAN_WHY.search(line) and not line.startswith(_VULKAN_NOISE)
                and line not in lines):
            lines.append(line)
    return " | ".join(lines[-4:])[:400] or (stderr or "").strip()[-300:] or "(no stderr)"


def vulkan_preflight(ffmpeg_bin: str = "ffmpeg", *, allow_software: bool = False) -> VulkanDevice:
    """Find the Vulkan device a Dolby Vision 5 source is reshaped on, once
    at startup, and log it in one line (`transcoder.vulkan.preflight`,
    with the loader's version): one generated frame through the very
    chain an encode runs (DOVI_RESHAPE_CHAIN), so the loader, a driver,
    the device, the upload and download and libplacebo all have to work.
    The loader's own complaints (VK_LOADER_DEBUG=error,warn) end up in
    the reason when they don't.

    A software device (Mesa's lavapipe, say) is no device here unless
    `allow_software`: the reshaping runs on a GPU. Without a device, a
    Dolby Vision 5 source fails its transcode step (fail closed), with
    this reason."""
    loader = vulkan_loader_version()
    args = [
        ffmpeg_bin, "-nostdin", "-hide_banner", "-v", "verbose",
        "-init_hw_device", "vulkan=vk", "-filter_hw_device", "vk",
        "-f", "lavfi", "-i", VULKAN_PREFLIGHT_SOURCE, "-frames:v", "1",
        "-vf", DOVI_RESHAPE_CHAIN.format(fmt="yuv420p10le"), "-f", "null", "-",
    ]
    index: str | None = None
    name = why = ""
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
            env={**os.environ, "VK_LOADER_DEBUG": "error,warn"},
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        why = str(e)[:300]
    else:
        selected = _VULKAN_SELECTED.search(result.stderr or "")
        if selected:
            name = f"{selected.group(2)} ({selected.group(3)})"
        if result.returncode != 0:
            why = _vulkan_why(result.stderr)
        elif selected and selected.group(3) == "software" and not allow_software:
            why = f"the only Vulkan device is a software one, {name}"
        else:
            index = selected.group(1) if selected else ""
    if index is None:
        why = (f"Vulkan loader {loader}: {why}" if loader
               else f"no Vulkan loader (libvulkan.so.1): {why}")
    device = VulkanDevice(index=index, name=name, loader=loader, error=why)
    emit = log.info if device.ok else log.warning
    emit(
        "transcoder.vulkan.preflight",
        ok=device.ok,
        loader=loader,
        device=name or None,
        error=why or None,
        dolby_vision_5="reshaped to HDR10" if device.ok else "refused: its step fails",
    )
    return device


# ---------------------------------------------------------- the command
def _rate(bps: int) -> str:
    """8_000_000 -> '8M', 1_500_000 -> '1500k' (ffmpeg's suffixes)."""
    if bps % 1_000_000 == 0:
        return f"{bps // 1_000_000}M"
    return f"{max(1, bps // 1000)}k"


def _subtitle_maps(
    probe_subtitles: list[dict[str, Any]] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Map the subtitle streams Matroska can carry: (maps, codecs,
    dropped). Those it can stream-copy are copied; MP4's text captions
    (MATROSKA_SUBTITLE_AS_SUBRIP_CODECS) are written as SubRip, each
    named by its place among the output's subtitle streams (the last
    matching `-c` wins); any other is left out and named in `dropped`.
    The default `-map 0:s?` would include every subtitle stream and then
    the muxer rejects one it cannot carry. Without a probe, fall back to
    the optional glob (only useful when the caller knows the source is
    sub-clean)."""
    if probe_subtitles is None:
        return ["-map", "0:s?"], ["-c:s", "copy"], []
    maps: list[str] = []
    codecs: list[str] = ["-c:s", "copy"]
    dropped: list[str] = []
    out = 0
    for i, s in enumerate(probe_subtitles):
        codec = (s.get("codec_name") or "").lower()
        if codec in MATROSKA_SUBTITLE_AS_SUBRIP_CODECS:
            codecs.extend([f"-c:s:{out}", "srt"])
        elif codec not in MATROSKA_SUBTITLE_COPY_CODECS:
            dropped.append(codec or "unknown")
            continue
        maps.extend(["-map", f"0:s:{i}"])
        out += 1
    return maps, codecs, dropped


def _filters(rung: RungPlan) -> list[str]:
    """Per-rung filter chain: fit into the rung's box, then either the
    HDR->SDR tone-map, a 10-bit 4:2:0 format (HEVC rungs of an HDR source
    or of one above 8 bits), or plain 8-bit 4:2:0. The format filters
    keep the frames' colour tags, which the encoder then writes."""
    chain: list[str] = []
    if rung.scaled:
        # The planner already fitted the source's DISPLAY size into the
        # rung's box; scale to exactly that with square pixels. (Letting
        # scale keep the aspect itself leaves a near-1 SAR such as
        # 1280:1281 on 854x480, and an anamorphic DVD's 64:45 SAR on
        # every rung.)
        chain.append(f"scale={rung.width}:{rung.height},setsar=1")
    if rung.tonemap:
        chain.append(TONEMAP_CHAIN)
    elif rung.ten_bit:
        chain.append("format=p010le" if rung.encoder.endswith("_nvenc") else "format=yuv420p10le")
    else:
        chain.append("format=yuv420p")
    return chain


def _cuda_scale_steps(width: int, height: int, to_w: int, to_h: int) -> list[tuple[int, int]]:
    """The sizes scale_cuda takes a picture through, from width x height to
    to_w x to_h: halves (even) while the picture is more than
    CUDA_SCALE_MAX_RATIO times the target either way, then the target.
    3840x2160 to 854x480: 1920x1080, 854x480; to 1280x720: one step."""
    steps: list[tuple[int, int]] = []
    while width > CUDA_SCALE_MAX_RATIO * to_w or height > CUDA_SCALE_MAX_RATIO * to_h:
        width, height = max(2, width // 4 * 2), max(2, height // 4 * 2)
        steps.append((width, height))
    return [*steps, (to_w, to_h)]


def _down_on_the_cpu(rung: RungPlan, src: SourceInfo) -> bool:
    """Whether the rung's frames must come down to the CPU for what the CPU
    path does to them: the tone-map, and an 8-bit rung of a source above 8
    bits, which swscale takes down to 8 bits with its dither, where
    scale_cuda would cut the two bits off (a ramp bands, and the picture
    darkens by half a step on average)."""
    return rung.tonemap or (not rung.ten_bit and src.bit_depth > 8)


def _cuda_filters(rung: RungPlan, src: SourceInfo, *, cuda_frames: bool) -> list[str]:
    """_filters for CUDA frames, the source's as NVDEC hands them on: the
    same steps on the GPU. scale_cuda fits the frames into the rung's box
    (square pixels, as `scale`; CUDA_SCALE_ALGO, in steps beyond 3x) and
    leaves them in the 4:2:0 layout the rung's NVENC encode takes: p010le
    for a 10-bit rung, nv12 for an 8-bit one of an 8-bit source; in the
    decoder's own layout for a rung that comes down for the CPU's part
    (_down_on_the_cpu).

    `cuda_frames`: the rung's encoder takes them there, as they are (the
    one rung of a run that does, _cuda_fed): a source-size rung in the
    decoder's own layout is CUDA_GUARD alone, one in another layout (an
    8-bit HDR source's Main 10, say) `scale_cuda=format=<it>`. Else they
    come down (hwdownload) in the format the CPU path gives the encoder
    (8-bit: yuv420p, which swscale makes, with its dither from 10 bits). A
    tone-mapped rung comes down too, in the decoder's layout, at its own
    size, and is tone-mapped on the CPU from the planar format the software
    decoder would have given it (TONEMAP_CHAIN).

    Every chain here takes CUDA frames only (the guard, scale_cuda,
    hwdownload): a source the decoder handed on in system memory after all
    fails the run, and the CPU decodes it (run_encode)."""
    frames = CUDA_FRAME_FORMATS[src.bit_depth]
    if _down_on_the_cpu(rung, src):
        fmt = frames
    else:
        fmt = "p010le" if rung.ten_bit else "nv12"
    chain: list[str] = []
    if rung.scaled:
        *halves, last = _cuda_scale_steps(src.width, src.height, rung.width, rung.height)
        chain += [f"scale_cuda={w}:{h}:interp_algo={CUDA_SCALE_ALGO}" for w, h in halves]
        chain += [f"scale_cuda={last[0]}:{last[1]}:format={fmt}:interp_algo={CUDA_SCALE_ALGO}",
                  "setsar=1"]
    elif fmt != frames:
        chain.append(f"scale_cuda=format={fmt}")
    if rung.tonemap:
        chain += ["hwdownload", f"format={fmt}", f"format={PLANAR_FORMATS[fmt]}", TONEMAP_CHAIN]
    elif not cuda_frames:
        chain += ["hwdownload", f"format={fmt}", *([] if rung.ten_bit else ["format=yuv420p"])]
    return chain or [CUDA_GUARD]


def _cuda_fed(encoded: list[RungPlan], src: SourceInfo) -> str | None:
    """The id of the one encoded rung of a run whose encoder takes the
    decoder's CUDA frames as they are: the first whose frames need not come
    down to the CPU (_down_on_the_cpu), the largest; None when every rung's
    do. The other rungs are scaled on the GPU all the same and come down
    (hwdownload) in the format the CPU path gives their encoder, which
    takes them as it does there.

    NVENC_LEVEL_RACE is why one at most, and why a plan of two HEVC rungs
    is not decoded on the GPU at all (_plan_cuda_blocker)."""
    return next((r.id for r in encoded if not _down_on_the_cpu(r, src)), None)


# What the GPU path keeps away from (_cuda_fed, _plan_cuda_blocker), and
# what _nvenc_failure catches where it happens all the same: NVENC now and
# then sizes an HEVC encode's DPB one frame larger than its own, and raises
# its level to fit it (a 720p rung to 4.0, a 1080p one to 5.0, a 4K one to
# 6.0, where the CPU path's are 3.1, 4.0 and 5.0, which a decoder for 4.1 or
# 5.1 turns down), when another encode opens beside it: every time a second
# encode took CUDA frames from the same context, and with the second
# brought down to system memory still in 1 of 6 runs of two HEVC encodes,
# where the CPU path's two (each opens later, in a context of its own) never
# did in 9. One HEVC encode beside H.264 ones that take system memory frames
# did it in 17 of 20 runs whose PTX cache (CUDA_CACHE_PATH) was empty, with
# one CUDA device or two, and in none of 52 once the cache held scale_cuda's
# kernels, as the startup probe leaves it (_cuda_decode_works). Neither
# -dpb_size nor -level holds it: NVENC ignores the one and refuses to open
# with the other.
NVENC_LEVEL_RACE = "hevc_rungs"


def _plan_cuda_blocker(plan: Plan) -> str | None:
    """Why `plan` can't be decoded into CUDA frames: an encoded rung that a
    CPU encoder takes ("encoder=libx264"), more than one HEVC rung
    ("hevc_rungs=2", NVENC_LEVEL_RACE), or the source's reason
    (SourceInfo.cuda_decode_blocker); None when it can."""
    encoded = [r for r in plan.rungs if r.mode == "encode"]
    if not encoded:
        return "nothing to decode"
    for rung in encoded:
        if not rung.encoder.endswith("_nvenc"):
            return f"encoder={rung.encoder}"
    if (hevc := sum(r.codec == "hevc" for r in encoded)) > 1:
        return f"{NVENC_LEVEL_RACE}={hevc}"
    if (why := plan.source.cuda_decode_blocker) is not None:
        return why
    # A source in fields that carries no mark of it: its frames are made
    # progressive on the CPU (fields_chain). Whole frames that carry no mark
    # ("as_found") are only marked progressive (setfield), wherever they are.
    return {"deinterlaced": "interlaced", "inverse_telecine": "telecine",
            "field_matched": "field_matched", "marked": "interlaced",
            "fields_kept": "field_pictures"}.get(plan.made_progressive)


def cuda_decode_blocker(plan: Plan, settings: EncodeSettings) -> str | None:
    """Why `plan`'s source is decoded on the CPU, or None when NVDEC decodes
    it into CUDA frames (README "GPU decoding"): "cuda off" (DECODER=cpu, or
    a host whose startup probe found none: detect_decoder), "encoder=..."
    (a rung a CPU encoder takes), "hevc_rungs=2" (NVENC_LEVEL_RACE), or the
    source's reason ("codec=mpeg2video", "4:2:2", "12-bit", "interlaced",
    "dolby_vision_5", ...)."""
    if settings.decoder != "cuda":
        return "cuda off"
    return _plan_cuda_blocker(plan)


def cuda_frame_blocker(src: Path, plan: Plan, video_index: int | None) -> str | None:
    """Why the frames NVDEC hands on for `src` are not the source's own, or
    None when they are: its first frame, decoded into CUDA frames and
    brought down, must be as large as ffprobe says its picture is. A picture
    cropped at its top or its left (H.264's frame cropping, HEVC's
    conformance window) comes out of NVDEC uncropped there: libavutil crops
    a hardware frame at its right and bottom only, so the frame would be
    the picture shifted by the rows or columns it drops, with exit 0
    ("nvdec_frame=1920x1080" for a 1920x1064 picture). A decode that fails
    or hands on nothing ("nvdec_preflight_failed") leaves the source to the
    CPU as well. About 0.5 s, once per item that would decode on the GPU."""
    fmt = CUDA_FRAME_FORMATS.get(plan.source.bit_depth, "nv12")
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", *CUDA_DECODE_ARGS, "-i", str(src),
             "-map", f"0:{video_index}" if video_index is not None else "0:v:0",
             "-frames:v", "1", "-vf", f"hwdownload,format={fmt},format=gray",
             "-f", "image2pipe", "-c:v", "pgm", "-"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "nvdec_preflight_failed"
    storage.judge("GPU preflight", result.stderr, src)
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s", result.stdout or b"")
    if result.returncode != 0 or header is None:
        return "nvdec_preflight_failed"
    width, height = int(header.group(1)), int(header.group(2))
    if (width, height) != (plan.source.width, plan.source.height):
        return f"nvdec_frame={width}x{height}"
    return None


def fields_chain(plan: Plan) -> str | None:
    """The filters that make the plan's source progressive, ahead of
    everything else in the graph (DEINTERLACE_CHAIN, MARKED_CHAIN, FIELDMATCH_CHAIN,
    INVERSE_TELECINE_CHAIN or COUNTED_TELECINE_CHAIN, FIELDS_PROGRESSIVE_CHAIN), or None
    when it needs none: what is done to its pictures, as the package's record
    names it.
    The inverse telecine's graph carries the captions around decimate
    (fields_graph)."""
    done, order = plan.made_progressive, plan.fields.order
    if done == "deinterlaced":
        chain = DEINTERLACE_CHAIN.format(rate=plan.deinterlace_rate, order=order)
        if plan.deinterlace_rate == "field" and not captions_at_field_rate(plan):
            chain += "," + CAPTIONS_LEFT_OUT
        return chain
    if done == "marked":
        return MARKED_CHAIN.format(order=order)
    if done == "field_matched":
        return FIELDMATCH_CHAIN.format(order=order)
    if done == "inverse_telecine":
        if plan.by_count:
            return COUNTED_TELECINE_CHAIN.format(order=order)
        return INVERSE_TELECINE_CHAIN.format(order=order, **_grid(plan))
    if done == "as_found":
        return FIELDS_PROGRESSIVE_CHAIN
    return None


def lone_jump_chain(plan: Plan) -> str | None:
    """LONE_CLOCK_JUMP for a plan whose source is an MPEG stream, else None. A
    gap's two frames are a frame further apart than the gap is long."""
    if not plan.source.clock_jumps:
        return None
    return LONE_CLOCK_JUMP.format(jump=CLOCK_JUMP_SECONDS + 1 / (plan.source.fps or 25.0))


def _grid_rate(plan: Plan) -> Fraction:
    """The rate of the frames a decimated plan takes (ON_THE_GRID): five
    fourths of the film's."""
    return Fraction(plan.frame_rate) * 5 / 4


def _grid(plan: Plan) -> dict[str, Any]:
    """ON_THE_GRID's values for a decimated plan."""
    rate = _grid_rate(plan)
    return {"rate": f"{rate.numerator}/{rate.denominator}",
            "first": f"{plan.source.video_offset_s:.6f}", "slack": GRID_SLACK}


def film_frames_chain(plan: Plan) -> str:
    """What a decimated plan does to its frames ahead of decimate: the fields
    put back, then the frames on the grid of their rate (not where they are
    counted: Plan.by_count)."""
    matched = FIELDMATCH_CHAIN.format(order=plan.fields.order)
    if plan.by_count:
        return matched
    return matched + "," + ON_THE_GRID.format(**_grid(plan))


def grid_slots(times: list[float], plan: Plan) -> list[int]:
    """The slot ON_THE_GRID gives each frame of a decimated plan's source, of
    the times the frames were read at."""
    rate, first = float(_grid_rate(plan)), min(plan.source.video_offset_s, times[0])
    slots: list[int] = []
    for n, at in enumerate((t - first) * rate for t in times):
        next_one = n and abs(at - slots[-1] - 1) <= GRID_SLACK
        slots.append(slots[-1] + 1 if next_one else math.floor(at + 0.5))
    return slots


def off_the_grid(times: list[float], plan: Plan) -> str:
    """Why the frames of a decimated plan's source, read at these times, did
    not pass ON_THE_GRID as they are, "" where each did: a picture was held
    or dropped for its time, and the package is no proof of the original.
    Judged a little more strictly than the grid itself (GRID_PROOF_SLACK),
    for the times are read off a print. The first frame's slot is not
    judged: whether all of the picture was read is _not_read's."""
    if not times:
        return "the frames read have no times"
    rate, first = float(_grid_rate(plan)), min(plan.source.video_offset_s, times[0])
    head = math.floor((times[0] - first) * rate + 0.5)
    for n, t in enumerate(times):
        if abs((t - first) * rate - head - n) > GRID_PROOF_SLACK:
            return f"a gap or a jump in the picture's times at {t:.2f} s"
    return ""


def captions_at_field_rate(plan: Plan) -> bool:
    """Whether bwdif re-times closed captions onto both fields' frames of a
    deinterlace at the field rate (CAPTION_FIELD_RATES): the source's rate,
    as ffprobe gives its average and as ffmpeg's own (its stream rate), one
    the caption fifo knows doubled."""
    rates = set()
    for rate in (plan.source.frame_rate, plan.source.stream_rate or plan.source.frame_rate):
        try:
            rates.add(Fraction(rate))
        except (ValueError, ZeroDivisionError):
            return False
    return len(rates) == 1 and rates <= {Fraction(r) for r in CAPTION_FIELD_RATES}


def fields_graph(plan: Plan, inp: str, out: str) -> list[str]:
    """The filter chains that make `[inp]` the progressive `[out]` (fields_chain),
    closed captions carried pair for pair: the inverse telecine's through
    CARRY_CAPTIONS_GRAPH, every other chain's as one chain."""
    chain = fields_chain(plan)
    if chain is None:
        return [f"[{inp}]null[{out}]"]
    if plan.made_progressive != "inverse_telecine":
        return [f"[{inp}]{chain}[{out}]"]
    return [f"[{inp}]{film_frames_chain(plan)}[fitm]",
            *carry_captions("fitm", out, plan.frame_rate, start=plan.source.video_offset_s)]


def carry_captions(inp: str, out: str, rate: str, prefix: str = "cc",
                   start: float | None = 0.0) -> list[str]:
    """CARRY_CAPTIONS_GRAPH from `[inp]` (frames fieldmatch made) to `[out]`
    (decimated at `rate`), its labels begun with `prefix`: on a timeline from
    0 (both of its branches counted by frame), put back at the source's first
    picture, `start` seconds (SourceInfo.video_offset_s), to the microsecond,
    not rounded to the film's frames."""
    return CARRY_CAPTIONS_GRAPH.format(inp=inp, out=out, rate=rate, p=prefix,
                                       dup=DECIMATE_DUPTHRESH,
                                       start_us=round((start or 0.0) * 1_000_000)).split(";")


def _reshape_format(top: RungPlan) -> str:
    """The 10-bit format a reshaped source comes down from the Vulkan
    device in: NVENC's p010le when the top rung is a 10-bit NVENC encode,
    so it needs no conversion on the CPU, else planar yuv420p10le."""
    return "p010le" if top.ten_bit and top.encoder.endswith("_nvenc") else "yuv420p10le"


def _vulkan_device_arg(vulkan: VulkanDevice) -> str:
    """`-init_hw_device`'s value for the preflight's device: its index in
    ffmpeg's listing, or ffmpeg's default device."""
    return f"vulkan=vk:{vulkan.index}" if vulkan.index else "vulkan=vk"


def _keyframe_args(rung: RungPlan, plan: Plan) -> list[str]:
    """Keyframe placement, identical for every encoded rung of a plan.

    interval: IDR at the first frame at/after every multiple of
      segment_seconds (`expr:gte(t,n_forced*S)`). The GOP length equals
      the interval too, so an encoder whose GOP counter doesn't reset on
      a forced IDR (NVENC) still lands its own keyframes on the same
      frames. Result: every segment is exactly S seconds on every rung.

    source: a stream-copied rung keeps the source's keyframes, which we
      can't move. The encoded rungs therefore put an IDR on exactly the
      frames the source has keyframes on (`-force_key_frames source`)
      and on no others (scene-cut detection off, GOP ceiling raised), so
      the packager — which cuts at the first keyframe of each S-second
      window — cuts every rung at the same instants.
    """
    seg = plan.segment_seconds
    # The encoded frames' rate: the source's, or what making it progressive
    # makes of it (a field-rate deinterlace doubles it).
    fps = plan.fps
    if plan.keyframes == "source":
        gop = max(1, math.ceil(fps * SOURCE_ALIGNED_MAX_GOP_SECONDS))
        args = ["-forced-idr", "1", "-force_key_frames", "source", "-g", str(gop)]
        if rung.encoder.endswith("_nvenc"):
            args += ["-no-scenecut", "1"]
        elif rung.encoder == "libx264":
            args += ["-sc_threshold", "0"]
        return args
    gop = max(1, math.ceil(fps * seg))
    return [
        "-forced-idr", "1",
        "-force_key_frames", f"expr:gte(t,n_forced*{seg})",
        "-g", str(gop),
    ]


def _video_args(rung: RungPlan, plan: Plan, settings: EncodeSettings, *,
                cuda_frames: bool = False) -> list[str]:
    """The rung's encoder and its options. `cuda_frames`: the frames reach
    the encoder in GPU memory, in the layout the encode takes (the CUDA
    filters put them in it), so NVENC is named no -pix_fmt, which ffmpeg
    would meet with a conversion in system memory that CUDA frames can't
    go through."""
    maxrate = rung.maxrate_bps or 8_000_000
    rate = ["-maxrate", _rate(maxrate), "-bufsize", _rate(maxrate * 2)]
    enc = rung.encoder
    if enc == "hevc_nvenc":
        # The flag set the GPU path has always used; 10-bit for an HDR
        # source or one above 8 bits.
        args = [
            "-c:v", "hevc_nvenc",
            "-preset", settings.nvenc_preset,
            "-profile:v", "main10" if rung.ten_bit else "main",
            *([] if cuda_frames else ["-pix_fmt", "p010le" if rung.ten_bit else "yuv420p"]),
            "-rc:v", "vbr",
            "-cq", str(settings.nvenc_cq),
            *rate,
            "-b_ref_mode", "middle",
            # Spatial adaptive quantization. The hevc_nvenc AVOption is
            # spelled with a hyphen (`-spatial-aq`) in current ffmpeg
            # builds; the underscore form `-spatial_aq` is rejected as
            # "Unrecognized option" and aborts the whole encode
            # (returncode 8), so keep the hyphen.
            "-spatial-aq", "1",
            "-rc-lookahead", "20",
        ]
    elif enc == "h264_nvenc":
        args = [
            "-c:v", "h264_nvenc",
            "-preset", settings.nvenc_preset,
            "-profile:v", "high",
            *([] if cuda_frames else ["-pix_fmt", "yuv420p"]),
            "-rc:v", "vbr",
            "-cq", str(settings.nvenc_cq),
            *rate,
            "-b_ref_mode", "middle",
            "-spatial-aq", "1",
            "-rc-lookahead", "20",
        ]
    elif cuda_frames:
        raise TranscodeError(f"{enc} takes no CUDA frames")
    elif enc == "libx265":
        params = ["log-level=error"]
        if plan.keyframes == "source":
            params.append("scenecut=0")
        if rung.ten_bit and plan.source.hdr:
            # x265's HDR quantiser offsets: for PQ / HLG only. A 10-bit SDR
            # source is plain Main 10.
            params += ["hdr-opt=1", "repeat-headers=1"]
        args = [
            "-c:v", "libx265",
            "-preset", settings.x265_preset,
            "-crf", str(settings.x265_crf),
            *rate,
            "-profile:v", "main10" if rung.ten_bit else "main",
            "-pix_fmt", "yuv420p10le" if rung.ten_bit else "yuv420p",
            "-x265-params", ":".join(params),
        ]
    elif enc == "libx264":
        args = [
            "-c:v", "libx264",
            "-preset", settings.x264_preset,
            "-crf", str(settings.x264_crf),
            *rate,
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
        ]
    else:
        raise TranscodeError(f"no encoder args for {enc!r}")
    # Closed captions (EIA/CEA-608/708) that the source carries in its
    # video — A53 SEI or user data, which the decoder hands on with each
    # frame through every filter here — go into every encode. All four
    # encoders take -a53cc from ffmpeg 6.1 on; libx265 has it off by
    # default since 7.1, the others on, so it is named for each.
    args += ["-a53cc", "1"]
    if rung.tonemap:
        args += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    elif plan.source.dovi_reshape:
        # HDR10, named: what libplacebo renders, while the source's own
        # tags (full range, the rest unset) say nothing of it.
        args += ["-color_primaries", "bt2020", "-color_trc", "smpte2084",
                 "-colorspace", "bt2020nc", "-color_range", "tv"]
    return args + _keyframe_args(rung, plan)


@dataclass(frozen=True)
class EncodeOutput:
    rung: RungPlan
    partial: Path
    final: Path
    # Encoded from a Dolby Vision 5 source's reshaped picture: run_encode
    # checks it before it is handed off (_reshape_failure).
    reshaped: bool = False
    # Made from a Dolby Vision 7 source's base layer, copied or encoded:
    # run_encode checks it before it is handed off (_base_layer_failure).
    base_layer: bool = False


def build_encode_command(
    src: Path,
    inbox: Path,
    plan: Plan,
    settings: EncodeSettings,
    *,
    probe_subtitles: list[dict[str, Any]] | None,
    video_index: int | None = None,
    decoder: str = "cpu",
    verify_dir: Path | None = None,
    start_hidden: bool = False,
    left_out: Sequence[int] = (),
) -> tuple[list[str], list[EncodeOutput]]:
    """Build the single ffmpeg invocation for every rung the transcoder
    writes: the encoded rungs, and a copy it writes itself (strip_dovi).

    `verify_dir`: where a plan whose word would let an original in fields go
    (Plan.needs_verification) has its whole title read through in the same
    run (_verify_graph): idet on every frame as it is, after fieldmatch and
    out of the fields chain, for read_verification, each branch to a null
    output of its own.

    One encoded rung that needs no filter (the default: a source-size
    HEVC encode of an SDR source) maps the video directly — the same
    command the worker has always run, plus the keyframe flags. Anything
    else goes through one filter graph: `split` the decoded source into
    one branch per rung, scale / tone-map each branch.

    Why -map -0:v:m:attached_pic: many MKV rips carry the poster as a
    "video" stream with disposition attached_pic. Without the explicit
    exclude, ffmpeg interprets `-map 0:v` as "all video streams" and
    feeds the poster image into the encoder, which then fails with
    'Width or height not supported with this codec'.

    A Dolby Vision 5 source opens the preflight's Vulkan device and is
    reshaped to HDR10 once, ahead of everything else in the graph
    (DOVI_RESHAPE_CHAIN); its rungs are then those of an HDR10 source,
    their colour tags named (_video_args).

    decoder="cuda": the same encode, its source decoded by NVDEC into GPU
    memory (CUDA_DECODE_ARGS), every branch's filters the CUDA ones
    (_cuda_filters), always through the graph, and NVENC named no pixel
    format (the frames are in the one it takes). Everything else — the
    maps, the encoders and their rate control, the keyframes, the time
    base, the audio and subtitles — is the CPU command's. TranscodeError
    when the plan can't be decoded so (_plan_cuda_blocker).

    `left_out`: sound streams, by their index, that an encoded top rung does
    not carry (sound_over_before_start).

    A Dolby Vision 7 source's copy (RungPlan.strip_dovi) is its base layer:
    the source's video stream-copied through DOVI_STRIP_BSF, beside the
    encodes if there are any, no decoder involved.

    A source in fields (decision.Plan.made_progressive) is made progressive
    once, at the head of the graph, before the split and every rung's scale
    and format (fields_chain): deinterlaced, inverse telecined, or marked
    progressive where its frames are whole. Its frames are the CPU's
    (_plan_cuda_blocker), and every rung is encoded at Plan.frame_rate.
    """
    written = [r for r in plan.rungs if r.file is not None]
    if not written:
        raise TranscodeError("plan has no rung to write")
    encoded = [r for r in written if r.mode == "encode"]
    if decoder not in ("cuda", "cpu"):
        raise TranscodeError(f"no decoder {decoder!r}")
    cuda = decoder == "cuda"
    if cuda and (why := _plan_cuda_blocker(plan)) is not None:
        raise TranscodeError(f"NVDEC does not decode this source into CUDA frames: {why}")
    vin = f"0:{video_index}" if video_index is not None else "0:v:0"
    reshape = plan.source.dovi_reshape
    if reshape and not settings.vulkan.ok:
        raise TranscodeError(
            f"Dolby Vision profile {plan.source.dv_profile} needs a Vulkan device: "
            f"{settings.vulkan.error}"
        )

    gpu_fed = _cuda_fed(encoded, plan.source) if cuda else None

    def filters(rung: RungPlan) -> list[str]:
        if cuda:
            return _cuda_filters(rung, plan.source, cuda_frames=rung.id == gpu_fed)
        return _filters(rung)

    # A source in fields is made progressive first, on the CPU (fields_chain).
    progressive = fields_chain(plan) if encoded else None
    # An MPEG stream's frames first lose a jump's lone time.
    unjumped = lone_jump_chain(plan) if encoded else None
    fed = "vclock" if unjumped else vin
    verify = bool(encoded) and verify_dir is not None and plan.needs_verification
    need_graph = bool(encoded) and (cuda or reshape or progressive is not None or verify
                                    or unjumped is not None or len(encoded) > 1
                                    or any(_filters(r) != ["format=yuv420p"] for r in encoded))

    args = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel", "warning",
    ]
    if reshape:
        args += ["-init_hw_device", _vulkan_device_arg(settings.vulkan),
                 "-filter_hw_device", "vk"]
    if cuda:
        args += CUDA_DECODE_ARGS
    args += [
        # -fflags +genpts: regenerate timestamps for sources with
        # broken DTS sequences (a lot of old DVD rips). -avoid_negative_ts
        # make_zero: pin the first PTS at 0 so downstream packagers
        # don't see negative timestamps that they then refuse.
        "-fflags", "+genpts",
        "-avoid_negative_ts", "make_zero",
        "-i", str(src),
    ]
    pre: list[str] = []
    beside: list[str] = []
    if need_graph:
        reshaping = ([DOVI_RESHAPE_CHAIN.format(fmt=_reshape_format(encoded[0]))] if reshape
                     else [])
        head = [*([progressive] if progressive else []), *reshaping]
        graph_in = fed
        if plan.made_progressive == "inverse_telecine" and progressive:
            # Captions carried around decimate: chains of their own.
            pre = fields_graph(plan, fed, "fout")
            head, graph_in = reshaping, "fout"
        if verify:
            assert verify_dir is not None
            verify_dir.mkdir(parents=True, exist_ok=True)
            pre, beside = _verify_graph(plan, vin, verify_dir, progressive, cuda, fed=fed)
            head, graph_in = reshaping, "fout"
        if unjumped:
            pre = [f"[{vin}]{unjumped}[{fed}]", *pre]
        if len(encoded) > 1:
            branches = [f"[b{r.id}]" for r in encoded]
            chains = [*pre,
                      f"[{graph_in}]{','.join([*head, f'split={len(encoded)}'])}"
                      f"{''.join(branches)}"]
            for branch, rung in zip(branches, encoded, strict=True):
                chains.append(f"{branch}{','.join(filters(rung))}[o{rung.id}]")
        else:
            [rung] = encoded
            chain = filters(rung)
            if reshaping and chain == [f"format={_reshape_format(rung)}"]:
                chain = []  # the reshaping already ends in the rung's format
            chains = [*pre, f"[{graph_in}]{','.join([*head, *chain]) or 'null'}[o{rung.id}]"]
        args += ["-filter_complex", ";".join(chains)]
        for graph in beside:
            args += ["-filter_complex", graph]

    sub_maps, sub_codecs, _dropped = _subtitle_maps(probe_subtitles)
    # The read-through's branches, each to a null output.
    checks = _check_labels([*pre, *beside])
    outputs: list[EncodeOutput] = []
    for rung in written:
        assert rung.file is not None
        final = inbox / rung.file
        partial = final.with_name(final.name + ".partial")
        carries_tracks = rung.id == "v0"
        if rung.mode == "copy":
            # The base layer, as it is but for the two layers it drops; its
            # packets keep the source's timestamps, on the shared timeline.
            args += ["-map", vin]
            if carries_tracks:
                args += ["-map", "0:a?", *sub_maps]
            args += ["-c:v", "copy", "-bsf:v", DOVI_STRIP_BSF]
        else:
            args += ["-map", f"[o{rung.id}]" if need_graph else vin]
            if carries_tracks:
                args += ["-map", "0:a?", *sub_maps]
                for index in left_out:
                    args += ["-map", f"-0:{index}"]
                if not need_graph:
                    args += ["-map", "-0:d", "-map", "-0:v:m:attached_pic"]
            # One rung's encoder takes CUDA frames; the others' come down.
            args += _video_args(rung, plan, settings, cuda_frames=rung.id == gpu_fed)
            # Keep the decoder's timestamps exactly. The default encoder
            # time base is 1/framerate, which rounds ffmpeg's start-time
            # shift to a whole frame (e.g. an AAC-primed source starting at
            # -0.021 s: video lands at 0.042 instead of 0.021) — 21 ms off
            # the audio, and enough to move a keyframe across a segment
            # boundary relative to a stream-copied rung. Same encoder time
            # base on every rung.
            args += ["-enc_time_base:v", "demux"]
        if carries_tracks:
            # Audio + subs: stream-copy (MP4 text captions as SubRip).
            # The packager downstream re-encodes audio and extracts the
            # subtitles.
            args += ["-c:a", "copy", *sub_codecs]
            # Beside a copied picture, which keeps what is hidden (its
            # pictures are decoded by it), the sound keeps it too.
            if start_hidden and rung.mode == "encode":
                args += FROM_ITS_START
        else:
            args += ["-an", "-sn", "-dn"]
        if len(written) > 1:
            # Several encoders of different speed feed separate muxers;
            # give the slow ones headroom before the muxer queue trips.
            args += ["-max_muxing_queue_size", "4096"]
        # Force Matroska: we write to `.partial`, so ffmpeg can't infer
        # the format from the extension.
        args += ["-f", "matroska", str(partial)]
        outputs.append(EncodeOutput(rung=rung, partial=partial, final=final, reshaped=reshape,
                                    base_layer=plan.source.dovi_base_layer))
    for label in checks:
        args += ["-map", label, "-an", "-sn", "-dn", "-f", "null", "-"]
    return args, outputs


def _probe_video(path: Path) -> tuple[int, int, float | None]:
    """Width, height and start time of the first video stream (header
    read only)."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,start_time", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    storage.judge("output check", result.stderr, path, failed=result.returncode != 0)
    try:
        stream = json.loads(result.stdout or "{}").get("streams", [{}])[0]
        start = stream.get("start_time")
        return (
            int(stream.get("width") or 0),
            int(stream.get("height") or 0),
            float(start) if start not in (None, "N/A") else None,
        )
    except (ValueError, IndexError, TypeError):
        return 0, 0, None


def dovi_metadata_frames(path: Path, video_index: int | None,
                         frames: int = DOVI_CHECK_FRAMES) -> tuple[int, int]:
    """(frames decoded, those that carry Dolby Vision metadata) among the
    first `frames` of the source's video: the RPUs ffmpeg's HEVC decoder
    hands on with each frame, which libplacebo reshapes the picture with.
    A frame without one would be encoded as it is, in the wrong colours.
    Raises TranscodeError when ffprobe fails."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", str(video_index) if video_index is not None else "v:0",
            "-read_intervals", f"%+#{frames}", "-show_frames",
            "-show_entries", "frame=pts:frame_side_data=side_data_type", "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
    )
    try:
        decoded = json.loads(result.stdout or "{}").get("frames") or []
    except ValueError:
        decoded = []
    storage.judge("Dolby Vision metadata", result.stderr, path,
                  failed=result.returncode != 0 or len(decoded) < frames)
    if result.returncode != 0:
        raise TranscodeError(
            f"ffprobe (Dolby Vision metadata) exited {result.returncode}: "
            f"{(result.stderr or '').strip()[:500] or '(no stderr)'}"
        )
    with_rpu = sum(
        1 for f in decoded
        if any(sd.get("side_data_type") == DOVI_FRAME_METADATA
               for sd in f.get("side_data_list") or [] if isinstance(sd, dict))
    )
    return len(decoded), with_rpu


# How long one window of the fields' examination may take, seconds.
FIELDS_WINDOW_TIMEOUT = 300
# How much earlier a window that read too few frames is read once more, seconds:
# past the longest stretch between two keyframes a broadcast or a disc has.
FIELDS_SEEK_BACK_SECONDS = 10.0
# The middle of the picture idet reads (decision.FIELDS_CROP_X / _Y), its
# sides and offsets in multiples of 4: an offset of an odd line would make
# the top field the bottom one.
#
# `copy` after it, so idet gets frames of one line size. idet reads the frames
# before and after with the current one's (ffmpeg's vf_idet). crop keeps the
# line size of the buffer it cuts from, and fieldmatch passes some frames on
# and weaves others into new buffers: without the copy, idet after fieldmatch
# misread a quarter of a film's frames, and ffmpeg 7.1.5 (x86_64) crashed.
FIELDS_CROP = (f"crop=w=trunc(iw*{1 - 2 * FIELDS_CROP_X:g}/4)*4"
               f":h=trunc(ih*{1 - 2 * FIELDS_CROP_Y:g}/4)*4"
               f":x=trunc(iw*{FIELDS_CROP_X:g}/4)*4:y=trunc(ih*{FIELDS_CROP_Y:g}/4)*4,copy")
# The strips at both sides of that middle, side by side: a film shows there
# beside titles that roll over it in fields.
FIELDS_SIDES = (f"split=2[l][r];[l]crop=w=trunc(iw*{FIELDS_SIDE_X:g}/4)*4:h=ih:x=0:y=0[ls];"
                f"[r]crop=w=trunc(iw*{FIELDS_SIDE_X:g}/4)*4:h=ih"
                f":x=trunc(iw*{1 - FIELDS_SIDE_X:g}/4)*4:y=0[rs];[ls][rs]hstack")
# The strips over the picture's height (decision.FIELDS_STRIP_Y), its whole
# width, each read by itself and named by where it starts, in per cent: a
# ticker in fields takes a tenth of the picture's height or less, and under a
# film that moves the sum over the whole frame, or over the middle, does not
# show it.
_STRIP = f"trunc(ih*{FIELDS_STRIP_Y:g}/4)*4"
_LAST_STRIP = round(100 * (1 - FIELDS_STRIP_Y))
FIELDS_STRIPS = {
    **{f"strip{at:02d}": f"crop=w=iw:h={_STRIP}:x=0:y=trunc(ih*{at / 100:g}/4)*4,copy"
       for at in range(0, _LAST_STRIP, round(100 * FIELDS_STRIP_STEP))},
    f"strip{_LAST_STRIP}": f"crop=w=iw:h={_STRIP}:x=0:y=trunc(ih/4)*4-{_STRIP},copy"}
# Each frame beside the one before it, of that middle: the two as they are, and
# one of them moved by ROLL_LINES up or down, by the line each is cut from (of
# the frame, of the one before it). Whole lines of the picture's own size:
# nothing is made anew, so titles that roll by as many leave nothing (_rolled).
ROLL_CUTS = {"still": (0, 0), "up": (0, ROLL_LINES), "down": (ROLL_LINES, 0)}
# What psnr reads them in: any picture of brightness and colour as it is (2 lines
# are whole ones of 4:2:0's colour too), another (RGB, grey) made one. Not grey:
# ffmpeg stretches the brightness for it.
ROLL_FORMATS = "|".join(f"yuv{c}p{deep}" for deep in ("", "10le", "12le")
                        for c in ("420", "422", "444"))
# The mean square of what is between the two, as psnr reads it.
ROLL_KEY = "lavfi.psnr.mse.y"
_ROLL_SAID = re.compile(rf"^{re.escape(ROLL_KEY)}=(\d+(?:\.\d+)?)\s*$")
_IDET_KEY = re.compile(r"^lavfi\.idet\.(single|repeated)\.current_frame=(\w+)\s*$")


# idet is read three times, since it calls a frame TFF or BFF before it looks
# at the frame's own lines (ffmpeg's vf_idet). It sums how badly the frame's
# lines fit those of the frames before and after, one sum for each field
# order, and calls an order where one is 1.04 times the other. In a whole
# frame of a moving picture they differ by as much by chance: after
# fieldmatch, in one of five frames of a film. Only below that does it ask
# whether the frame's own lines fit each other better (by 1.5) than they fit
# its neighbours', which is what makes a frame whole. An idet that never calls
# an order (IDET_OWN_LINES) asks that of every frame, but only against its
# second sum: the smaller one of a frame called TFF, the larger one of a frame
# called BFF, where it is no proof (video bottom field first reads whole). So
# it is asked once more of the picture upside down, whose top field is the
# bottom one and whose sums change places. A frame called TFF or BFF is whole
# where its lines fit each other better than by the smaller of the two sums
# (whole_by_own_lines). Upside down, a picture's fields change places only
# where its height is a multiple of 4 (its chroma's then of 2).
#
# But a slow video coded at a low rate has fields so nearly alike that its
# frames' own lines pass for whole ones. What tells it is that idet calls the
# same order in frame after frame, for as long as a shot lasts, where chance
# falls both ways: so an order that holds for ORDER_RUN frames in a row stands
# (the made clips' whole and film frames: 4 at most; such a video's: 54 and
# more). After fieldmatch, or in an output, a slow film's chance holds longer
# (16): there it takes ORDER_RUN_MADE.
IDET_OWN_LINES = "idet=intl_thres=1000000"
IDET_SINGLE_KEY = "lavfi.idet.single.current_frame"
IDET_OWN_SUFFIX = ".own"
IDET_FLIPPED_SUFFIX = ".flipped"
ORDER_RUN = 10
ORDER_RUN_MADE = 30


def idet_reading(file: Path) -> str:
    """The filters that print idet's reading of every frame, a multiple of 4
    lines tall, to `file`, and beside it those of its own lines, as it is and
    upside down (IDET_OWN_LINES): what _idet_lines reads. A title's prints are
    long: of those two the single-frame verdicts alone."""
    own = f"{IDET_OWN_LINES},metadata=mode=print:key={IDET_SINGLE_KEY}:file={file}"
    return (f"idet,metadata=mode=print:file={file},{own}{IDET_OWN_SUFFIX},"
            f"vflip,{own}{IDET_FLIPPED_SUFFIX}")


def whole_by_own_lines(single: list[str], own: list[str], flipped: list[str],
                       order_run: int = ORDER_RUN) -> list[str]:
    """idet's verdicts (`single`) with every frame progressive that its own
    lines show whole (`own`, `flipped`: IDET_OWN_LINES), but where `order_run`
    such frames in a row are called the same order. As many frames as all
    three readings hold."""
    read = list(zip(single, own, flipped, strict=False))
    hidden = [s if {"tff": o, "bff": f}.get(s) == "progressive" else "" for s, o, f in read]
    said = [s for s, _, _ in read]
    for order, run in groupby(range(len(read)), key=hidden.__getitem__):
        frames = list(run)
        if order and len(frames) < order_run:
            said[frames[0]:frames[-1] + 1] = ["progressive"] * len(frames)
    return said


def _beside(path: Path) -> tuple[list[str], list[str]]:
    """The two readings of the frames' own lines beside the verdicts printed
    to `path`."""
    return (_idet_print(path.with_name(path.name + IDET_OWN_SUFFIX))[0],
            _idet_print(path.with_name(path.name + IDET_FLIPPED_SUFFIX))[0])


def _own_lines(single: list[str], path: Path, order_run: int = ORDER_RUN) -> list[str]:
    """whole_by_own_lines of the verdicts printed to `path` and the two
    readings beside it: one that is missing or short leaves them short, no
    verdict."""
    return whole_by_own_lines(single, *_beside(path), order_run)


def _source_lines(path: Path, frames: int | None = None
                  ) -> tuple[list[str], list[str], list[str]]:
    """_idet_lines of a source's frames as they are, and their single-frame
    verdicts by their own lines alone, however long an order holds
    (decision.FieldsWindow.own)."""
    single, repeated = _idet_print(path)
    single, beside = single[:frames], _beside(path)
    said = whole_by_own_lines(single, *beside)
    return said, repeated[:len(said)], whole_by_own_lines(single, *beside, len(single) + 1)


def _idet_lines(path: Path, order_run: int = ORDER_RUN,
                frames: int | None = None) -> tuple[list[str], list[str]]:
    """The single-frame and repeated-field verdicts of idet_reading, of its
    first `frames` frames (None: all of them). `order_run`: ORDER_RUN for a
    source's frames as they are, ORDER_RUN_MADE for those a filter made."""
    single, repeated = _idet_print(path)
    single = _own_lines(single[:frames], path, order_run)
    return single, repeated[:len(single)]


def _strips_graph(source: str, folder: Path, label: str) -> str:
    """The reading of the strips (FIELDS_STRIPS) of `source` (a stream's
    label, with any filters ahead of them), printed to VERIFY_FILES in
    `folder`; each ends in the output label `label`, which names it.

    One idet a strip, its first verdict as it is: chance does not call the
    same order long enough to make a strip one in fields
    (decision._strip_in_fields), and a slow film's titles in fields do, whose
    frames' own lines pass for whole ones."""
    return f"{source}split={len(FIELDS_STRIPS)}" + "".join(f"[s{k}]" for k in FIELDS_STRIPS) + (
        "".join(f";[s{k}]{crop},idet,"
                f"metadata=mode=print:key={IDET_SINGLE_KEY}:file={folder / VERIFY_FILES[k]}"
                f"{label.format(k)}" for k, crop in FIELDS_STRIPS.items()))


def _roll_graph(source: str, folder: Path, label: str) -> str:
    """What _rolled reads of `source` (as _strips_graph has it), the middle of
    the picture: each frame beside the one before it (ROLL_CUTS), at the depth
    it has (ROLL_FORMATS). The frames are numbered, those before by one more, so a
    pair is two that follow each other however the source spaces them."""
    n = len(ROLL_CUTS)
    return (f"{source}format={ROLL_FORMATS},settb=1/25,split=2[rnow][rwas];"
            f"[rnow]setpts=N,split={n}{''.join(f'[n{k}]' for k in ROLL_CUTS)};"
            f"[rwas]setpts=N+1,split={n}{''.join(f'[w{k}]' for k in ROLL_CUTS)}" + "".join(
                f";[n{k}]crop=iw:ih-{ROLL_LINES}:0:{now}[c{k}]"
                f";[w{k}]crop=iw:ih-{ROLL_LINES}:0:{was}[b{k}]"
                f";[c{k}][b{k}]psnr=shortest=1,"
                f"metadata=mode=print:key={ROLL_KEY}:file={folder / VERIFY_FILES[k]}"
                f"{label.format(k)}" for k, (now, was) in ROLL_CUTS.items()))


def _rolled(folder: Path) -> list[bool | None]:
    """Whether each frame is the one before it moved by ROLL_LINES
    (decision.ROLL_MAX_LEFT), from _roll_graph's prints; the first, which has
    none before it, is not. None for a frame that is the one before it shown
    again (25p in 50p, a pulldown's repeat): it says nothing of a move. Such a
    frame is as near to it, beside the frames around them, as a moved one is
    once moved; in a picture that stands still there is none."""
    def left(kind: str) -> list[float]:
        said = map(_ROLL_SAID.match, _print_lines(folder / VERIFY_FILES[kind]))
        return [float(m.group(1)) for m in said if m]

    stills, ups, downs = map(left, ROLL_CUTS)
    rolled: list[bool | None] = []
    for n, (still, up, down) in enumerate(zip(stills, ups, downs, strict=False)):
        if still < ROLL_MAX_LEFT * max(stills[max(n - 2, 0):n + 3]):
            rolled.append(None)
        else:
            rolled.append(min(up, down) < ROLL_MAX_LEFT * still)
    return [False, *rolled]


def _idet_print(path: Path) -> tuple[list[str], list[str]]:
    """The single-frame and repeated-field verdicts in a metadata print."""
    single: list[str] = []
    repeated: list[str] = []
    for line in _print_lines(path):
        if (m := _IDET_KEY.match(line.strip())) is None:
            continue
        # interned: one word for all of a long title's frames.
        if m.group(1) == "single" and m.group(2) in IDET_SINGLE:
            single.append(sys.intern(m.group(2)))
        elif m.group(1) == "repeated" and m.group(2) in IDET_REPEATED:
            repeated.append(sys.intern(m.group(2)))
    return single, repeated


def _print_lines(path: Path) -> Iterator[str]:
    """The lines of a print, one at a time (a long title's are hundreds of
    megabytes); those before an error, none for a file that is missing."""
    try:
        with path.open(errors="replace") as lines:
            yield from lines
    except OSError:
        return


def _idet_window(path: Path, vin: str, start: float | None,
                 frames: int = FIELDS_WINDOW_FRAMES) -> tuple[FieldsWindow, str | None]:
    """What idet says of `frames` frames of the video `vin` from `start`
    seconds (None: the file's start; read from the keyframe before it, as
    input seeking does), of the middle of the picture (FIELDS_CROP): as they
    are, after fieldmatch in either field order, and of the strips at its
    sides (FIELDS_SIDES); whether each is the one before it moved (_rolled);
    and what idet says of the strips over all of the picture
    (FIELDS_STRIPS), in one decode on the CPU. And why the read stopped
    short (None when ffmpeg exited 0 and read a frame). A run that timed out,
    could not start (no room for its prints) or exited non-zero is a failed
    window (FieldsWindow.failed), which fails the examination safe; one that
    exited 0 having read nothing (a window past the end) is blind.

    `frames` of each print and no more are taken: the filters are ahead of the
    output `-frames:v` stops, and have printed two more by then."""
    try:
        with tempfile.TemporaryDirectory(prefix="transcoder-fields-",
                                         ignore_cleanup_errors=True) as tmp:
            return _read_window(Path(tmp), path, vin, start, frames)
    except (OSError, subprocess.TimeoutExpired) as e:
        return FieldsWindow(failed=True), str(e)[:300]


def _read_window(tmp: Path, path: Path, vin: str, start: float | None,
                 frames: int) -> tuple[FieldsWindow, str | None]:
    """_idet_window, its prints in `tmp`."""
    kinds = ("raw", "tff", "bff", "side", *ROLL_CUTS, *FIELDS_STRIPS)
    files = {k: tmp / f"{k}.txt" for k in kinds}
    graph = (f"[{vin}]{FIELDS_CROP},split=5[raw][tff][bff][side][roll];"
             f"[raw]{idet_reading(files['raw'])}[oraw];"
             + "".join(f"[{o}]{FIELDMATCH_FILTER.format(order=o)},"
                       f"{idet_reading(files[o])}[o{o}];" for o in ("tff", "bff"))
             + f"[side]{FIELDS_SIDES},{idet_reading(files['side'])}[oside];"
             + _roll_graph("[roll]", tmp, "[o{}]"))
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    for g in (graph, _strips_graph(f"[{vin}]", tmp, "[o{}]")):
        args += ["-filter_complex", g]
    for kind in kinds:
        args += ["-map", f"[o{kind}]", "-frames:v", str(frames), "-f", "null", "-"]
    result = subprocess.run(args, capture_output=True, text=True, errors="replace",
                            timeout=FIELDS_WINDOW_TIMEOUT, stdin=subprocess.DEVNULL)
    storage.judge("fields examination", result.stderr, path)

    single, repeated, own = map(tuple, _source_lines(files["raw"], frames))
    side, _, side_own = map(tuple, _source_lines(files["side"], frames))
    why = None
    if result.returncode != 0:
        why = f"exit {result.returncode}: {(result.stderr or '').strip()[-300:]}"
    elif not single:
        why = "no frame read"
    return FieldsWindow(single, repeated,
                        {o: tuple(_idet_lines(files[o], ORDER_RUN_MADE, frames)[0])
                         for o in ("tff", "bff")},
                        failed=result.returncode != 0, side=side,
                        strips=tuple(tuple(_idet_print(files[k])[0][:frames])
                                     for k in FIELDS_STRIPS), own=own, side_own=side_own,
                        rolled=tuple(_rolled(tmp))), why


# HEVC coded as field pictures, as its parameter sets say it (the VUI's
# field_seq_flag), in trace_headers' words.
_FIELD_SEQ = re.compile(r"\sfield_seq_flag\s+[01]+\s+=\s+(\d)\b")
# An HEVC sequence parameter set, in trace_headers' words.
_HEVC_SPS = re.compile(r"\ssps_seq_parameter_set_id\s")
# How much of the stream the field-pictures check reads, seconds from its start
# (`-t` before `-i`): its parameter sets come first in the container's header
# (Matroska, MP4) or with its first keyframe (MPEG-TS). Bounded on the input,
# as `-frames:v 1` on the output is not: ffmpeg 7.1 traces nearly every packet
# of the file through it (millions of lines of a feature-length remux), 9.0
# stops after one.
FIELD_PICTURES_READ_SECONDS = 5
FIELD_PICTURES_TIMEOUT = 120


def hevc_field_pictures(path: Path, vin: str) -> bool | None:
    """Whether an HEVC stream is coded as field pictures, a picture a field:
    its sequence parameter set says field_seq_flag 1 (trace_headers over the
    first FIELD_PICTURES_READ_SECONDS of it, nothing decoded). ffmpeg decodes
    such a stream as frames half as tall at the field rate, and ffprobe marks
    it progressive. True where a sequence parameter set says 1, False where
    every one seen says 0; None when it cannot be told — the run failed or
    timed out, no sequence parameter set was seen, or one was seen without
    the VUI that carries the flag — which fails safe (examine_fields:
    "unknown"), never as False."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info",
             "-t", str(FIELD_PICTURES_READ_SECONDS), "-i", str(path), "-map", vin,
             "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"],
            capture_output=True, text=True, errors="replace", timeout=FIELD_PICTURES_TIMEOUT,
            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        storage.judge("field pictures", None, path, failed=True)
        log.warning("transcoder.fields.field_pictures_unknown", path=str(path), why=str(e)[:300])
        return None
    text = result.stderr or ""
    storage.judge("field pictures", text, path,
                  failed=result.returncode != 0 or not _HEVC_SPS.search(text))
    flags = _FIELD_SEQ.findall(text)
    if result.returncode != 0 or not _HEVC_SPS.search(text) or not flags:
        why = (f"exit {result.returncode}: {text.strip()[-300:]}" if result.returncode
               else "no sequence parameter set seen" if not _HEVC_SPS.search(text)
               else "no VUI: field_seq_flag not said")
        log.warning("transcoder.fields.field_pictures_unknown", path=str(path), why=why)
        return None
    return "1" in flags


# The files the whole-title verification's idet branches print to, in the
# directory a run names (build_encode_command's `verify_dir`, verify_copy).
VERIFY_FILES = {"raw": "raw.txt", "side": "side.txt", "matched": "matched.txt", "out": "out.txt",
                "kept": "kept.txt", "full": "full.txt", "mafd": "mafd.txt",
                **{k: f"{k}.txt" for k in (*ROLL_CUTS, *FIELDS_STRIPS)}}
# The whole frame, read through for what is found (decision.verify_title): the
# margins FIELDS_CROP leaves out, and which frames are black (blackframe), which
# hide nothing. It shows a small thing in fields only where little else moves:
# the strips are for that. A multiple of 4 lines of it, as every format in
# fields has (idet_reading).
FULL_FRAME_CHECK = "crop=w=iw:h=trunc(ih/4)*4:x=0:y=0,blackframe=amount=98:threshold=32"
# Each frame's mean difference from the one before it, for decimate's drops
# (decision._uncertain_cycles).
MAFD_CHECK = "scdet=threshold=100,metadata=mode=print:key=lavfi.scd.mafd:file={file}"
# decimate's twin in the read-through: mixed mode drops a frame only in a
# cycle that holds a near-duplicate of the frame before it (below its
# dupthresh), where the encode's decimate drops one in every cycle. As many
# frames out of it as out of the encode's chain: every frame decimate
# dropped was a near-duplicate. Each frame it puts out is printed once.
DECIMATE_TWIN = ("decimate=mixed=1:dupthresh={dup},metadata=mode=add:key=lavfi.vck.kept:value=1,"
                 "metadata=mode=print:key=lavfi.vck.kept:file={file}")
# What ffmpeg (at -loglevel warning) says of a picture the decoder could not
# read, or not whole, and of a file that ends before its end or holds bytes that
# are none of it: a read that wrote one of these is not complete. Matched
# without regard to case; a decoder's other complaints are not taken, for a
# sound video cut inside an open GOP has some too.
DECODE_ERRORS = ("error submitting packet to decoder", "decoding error", "error while decoding",
                 "corrupt decoded frame", "file ended prematurely", "partial file",
                 "invalid as first byte of an ebml number", "packet corrupt",
                 "error during demuxing", "error retrieving a packet from demuxer")
# The pictures of the source a read-through may read fewer frames than its
# packets hold: an open GOP's leading pictures, which a decoder may not give,
# and no others (_only_leading_missing: MPEG-2's decoder drops a destroyed
# picture without a word); as many as the deletion gate lets a decoder drop.
# And how long listing them may take (a read of the file, nothing decoded).
VERIFY_MAX_LEADING = 16
PACKETS_TIMEOUT = 1800
# The pictures follow each other, one a frame: a step this many frames long is
# a hole (a lost picture makes one of 2; a soft pulldown's are 1.5 at the most).
VERIFY_MAX_STEP = 1.75
# A field's packet, where H.264 codes each field as a picture of its own, comes
# half a frame after the one it belongs to: nearer than this it is no new one.
FIELD_STEP = 0.75
# How much earlier than its length says the picture may end, seconds, and one
# frame.
VERIFY_END_SLACK = 0.5
# How long a copy's read-through may stand still before it is killed.
VERIFY_COPY_STALL_SECONDS = 600
# What the folder of its prints must still take after it for them to be taken
# for whole, bytes.
PRINT_ROOM_BYTES = 1024 * 1024


def _check_labels(chains: list[str]) -> list[str]:
    """The output labels of the read-through among `chains`."""
    return [label for c in chains for label in re.findall(r"\[vck_\w+\]", c)]


def _source_readings(plan: Plan, vin: str, verify_dir: Path, whole: bool,
                     cuda: bool = False) -> list[str]:
    """The readings of the source's frames as they are decoded, for a
    -filter_complex each: idet runs on one thread, and so does a filter graph,
    but graphs run beside each other. In the encode's own graph they would be
    what a quick encoder waits for. "raw" is the middle of the picture
    (FIELDS_CROP); of `whole` frames the strips at its sides are read with it
    ("side": FIELDS_SIDES), the middle of each beside that of the one before
    it (_roll_graph), and all of the picture, "full" the frame in one
    (FULL_FRAME_CHECK) and the strips over its height (_strips_graph). Each
    ends in an output label [vck_<kind>].

    `cuda`: the frames are NVDEC's, in GPU memory. A copy of each comes down
    for idet, in the planar layout the CPU's decoders give."""
    down = ""
    if cuda:
        fmt = CUDA_FRAME_FORMATS[plan.source.bit_depth]
        down = f"hwdownload,format={fmt},format={PLANAR_FORMATS[fmt]},"

    def reading(kind: str) -> str:
        return f"{idet_reading(verify_dir / VERIFY_FILES[kind])}[vck_{kind}]"

    if not whole:
        return [f"[{vin}]{down}{FIELDS_CROP},{reading('raw')}"]
    return [f"[{vin}]{down}{FIELDS_CROP},split=2[mid][side];[mid]{reading('raw')};"
            f"[side]{FIELDS_SIDES},{reading('side')}",
            _roll_graph(f"[{vin}]{down}{FIELDS_CROP},", verify_dir, "[vck_{}]"),
            f"[{vin}]{down}{FULL_FRAME_CHECK},{reading('full')}",
            _strips_graph(f"[{vin}]{down}", verify_dir, "[vck_{}]")]


def _verify_graph(plan: Plan, vin: str, verify_dir: Path, chain: str | None,
                  cuda: bool = False, fed: str | None = None,
                  ) -> tuple[list[str], list[str]]:
    """What reads the whole title through during the encode: the chains of
    the encode's own filter graph, and the graphs beside it. idet reads every
    decoded frame as it is (raw, beside it: _source_readings), after
    fieldmatch where the chain begins with it (matched), and the frames the
    fields chain makes (out), the middle of the picture each (FIELDS_CROP),
    each to its file in verify_dir (VERIFY_FILES) and an output label
    [vck_<kind>], which the command maps to a null output (a nullsink inside
    the graph trips an assertion in ffmpeg 7.1's scheduler). The chains end in
    [fout], the frames the rungs are made from. Whole frames
    (Plan.says_whole) go to the rungs as they are read, so one reading serves
    for both (read_verification).

    `cuda`: the source's frames are NVDEC's, in GPU memory (whole frames
    only, _plan_cuda_blocker), and stay there for the rungs. `fed`: the label
    the encode's own chains take their frames from, where it is not `vin`
    (LONE_CLOCK_JUMP); the graphs beside them read `vin`, the decoded frames."""
    fed = fed or vin
    files = {k: verify_dir / v for k, v in VERIFY_FILES.items()}

    def check(label: str, kind: str) -> str:
        return f"[{label}]{FIELDS_CROP},{idet_reading(files[kind])}[vck_{kind}]"

    if plan.says_whole:
        # Found "progressive" rests on all of the picture.
        return ([f"[{fed}]{chain or 'null'}[fout]"],
                _source_readings(plan, vin, verify_dir, True, cuda))
    beside = _source_readings(plan, vin, verify_dir, False)
    if chain and chain.startswith("fieldmatch="):
        first, _, rest = chain.partition(",")
        chains = [f"[{fed}]{first},split=2[ffm][ffmc]", check("ffmc", "matched")]
        if plan.made_progressive == "inverse_telecine":
            # The rest of the field matching and the grid (film_frames_chain),
            # then decimate, its captions carried (fields_graph), and
            # decimate's twin in mixed mode on the same frames (DECIMATE_TWIN).
            matched_rest = film_frames_chain(plan).partition(",")[2]
            chains += [f"[ffm]{matched_rest},split=3[fitm][fdtw][fdmd]",
                       f"[fdtw]{DECIMATE_TWIN.format(file=files['kept'], dup=DECIMATE_DUPTHRESH)}"
                       "[vck_kept]",
                       f"[fdmd]{MAFD_CHECK.format(file=files['mafd'])}[vck_mafd]",
                       *carry_captions("fitm", "fprog", plan.frame_rate,
                                       start=plan.source.video_offset_s),
                       "[fprog]split=2[fout][fpost]"]
        else:
            chains.append(f"[ffm]{rest},split=2[fout][fpost]")
    else:
        chains = [f"[{fed}]{chain},split=2[fout][fpost]"]
    chains.append(check("fpost", "out"))
    return chains, beside


def _listed_lines(path: Path, entries: str, what: str) -> Iterator[tuple[str, dict[str, str]]]:
    """Each line ffprobe writes of the file at `path` for `entries`, as it
    comes (a film's packets are too many to hold): what it is of, and its
    values. The file is read, nothing decoded. After the last one the run,
    `what` its name, is judged (storage.judge); subprocess.TimeoutExpired where
    it was killed."""
    args = ["ffprobe", "-v", "error", "-show_entries", entries, "-of", "compact", str(path)]
    with tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=stderr, text=True,
                              errors="replace", stdin=subprocess.DEVNULL) as run:
            killer = threading.Timer(PACKETS_TIMEOUT, run.kill)
            killer.start()
            try:
                for line in run.stdout or ():
                    kind, *pairs = line.rstrip("\n").split("|")
                    yield kind, dict(p.split("=", 1) for p in pairs if "=" in p)
            finally:
                killer.cancel()
        stderr.seek(0)
        storage.judge(what, stderr.read(), path, failed=run.returncode != 0)
    if run.returncode < 0:
        raise subprocess.TimeoutExpired(args, PACKETS_TIMEOUT)


@dataclass(frozen=True)
class MadePackets:
    """An output's packets: how many its video has (`count`), when its pictures
    are `shown`, in order, and when each packet of each sound stream is."""
    count: int
    shown: tuple[float, ...] = ()
    sounds: tuple[Sequence[float], ...] = ()


def made_packets(path: Path) -> MadePackets | None:
    """The packets of an output's video and sound; None when they cannot be
    listed."""
    count, shown = 0, []
    heard: dict[int, array] = {}
    try:
        for kind, said in _listed_lines(path, "packet=codec_type,stream_index,pts_time",
                                        "output check"):
            if kind != "packet":
                continue
            at = _seconds(said.get("pts_time"))
            if said.get("codec_type") == "video":
                count += 1
                if at is not None:
                    shown.append(at)
            elif said.get("codec_type") == "audio":
                heard.setdefault(int(said["stream_index"]), array("f")).append(
                    math.nan if at is None else at)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return MadePackets(count, tuple(sorted(shown)), tuple(heard[i] for i in sorted(heard)))


@dataclass(frozen=True)
class SourcePackets:
    """The packets of the source's video, as they lie in the file: when each is
    shown, in seconds (its decoding time where any has no other; none at all
    where one has neither), and the time of the first keyframe. `start`: the
    file's own start; `early`: the packets that lie ahead of that keyframe,
    which no decoder makes a picture of. `sound_back`: the seconds a sound
    stream's clock is set back further than the picture's in steps ffmpeg
    corrects (steps_back). `sounds`: the sound streams' own packets; `laid`:
    the video's times on the timeline those are laid out on (sync.Sound)."""
    count: int
    times: tuple[float, ...] = ()
    keyframe: float | None = None
    start: float = 0.0
    early: int = 0
    sound_back: float = 0.0
    sounds: tuple[sync.Sound, ...] = ()
    laid: tuple[float, ...] = ()

    def pictures(self, step: float) -> list[float]:
        """When each picture is shown, in that order, `step` seconds a frame:
        of a picture coded as two fields, each a packet, the first."""
        return _a_step_apart(self.times, step)


def _a_step_apart(times: Sequence[float], step: float) -> list[float]:
    """`times` in order, without those nearer to the one before than FIELD_STEP
    of `step`."""
    shown: list[float] = []
    for at in sorted(times):
        if not shown or at - shown[-1] > FIELD_STEP * step:
            shown.append(at)
    return shown


def steps_back(times: list[float], most: float = math.inf) -> float:
    """The seconds a stream's clock, its packets' decoding times in the file's
    order, is set back in the steps ffmpeg corrects (TS_BACK_SECONDS), one of
    more than `most` left out."""
    steps = [b - a for a, b in pairwise(times)]
    forward = [s for s in steps if s > 0]
    usual = median(forward) if forward else 0.0
    return sum(usual - s for s in steps if s < -TS_BACK_SECONDS and usual - s <= most)


def source_packets(path: Path, video_index: int | None,
                   heard_from: float | None = None) -> SourcePackets | None:
    """The packets of the source's video and sound (ffprobe reads them all,
    nothing decoded), of one read; None when they cannot be listed.
    `heard_from`: sound shown before it is no part of the title, which the
    encode leaves out (hides_its_start)."""
    shown: list[float | None] = []
    decoded: list[float | None] = []
    parts: list[int] = []                  # how often the clock was set back before each
    clock: float | None = None             # the picture's, at this place of the file
    last: float | None = None              # its last decoding time
    first_key, start = None, 0.0
    heard: dict[int, sync.Sound] = {}
    try:
        for kind, said in _listed_lines(
                path, "packet=stream_index,codec_type,pts_time,dts_time,duration_time,flags"
                ":format=start_time", "read-through"):
            if kind == "format":
                start = _seconds(said.get("start_time")) or 0.0
            if kind != "packet":
                continue
            index, what = int(said["stream_index"]), said.get("codec_type")
            at, dts = _seconds(said.get("pts_time")), _seconds(said.get("dts_time"))
            if what == "audio" and not (heard_from is not None and at is not None
                                        and at < heard_from):
                heard.setdefault(index, sync.Sound()).add(
                    at if dts is None else dts, _seconds(said.get("duration_time")) or 0.0, clock)
            if what == "video" and video_index is None:
                video_index = index
            if what != "video" or index != video_index:
                continue
            if first_key is None and "K" in said.get("flags", ""):
                first_key = len(shown)
            part = parts[-1] if parts else 0
            if dts is not None:
                if last is not None and dts < last - TS_BACK_SECONDS:
                    part += 1
                    for sound in heard.values():
                        sound.picture_stepped(dts - last)
                clock = last = dts
            elif at is not None and last is None:
                # When a picture is shown is out of order, and tells no step.
                clock = at if clock is None else max(clock, at)
            shown.append(at)
            decoded.append(dts)
            parts.append(part)
    except subprocess.TimeoutExpired:
        return None
    except OSError as e:
        storage.raise_if_storage("read-through", e, reads=path)
        return None
    if not shown:
        return None
    times = next((t for t in (shown, decoded) if None not in t), [])
    # A step of more than TS_JUMP_SECONDS either way is corrected back by the
    # other stream's next packet: it moves nothing.
    back = 0.0
    sounds = tuple(heard[i] for i in sorted(heard))
    if sounds:
        further = max(steps_back([sync.clock_time(t) for t in s.at], TS_JUMP_SECONDS)
                      for s in sounds)
        back = max(0.0, further - steps_back([t for t in decoded if t is not None],
                                             TS_JUMP_SECONDS))
    return SourcePackets(len(shown), tuple(times), times[first_key]
                         if times and first_key is not None else None, start, first_key or 0,
                         back, sounds, tuple(p * sync.PART_SECONDS + t for p, t in
                                             zip(parts, times, strict=False)))


def sound_first(packets: Callable[[], SourcePackets | None],
                check: Callable[[list[EncodeOutput], str], str | None],
                ) -> Callable[[list[EncodeOutput], str], str | None]:
    """run_encode's `check` of a run that put a decimated MPEG stream's frames
    on the grid: PictureTimesMoved where the times it put them there by may not
    be the picture's, else `check`. ffmpeg keeps one correction for the input
    file, so a sound clock set back moves the picture's times along; where it
    is, or the packets cannot be listed, the frames are to be counted.
    `packets`: the source's, sound listed, once (source_packets)."""
    def asked(outputs: list[EncodeOutput], stderr: str) -> str | None:
        listed = packets()
        if listed is None:
            raise PictureTimesMoved("the source's packets could not be listed")
        if listed.sound_back > SOUND_BACK_SECONDS:
            raise PictureTimesMoved(f"the sound's clock is set back {listed.sound_back:.2f} s")
        return check(outputs, stderr)

    return asked


def _seconds(said: object) -> float | None:
    """A time ffprobe gave; None for none ("N/A", missing)."""
    try:
        at = float(str(said))
    except ValueError:
        return None
    return at if math.isfinite(at) else None


def decode_error(stderr: str | None) -> str:
    """The first of DECODE_ERRORS an ffmpeg run wrote, "" for none."""
    text = (stderr or "").lower()
    return next((e for e in DECODE_ERRORS if e in text), "")


def _only_leading_missing(pictures: list[float], keyframe: float | None,
                          first_read: float | None, read: int) -> bool:
    """Whether the pictures a read of the source's video is short of are none
    but an open GOP's leading ones: the first of the `read` frames, shown at
    `first_read`, is shown no later than the first keyframe, and every picture
    shown after it was read. False where the packets give no times. (A leading
    picture's own time is no help: a cut may give it the keyframe's.)"""
    if first_read is None or keyframe is None:
        return False
    rounding = 0.001
    after = sum(at > first_read + rounding for at in pictures)
    return first_read <= keyframe + rounding and after == read - 1


def _not_read(src: SourceInfo, packets: SourcePackets | None, read: int,
              first_read: float | None) -> tuple[str, bool]:
    """Why the `read` frames of the source, the first shown at `first_read`
    seconds of a run that starts the file at 0, are not all of its picture, ""
    where they are; and whether they are too few, or too many, to be judged.

    They are all of it where each picture of its packets was read but an open
    GOP's leading ones (_only_leading_missing; H.264 may code a picture as two
    fields, each a packet: SourcePackets.pictures), the pictures follow each
    other without a hole (VERIFY_MAX_STEP), and the last one ends where its
    length says it does (VERIFY_END_SLACK). A picture that comes at no fixed
    rate has holes by that; it is not called whole.

    A recording may begin inside a group of pictures: the packets ahead of its
    first keyframe, where they are more than VERIFY_MAX_LEADING, are counted
    apart. What was read is judged; it is not all of the picture."""
    if packets is None:
        return f"{read} frames read, its packets could not be listed", True
    early = packets.early if packets.early > VERIFY_MAX_LEADING else 0
    packets = replace(packets, count=packets.count - early, times=packets.times[early:])
    step = 1 / src.fps
    pictures = packets.pictures(step)
    held = packets.count
    if src.codec == "h264" and read < held and len(pictures) < held:
        held = len(pictures)
    else:
        pictures = sorted(packets.times)
    if not held - VERIFY_MAX_LEADING <= read <= held + early:
        return f"{read} of {held} packets read through", True
    if early:
        return f"{early} packets before its first keyframe", False
    first = None if first_read is None else first_read + packets.start
    if read < held and not _only_leading_missing(pictures, packets.keyframe, first, read):
        return f"{read} of {held} packets read through", False
    if pictures:
        longest, at = max(((b - a, a) for a, b in pairwise(pictures)), default=(0.0, 0.0))
        if longest > VERIFY_MAX_STEP * step:
            return (f"no picture for {longest:.2f} s at {at - packets.start:.2f} s", False)
        end = pictures[-1] + step - packets.start
    else:
        end = held * step
    length = src.video_duration_s or 0
    if end < length - VERIFY_END_SLACK - step:
        return f"the picture ends at {end:.2f} of {length:.2f} s", False
    return "", False


def _first_time(path: Path) -> float | None:
    """The time (seconds) of the first frame of a metadata print."""
    try:
        with path.open(errors="replace") as lines:
            found = re.search(r"\bpts_time:(\S+)", next(lines, ""))
        return float(found.group(1)) if found else None
    except (OSError, ValueError):
        return None


def frame_times(path: Path) -> list[float]:
    """When each frame of a metadata print is shown, seconds; [] where there
    is none."""
    times = []
    for line in _print_lines(path):
        if line.startswith("frame:") and (found := re.search(r"\bpts_time:(\S+)", line)):
            if (at := _seconds(found.group(1))) is not None:
                times.append(at)
    return times


def read_verification(plan: Plan, verify_dir: Path, top: Path | None,
                      source: Path | None = None, video_index: int | None = None,
                      failed: str = "", packets: SourcePackets | None = None,
                      heard_from: float | None = None) -> FieldsVerification:
    """The whole title's verdict from the files the encode's branches (or a
    copy's read-through) printed: verify_title on them, once they are known
    to cover the whole of it. `top` is the top rung's file (its video packets
    must be the frames idet read of the output), None for a copy (whose output
    is the source read through: raw). `source`: the source, all of whose
    picture the frames read must be (_not_read); without it, as many as its
    video's own duration holds. A file missing, or short of what it should
    cover, is no verdict (ok False, complete False): a print that failed to
    write is short, so it counts. `failed`: what the run said of a picture its
    decoder could not read whole (decode_error), "" for nothing: the word does
    not stand then, whatever the frames that were read say. `packets`: the
    source's, where they are listed already (sound_first). `heard_from`: as
    source_packets takes it."""
    said = dict(sample_done=plan.sample_done, sample_found=plan.sample_found)
    raw, repeated, own = _source_lines(verify_dir / VERIFY_FILES["raw"])
    if not raw:
        return FieldsVerification(ok=False, why="the title was not read through", complete=False,
                                  **said)
    matched = None
    if (verify_dir / VERIFY_FILES["matched"]).exists():
        matched = _idet_lines(verify_dir / VERIFY_FILES["matched"], ORDER_RUN_MADE)[0]
    # The frames that went into decimate: those read, and where the grid held
    # or dropped one for its time (ON_THE_GRID), what that made of them.
    into = len(raw)
    if source is not None:
        packets = packets or source_packets(source, video_index, heard_from)
        why, unjudged = _not_read(plan.source, packets, len(raw),
                                  _first_time(verify_dir / VERIFY_FILES["raw"]))
        if unjudged:
            return FieldsVerification(ok=False, frames=len(raw), complete=False, why=why, **said)
        failed = failed or why
        if plan.made_progressive == "inverse_telecine" and not plan.by_count:
            times = frame_times(verify_dir / VERIFY_FILES["raw"])
            if len(times) == len(raw):
                into = grid_slots(times, plan)[-1] + 1
            failed = failed or off_the_grid(times if len(times) == len(raw) else [], plan)
    else:
        # As many as the video's own duration holds (not the container's:
        # audio may run on past the picture).
        expected = round(plan.source.fps * (plan.source.video_duration_s or 0))
        if expected and abs(len(raw) - expected) > max(5, 0.01 * expected):
            return FieldsVerification(ok=False, frames=len(raw), complete=False,
                                      why=f"{len(raw)} of {expected} frames read through",
                                      **said)
    full = black = mafd = strips = None
    side: list[str] = []
    rolled: list[bool] = []
    if plan.says_whole:
        # Whole frames are said of all of the picture (_source_readings).
        full, black = _full_lines(verify_dir / VERIFY_FILES["full"])
        side = _source_lines(verify_dir / VERIFY_FILES["side"])[2]
        strips = [_idet_print(verify_dir / VERIFY_FILES[k])[0] for k in FIELDS_STRIPS]
        rolled = _rolled(verify_dir)
        for name, read in zip(("whole", "side", "roll", *FIELDS_STRIPS),
                              (full, side, rolled, *strips), strict=True):
            if len(read) != len(raw):
                return FieldsVerification(ok=False, frames=len(raw), complete=False,
                                          why=f"{len(read)} frames read of {len(raw)} ({name})",
                                          **said)
    kept = made = None
    ratio = 1.0
    if top is None:
        out = raw
    else:
        # Whole frames go to the rungs as they are read (_verify_graph).
        out = raw if plan.says_whole else _idet_lines(verify_dir / VERIFY_FILES["out"],
                                                      ORDER_RUN_MADE)[0]
        made = made_packets(top)
        if made is None or len(out) != made.count:
            return FieldsVerification(ok=False, frames=len(raw), complete=False,
                                      why=f"{len(out)} frames read of an output of "
                                          f"{made and made.count}", **said)
        # decimate keeps four of five, whatever the source's average rate
        # says (one with gaps in it has a lower one).
        ratio = (4 / 5 if plan.made_progressive == "inverse_telecine"
                 else plan.fps / (plan.source.fps or plan.fps))
        if abs(into * ratio - len(out)) > max(5, 0.01 * len(out)):
            return FieldsVerification(ok=False, frames=len(raw), complete=False,
                                      why=f"{len(raw)} source frames read for {len(out)} out",
                                      **said)
        if (verify_dir / VERIFY_FILES["kept"]).exists():
            kept = _count_printed(verify_dir / VERIFY_FILES["kept"])
        if (verify_dir / VERIFY_FILES["mafd"]).exists():
            mafd = _mafd_lines(verify_dir / VERIFY_FILES["mafd"])
    v = verify_title(plan, raw, repeated, matched, out, kept, full, black, mafd, strips or (), own,
                     side, rolled)
    if not failed:
        if v.ok and packets is not None and packets.sounds:
            # The pictures bear the word out; the sound must lie to them as it did.
            why = _sound_apart(plan.source, packets, len(raw), made, ratio)
            if why is not None:
                return replace(v, ok=False, why=why, remake=False)
        return v
    if v.ok:
        # What was read bears the word out: nothing to make again for it.
        v = replace(v, ok=False, why=f"not read whole: {failed}", remake=False)
    return replace(v, undecoded=True)


def _sound_apart(src: SourceInfo, packets: SourcePackets, read: int, made: MadePackets | None,
                 ratio: float) -> str | None:
    """Why the sound of a title whose `read` frames were all read does not lie
    to its picture as in the source (sync.apart), None where it does. `made`:
    the top rung's packets, None for a copy; `ratio`: its frames to one of the
    source's."""
    pictures = sorted(packets.laid)
    if src.codec == "h264" and read < len(pictures):
        pictures = _a_step_apart(pictures, 1 / src.fps)
    # What was not read is an open GOP's leading pictures.
    pictures = pictures[max(0, len(pictures) - read):]
    return sync.apart(packets.sounds, packets.start, closes=src.clock_jumps,
                      made=made and made.sounds, pictures=pictures,
                      shown=made.shown if made else (), rate=1 / ratio, frame=1 / src.fps)


def _frames_printed(path: Path) -> Iterator[dict[str, str]]:
    """Each frame's keys in a metadata print, in order."""
    frame: dict[str, str] | None = None
    for line in _print_lines(path):
        if line.startswith("frame:"):
            if frame is not None:
                yield frame
            frame = {}
        elif frame is not None and "=" in line:
            key, _, value = line.strip().partition("=")
            frame[key] = value
    if frame is not None:
        yield frame


def _full_lines(path: Path) -> tuple[list[str], list[bool]]:
    """The whole frame's idet verdicts and whether each frame is black
    (FULL_FRAME_CHECK)."""
    single, black = [], []
    for f in _frames_printed(path):
        single.append(sys.intern(f.get("lavfi.idet.single.current_frame", "undetermined")))
        black.append("lavfi.blackframe.pblack" in f)
    return _own_lines(single, path), black


def _mafd_lines(path: Path) -> list[float]:
    """Each frame's mean difference from the one before it (MAFD_CHECK); the
    first frame, which has none, infinite."""
    values = []
    for n, f in enumerate(_frames_printed(path)):
        try:
            values.append(float(f["lavfi.scd.mafd"]) if n else math.inf)
        except (KeyError, ValueError):
            values.append(math.inf)
    return values


def _count_printed(path: Path) -> int:
    """The frames a metadata print wrote one line for ("frame:N ...")."""
    return sum(1 for line in _print_lines(path) if line.startswith("frame:"))


def _takes_a_file(folder: Path) -> bool:
    """Whether `folder` still takes a file. A print that a full folder cut
    short says nothing of how far a read came."""
    try:
        with tempfile.TemporaryFile(dir=folder) as f:
            f.write(b"\0" * PRINT_ROOM_BYTES)
            f.flush()
    except OSError:
        return False
    return True


def verify_copy(path: Path, video_index: int | None, verify_dir: Path, plan: Plan,
                reached: Callable[[list[float], str], str | None] | None = None,
                ) -> FieldsVerification:
    """Read a copy's whole title through (its output is the source: every
    frame decoded on the CPU, idet on the middle of each) and give its
    verdict (read_verification). A read that fails or stands still is no
    verdict.

    A storage that failed the read raises storage.StorageFailed. `reached`:
    asked of the times of the frames read and what the run said, why the title
    was not read to its end (lengths.read_of): TranscodeError then, however
    the run ended."""
    vin = f"0:{video_index}" if video_index is not None else "0:v:0"
    verify_dir.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning", "-i", str(path)]
    graphs = _source_readings(plan, vin, verify_dir, True)
    for graph in graphs:
        args += ["-filter_complex", graph]
    for label in _check_labels(graphs):
        args += ["-map", label, "-f", "null", "-"]
    try:
        result, stalled = _run_watched(args, stall_seconds=VERIFY_COPY_STALL_SECONDS)
    except TranscodeError as e:
        return FieldsVerification(ok=False, why=str(e)[:300], complete=False,
                                  sample_done=plan.sample_done,
                                  sample_found=plan.sample_found)
    storage.judge("read-through", result.stderr, path,
                  failed=stalled or result.returncode != 0)
    if reached is not None and _takes_a_file(verify_dir):
        times = frame_times(verify_dir / VERIFY_FILES["raw"])
        if (why := reached(times, result.stderr or "")) is not None:
            raise TranscodeError(f"{why}; nothing handed off")
    if stalled or result.returncode != 0:
        why = "stood still" if stalled else f"exit {result.returncode}"
        return FieldsVerification(ok=False, why=f"the read-through {why}", complete=False,
                                  sample_done=plan.sample_done,
                                  sample_found=plan.sample_found)
    return read_verification(plan, verify_dir, None, path, video_index,
                             decode_error(result.stderr))


def examine_fields(path: Path, probe: dict[str, Any], mark: str | None = None) -> Fields:
    """What the source's pictures are as far as fields go (decision.FIELDS_*):
    for a source decision.SourceInfo.fields_examined names (up to 1088
    lines, no Dolby Vision; those too where they are marked as fields), idet
    over FIELDS_WINDOWS windows of FIELDS_WINDOW_FRAMES frames each, as they
    are and after fieldmatch, judged by decision.judge_fields; for any other,
    its mark alone (fields_by_mark). Where no format in fields exists for the
    picture (SourceInfo.may_be_in_fields), its mark proves nothing: pictures
    that do not show fields leave it as it is. HEVC coded as field pictures (hevc_field_pictures) is
    "field_pictures" where its pictures show no woven fields.
    `mark` is the source's field order where something other than the
    stream knows it better — a stored source record, for a copy of the
    source that lost the container's mark — and else the stream's own. A
    window that cannot be read, or reads short of what is there, fails the
    examination safe (judge_fields); one log line,
    transcoder.fields.window_failed, says why: 1,000 frames decoded on the
    CPU in all."""
    src = SourceInfo.from_probe(probe)
    mark = _either_mark(src.field_order, mark)
    index = probe.get("video_index")
    vin = f"0:{index}" if index is not None else "0:v:0"

    def untold(fields: Fields) -> Fields:
        if fields.found == "unknown" and not src.may_be_in_fields and not fields.order_seen:
            return replace(fields, order="tff", order_by="default")
        return fields

    failed = untold(replace(fields_by_mark(mark), found="unknown", by="failed"))
    if src.height <= 0 or src.width <= 0:
        # A probe that could not read the picture's size tells nothing.
        log.warning("transcoder.fields.unreadable", path=str(path))
        return failed
    pictures = hevc_field_pictures(path, vin) if src.codec in HEVC_CODEC_NAMES else False
    if pictures is None:
        # Not told whether its pictures are fields: fails safe, as an
        # examination that read nothing.
        return failed
    if pictures:
        # Field pictures, each a field of its own: copied (or encoded) as they
        # are, their record keeping the original, whatever idet would read in
        # frames half as tall.
        return replace(fields_by_mark(mark), found="field_pictures", by="bitstream")
    if not src.fields_examined(mark):
        return fields_by_mark(mark)
    seconds = (probe.get("duration_ms") or 0) / 1000
    if seconds <= 0:
        # No duration: no windows across the title, only its start.
        log.warning("transcoder.fields.no_duration", path=str(path))
        return failed
    # The video's own end, where its stream says it (a Matroska DURATION tag:
    # an audio track may run on past the picture): the windows lie across the
    # picture, and what a window must read is what is left of it.
    own = video_duration_ms(probe)
    video_seconds = own / 1000 if own else seconds
    windows: list[FieldsWindow] = []
    for share in FIELDS_WINDOWS:
        start = video_seconds * share
        # A window short of FIELDS_WINDOW_FRAMES before the end of the title
        # read less than it should: no verdict. Near the end, all but a tenth
        # of what is left (and two frames: where a seek lands differs by one
        # between ffmpeg versions).
        left = (video_seconds - start) * (src.fps or 25.0)
        want = (FIELDS_WINDOW_FRAMES if left > FIELDS_WINDOW_FRAMES + src.fps
                else min(left * 0.9, left - 2))
        window, why = _idet_window(path, vin, start)
        if why in (None, "no frame read") and len(window.single) < want:
            # A seek in a transport stream lands between two keyframes, and
            # the decoder gives nothing before the next one: once more, from
            # far enough ahead.
            earlier = start - FIELDS_SEEK_BACK_SECONDS
            window, why = _idet_window(path, vin, earlier if earlier > 0 else None)
        if why is None and len(window.single) < want:
            why = f"{len(window.single)} of {round(want)} frames read"
        if why is not None:
            # Any reason a window gives is a failure: no verdict on its part.
            window = replace(window, failed=True)
            log.warning("transcoder.fields.window_failed", path=str(path), start=start, why=why,
                        frames=len(window.single))
        windows.append(window)
    # A window that failed or came out short may be the storage's doing, which
    # a tool need not say: the file is read once, and a title the storage fails
    # is not judged.
    if any(w.failed for w in windows):
        storage.judge("fields examination", None, path, failed=True)
    return untold(judge_fields(mark, windows, src.frame_rate))


def _either_mark(stream: str, stored: str | None) -> str:
    """The field order a source is judged by: the stream's, or a stored
    source record's where it gives one; where either says fields, the one
    that does (the stored first)."""
    stream, stored = (stream or "").lower(), (stored or "").lower() if stored else None
    if stored is None:
        return stream
    for mark in (stored, stream):
        if mark in INTERLACED_FIELD_ORDERS:
            return mark
    return stored or stream


def _probe_colours(path: Path) -> tuple[dict[str, str | None], bool]:
    """The first video stream's colour tags (HDR10_TAGS' keys), and
    whether it carries a Dolby Vision configuration record."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            f"stream={','.join(HDR10_TAGS)}:stream_side_data=side_data_type",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    storage.judge("output check", result.stderr, path, failed=result.returncode != 0)
    try:
        stream = (json.loads(result.stdout or "{}").get("streams") or [{}])[0]
    except ValueError:
        stream = {}
    tags = {k: stream.get(k) for k in HDR10_TAGS}
    dovi = any("DOVI" in str(sd.get("side_data_type") or "")
               for sd in stream.get("side_data_list") or [] if isinstance(sd, dict))
    return tags, dovi


def max_level(codec: str, width: int, height: int, fps: float, maxrate_bps: int) -> int | None:
    """The lowest level the spec allows an encode of this coded size, frame
    rate and VBV maxrate with NVENC's DPB (NVENC_MAX_HEVC_DPB pictures,
    NVENC_MAX_H264_REFS reference frames), as ffprobe reports a level: HEVC's
    general_level_idc (5.0: 150), H.264's level_idc (4.0: 40); None when no
    level holds it. NVENC picks this level itself; the coded size is the
    picture's rounded up to 16 (1080 lines: 1088). HEVC's MaxBR counts
    x1000, as NVENC counts it (720p at 10.5 Mbit/s: 4.0), H.264 High's
    x1250, where NVENC counts more (it kept 720p at 3.1 up to 19 Mbit/s,
    past 17.5): this level is then at or above NVENC's, never below."""
    w, h = -(-width // 16) * 16, -(-height // 16) * 16
    if codec == "hevc":
        samples = w * h
        for idc, max_ps, max_sr, max_br in HEVC_LEVELS:
            if (samples <= max_ps and max(w, h) <= math.isqrt(8 * max_ps)
                    and samples * fps <= max_sr and maxrate_bps <= max_br * 1000):
                return idc
        return None
    mbs = (w // 16) * (h // 16)
    for idc, max_mbps, max_fs, max_dpb_mbs, max_br in H264_LEVELS:
        if (mbs <= max_fs and max(w, h) // 16 <= math.isqrt(8 * max_fs)
                and mbs * fps <= max_mbps and maxrate_bps <= max_br * 1250
                and min(max_dpb_mbs // mbs, 16) >= NVENC_MAX_H264_REFS):
            return idc
    return None


def _rate_of(raw: object) -> float:
    """An ffprobe frame rate ("24000/1001", "0/0") as a number; 0 unknown."""
    try:
        return float(Fraction(str(raw)))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _stream_facts(path: Path) -> dict[str, Any]:
    """What _nvenc_failure checks of an output's video stream: its codec,
    profile, level, size and frame rates as ffprobe reports them, and, from
    its parameter sets (trace_headers on its first packet), an HEVC
    stream's DPB (sps_max_dec_pic_buffering_minus1 + 1, the largest of its
    sub-layers') or an H.264 stream's reference frames (max_num_ref_frames;
    ffprobe's `refs` says 1 whatever they are), and the frame rate its VUI's
    timing names (vui_frame_rate: the one NVENC was given, which the
    timestamps of a variable frame rate need not show). A value it cannot
    read is left out."""
    facts: dict[str, Any] = {}
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,profile,level,width,height,refs,r_frame_rate,avg_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    storage.judge("output check", result.stderr, path, failed=result.returncode != 0)
    try:
        facts.update((json.loads(result.stdout or "{}").get("streams") or [{}])[0])
    except ValueError:
        pass
    facts.pop("refs", None)
    if facts.get("codec_name") in ("hevc", "h264"):
        trace = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-i", str(path),
             "-map", "0:v:0", "-frames:v", "1", "-c", "copy", "-bsf:v", "trace_headers",
             "-f", "null", "-"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        storage.judge("output check", trace.stderr, path, failed=trace.returncode != 0)
        text = trace.stderr or ""

        def field(name: str) -> int:
            found = re.search(rf"\s{name}\s+[01]+\s+=\s+(\d+)", text)
            return int(found.group(1)) if found else 0

        if facts["codec_name"] == "hevc":
            dpb = [int(v) for v in re.findall(
                r"sps_max_dec_pic_buffering_minus1\[\d+\]\s+[01]+\s+=\s+(\d+)", text)]
            if dpb:
                facts["dpb"] = max(dpb) + 1
            tick, scale = field("vui_num_units_in_tick"), field("vui_time_scale")
        else:
            if refs := re.findall(r"\smax_num_ref_frames\s+[01]+\s+=\s+(\d+)", text):
                facts["refs"] = max(int(v) for v in refs)
            # H.264's time_scale counts fields: two ticks a frame.
            tick, scale = 2 * field("num_units_in_tick"), field("time_scale")
        if tick and scale:
            facts["vui_frame_rate"] = str(Fraction(scale, tick))
    return facts


def _nvenc_failure(outputs: list[EncodeOutput], *, gpu: bool, log_label: str = "",
                   unread: list[str] | None = None) -> str | None:
    """Why an NVENC output must not be handed off, or None: its profile is
    not the one the encode was asked for, its DPB is larger than NVENC's own
    (NVENC_MAX_HEVC_DPB, NVENC_MAX_H264_REFS), or its level is above the
    lowest that holds its coded size, frame rate and maxrate (max_level),
    as NVENC_LEVEL_RACE makes them. On the GPU (`gpu`) also when its size is
    not its rung's (cuda_frame_blocker's crops), or its DPB (an H.264
    stream's reference frames) could not be read: trace_headers no longer
    says it in the words _stream_facts reads (another ffmpeg), and the run
    is made again on the CPU. Elsewhere such a DPB is logged loudly
    (transcoder.encode.nvenc_unread, an error), its rung's id added to
    `unread`, and the rest checked. Outputs of other encoders are not read;
    a profile or a level ffprobe gives no answer for proves nothing."""
    for out in outputs:
        rung = out.rung
        if not rung.encoder.endswith("_nvenc"):
            continue
        facts = _stream_facts(out.partial)
        size = (facts.get("width"), facts.get("height"))
        if gpu and None not in size and size != (rung.width, rung.height):
            return f"{rung.id} came out {size[0]}x{size[1]}, not {rung.width}x{rung.height}"
        want = ("Main 10" if rung.ten_bit else "Main") if rung.codec == "hevc" else "High"
        if facts.get("profile") and facts["profile"] != want:
            return f"{rung.id} came out {facts['profile']}, not {want}"
        dpb, most = ((facts.get("dpb"), NVENC_MAX_HEVC_DPB) if rung.codec == "hevc"
                     else (facts.get("refs"), NVENC_MAX_H264_REFS))
        if not isinstance(dpb, int):
            what = "DPB" if rung.codec == "hevc" else "reference frames"
            if gpu:
                return f"{rung.id}'s {what} could not be read"
            log.error("transcoder.encode.nvenc_unread", label=log_label, rung=rung.id, what=what,
                      then="handed off with its DPB unchecked")
            if unread is not None:
                unread.append(rung.id)
        elif dpb > most:
            return f"{rung.id} came out with a DPB of {dpb}, NVENC's own is at most {most}"
        fps = max(_rate_of(facts.get(rate))
                  for rate in ("r_frame_rate", "avg_frame_rate", "vui_frame_rate"))
        level = facts.get("level")
        if isinstance(level, int) and level > 0 and fps and None not in size:
            top = max_level(rung.codec, int(size[0]), int(size[1]), fps,
                            rung.maxrate_bps or 8_000_000)
            if top is not None and level > top:
                return f"{rung.id} came out at level {level}, above {top}"
    return None


def unkillable() -> str | None:
    """Why the pod is unhealthy, or None: an ffmpeg run had not died
    KILL_WAIT_SECONDS after its kill (_run_watched), and holds what it held
    (the GPU, the memory) until the pod is restarted."""
    return _UNKILLED[0] if _UNKILLED else None


def _run_watched(args: list[str], stall_seconds: float = STALL_SECONDS,
                 period: float = PROGRESS_SECONDS,
                 kill_wait: float = KILL_WAIT_SECONDS) -> tuple[subprocess.CompletedProcess, bool]:
    """Run an ffmpeg command with its progress on its stdout (-progress),
    and kill it when the progress stands still for `stall_seconds` (no frame
    encoded, no byte written, no time encoded; the same block every period
    is no progress): a call into NVDEC, NVENC or CUDA that never returns
    would hold the worker forever. (The result, its stderr captured as
    subprocess.run's; whether it was killed.) Raises TranscodeError when it
    has not died `kill_wait` seconds after its kill, and the pod is
    unhealthy from then on (unkillable)."""
    cmd = [args[0], "-progress", "pipe:1", "-stats_period", str(period), *args[1:]]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, text=True, errors="replace")
    last = [time.monotonic()]
    seen: dict[str, str] = {}
    stderr: list[str] = []

    def progress() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            key, _, value = line.strip().partition("=")
            if key in ("frame", "total_size", "out_time_us") and seen.get(key) != value:
                seen[key] = value
                last[0] = time.monotonic()

    readers = [threading.Thread(target=progress, daemon=True),
               threading.Thread(target=lambda: stderr.append(proc.stderr.read()),  # type: ignore[union-attr]
                                daemon=True)]
    for reader in readers:
        reader.start()
    stalled = False
    while True:
        try:
            proc.wait(timeout=min(1.0, stall_seconds))
            break
        except subprocess.TimeoutExpired:
            if time.monotonic() - last[0] > stall_seconds:
                stalled = True
                proc.kill()
                try:
                    proc.wait(timeout=kill_wait)
                except subprocess.TimeoutExpired:
                    why = (f"ffmpeg (pid {proc.pid}) stood still for {stall_seconds:g} s and had "
                           f"not died {kill_wait:g} s after its kill")
                    _UNKILLED.append(why)
                    log.error("transcoder.encode.unkillable", pid=proc.pid, why=why,
                              then="the pod reports unhealthy")
                    raise TranscodeError(f"{why}; the pod reports unhealthy") from None
                break
    for reader in readers:
        reader.join(timeout=10)
    return subprocess.CompletedProcess(cmd, proc.returncode, "", "".join(stderr)), stalled


def _watched(args: list[str],
             outputs: list[EncodeOutput]) -> tuple[subprocess.CompletedProcess, bool]:
    """_run_watched, the partials removed when it raises (an ffmpeg that
    would not die)."""
    try:
        return _run_watched(args)
    except TranscodeError:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise


def _judge_run(result: subprocess.CompletedProcess, stalled: bool,
               outputs: list[EncodeOutput], source: Path | None) -> None:
    """Raise storage.StorageFailed, the partials removed, where the storage
    failed this run of the file at `source`: it says so, whatever its exit
    code, or it failed or stood still and the file cannot be read."""
    if source is None:
        return
    try:
        storage.judge("encode", result.stderr, source,
                      failed=stalled or result.returncode != 0,
                      writes=outputs[0].partial.parent if outputs else None)
    except storage.StorageFailed:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise


def _checked(check: Callable[[list[EncodeOutput], str], str | None],
             outputs: list[EncodeOutput], stderr: str) -> str | None:
    """run_encode's `check` of a finished run, the partials removed where it
    raises."""
    try:
        return check(outputs, stderr or "")
    except Exception:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise


def _gpu_failure(result: subprocess.CompletedProcess, stalled: bool,
                 outputs: list[EncodeOutput]) -> str | None:
    """Why a GPU run must be made again on the CPU, or None: it stood still
    (_run_watched), it failed, it wrote a decoder error (GPU_DECODE_ERRORS:
    a frame not decoded), or an output is not what NVENC makes of system
    memory frames, or not its rung's size (_nvenc_failure)."""
    if stalled:
        return f"no progress for {STALL_SECONDS} s"
    if result.returncode != 0:
        return f"exit {result.returncode}"
    text = (result.stderr or "").lower()
    if (error := next((e for e in GPU_DECODE_ERRORS if e in text), None)) is not None:
        return f"decoder error ({error})"
    return _nvenc_failure(outputs, gpu=True)


def _tag_failure(out: EncodeOutput) -> str | None:
    """Why an output of a Dolby Vision source is not what it is meant to be,
    or None: it is not tagged HDR10 (BT.709 for a tone-mapped H.264 rung),
    or it claims to be Dolby Vision (a configuration record)."""
    tags, dovi = _probe_colours(out.partial)
    want = SDR_TAGS if out.rung.tonemap else HDR10_TAGS
    if tags != want or dovi:
        got = "/".join(str(tags[k]) for k in HDR10_TAGS) + (" with a DOVI record" if dovi
                                                             else "")
        return f"{out.rung.id} came out as {got}, not {'/'.join(want.values())}"
    return None


def _reshape_failure(result_stderr: str, outputs: list[EncodeOutput]) -> str | None:
    """Why a finished encode of a Dolby Vision 5 source must not be handed
    off, or None: the decoder could not read an RPU (those frames were
    not reshaped), or an output is not tagged as what it is meant to be —
    HDR10, or BT.709 for a tone-mapped H.264 rung — or claims to be Dolby
    Vision."""
    if DOVI_RPU_ERROR in (result_stderr or ""):
        # ffmpeg logs a repeated message once, so the log does not count
        # the frames.
        return (f"the decoder could not read the Dolby Vision RPU of some frames "
                f"({DOVI_RPU_ERROR!r}): those would play in the wrong colours")
    for out in outputs:
        if (why := _tag_failure(out)) is not None:
            return why
    return None


def _dovi_nal_types(path: Path, frames: int = DOVI_CHECK_FRAMES) -> list[int]:
    """The Dolby Vision NAL unit types (DOVI_EL_RPU_NAL_TYPES) among the first
    `frames` packets of an HEVC output, as ffmpeg writes them out of it in
    Annex B; [] for none, or when it could not be read (the tags say the
    rest)."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
             "-frames:v", str(frames), "-c", "copy", "-bsf:v", "hevc_mp4toannexb",
             "-f", "hevc", "-"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    storage.judge("output check", result.stderr, path, failed=result.returncode != 0)
    units = (result.stdout or b"").split(b"\0\0\1")[1:]
    return sorted({unit[0] >> 1 & 0x3F for unit in units if unit} & set(DOVI_EL_RPU_NAL_TYPES))


def _base_layer_failure(outputs: list[EncodeOutput]) -> str | None:
    """Why the outputs of a Dolby Vision 7 source, its base layer copied or
    encoded, must not be handed off, or None: one is not tagged what it is
    meant to be or claims Dolby Vision (_tag_failure), or an HEVC one's
    first frames still carry the enhancement layer's or the RPU's NAL
    units."""
    for out in outputs:
        if (why := _tag_failure(out)) is not None:
            return why
        if out.rung.codec == "hevc" and (left := _dovi_nal_types(out.partial)):
            return (f"{out.rung.id} still carries NAL units of type "
                    f"{' and '.join(map(str, left))}")
    return None


@dataclass(frozen=True)
class RungResult:
    rung: RungPlan
    path: Path
    size_bytes: int
    width: int
    height: int
    # First video timestamp in the output file — on the shared timeline
    # (source timestamp + the input start-time shift) for every rung.
    video_start: float | None = None
    # Where the source was decoded for it: "cuda", "cpu", or "none" for a
    # run of copies alone (run_encode).
    decoder: str = "cpu"
    # What that run said of a picture it could not decode whole (decode_error),
    # "" for nothing.
    decode_error: str = ""


def run_encode(
    args: list[str],
    outputs: list[EncodeOutput],
    *,
    log_label: str,
    cpu_fallback: list[str] | None = None,
    source: Path | None = None,
    check: Callable[[list[EncodeOutput], str], str | None] | None = None,
) -> tuple[list[RungResult], float]:
    """Run the encode. Every output lands as `.partial` first; on
    success the lower rungs are renamed into place before v0
    (`prepared.mkv`), whose existence an older packager treats as
    "handoff complete". Raises TranscodeError on failure (partials
    removed); the caller logs + reports.

    `cpu_fallback`: `args` decode the source on the GPU (decoder="cuda"),
    and this is the same encode decoding it on the CPU. The GPU run is
    watched (_run_watched), and when it stands still, fails, writes a
    decoder error, or makes an output that is not what NVENC makes of
    system memory frames or not its rung's size (_gpu_failure), whatever
    its exit code, it is logged (`transcoder.encode.cuda_failed`, with why
    and ffmpeg's last words), its partials removed, and the CPU run made in
    its place, so that no item fails for the GPU's decoding: only the CPU
    run's failure fails it. Each result names the run it came from
    (RungResult.decoder).

    Every run is watched (_run_watched): a run on the CPU's decode that
    stands still is killed and fails, nothing renamed into place; one that
    will not die fails and leaves the pod unhealthy (unkillable). Every
    NVENC output of a run on the CPU's decode is checked as a GPU run's
    are, but for its size and a DPB it cannot read, which it logs
    (_nvenc_failure): one whose profile, DPB or level is not NVENC's own
    fails the run, nothing renamed into place.

    Outputs of a Dolby Vision 5 source (`reshaped`): a run that exits 0
    still fails, nothing renamed into place, when the decoder could not
    read an RPU or an output is not tagged as it must be
    (_reshape_failure). So do those of a Dolby Vision 7 source
    (`base_layer`) when one is not tagged as it must be, claims Dolby
    Vision, or still carries an enhancement layer or an RPU in its first
    frames (_base_layer_failure).

    `source`: the file `args` read. What each run said is judged for a storage
    that failed it (_judge_run), whatever its exit code: StorageFailed then,
    and no run is made in its place. `check`: asked of the finished outputs and
    what the run said, why they must not be handed over (lengths.check_of); a
    GPU run it refuses is made again on the CPU."""
    for out in outputs:
        out.final.parent.mkdir(parents=True, exist_ok=True)
        # Clean up a stale partial from a previous crash. We never resume
        # a partial encode — the encoder state is gone with the process.
        out.partial.unlink(missing_ok=True)

    encoders = ",".join(sorted({o.rung.encoder for o in outputs}))
    decodes = any(out.rung.mode == "encode" for out in outputs)
    decoder = "cuda" if cpu_fallback is not None else ("cpu" if decodes else "none")
    log.info(
        "transcoder.encode.start",
        label=log_label,
        encoders=encoders,
        decoder=decoder,
        rungs=[f"{o.rung.id}:{o.rung.encoder}:{o.rung.width}x{o.rung.height}" for o in outputs],
    )
    t0 = time.monotonic()
    result, stalled = _watched(args, outputs)
    _judge_run(result, stalled, outputs, source)
    if cpu_fallback is not None:
        why = _gpu_failure(result, stalled, outputs)
        if why is None and check is not None:
            try:
                why = _checked(check, outputs, result.stderr)
            except storage.StorageFailed as e:
                # The file reads whole: it may be the GPU's decoding that
                # stopped short, which the CPU's run tells.
                if not e.moment:
                    raise
                why = e.reason
        if why is not None:
            for out in outputs:
                out.partial.unlink(missing_ok=True)
            log.warning(
                "transcoder.encode.cuda_failed",
                label=log_label,
                why=why,
                exit_code=result.returncode,
                after_s=round(time.monotonic() - t0, 1),
                error=(result.stderr or "").strip()[-600:] or None,
                then="decoding on the CPU",
            )
            decoder = "cpu"
            result, stalled = _watched(cpu_fallback, outputs)
            _judge_run(result, stalled, outputs, source)
    elapsed = round(time.monotonic() - t0, 1)
    if stalled:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise TranscodeError(
            f"{encoders} made no progress for {STALL_SECONDS} s and was killed after "
            f"{elapsed}s: {(result.stderr or '').strip()[-1500:] or '(no stderr)'}"
        )
    if result.returncode != 0:
        # Drop the partials so a retry isn't tempted to pick them up.
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise TranscodeError(
            f"{encoders} exited {result.returncode} after {elapsed}s: "
            f"{(result.stderr or '').strip()[-1500:] or '(no stderr)'}"
        )
    if decoder != "cuda" and (why := _nvenc_failure(outputs, gpu=False,
                                                    log_label=log_label)) is not None:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise TranscodeError(f"NVENC: {why}; nothing handed off")
    reshaped = any(out.reshaped for out in outputs)
    if reshaped and (why := _reshape_failure(result.stderr, outputs)) is not None:
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise TranscodeError(f"Dolby Vision to HDR10: {why}; nothing handed off")
    if any(out.base_layer for out in outputs) and (why := _base_layer_failure(outputs)):
        for out in outputs:
            out.partial.unlink(missing_ok=True)
        raise TranscodeError(f"Dolby Vision 7 to its HDR10 base layer: {why}; nothing handed off")
    # A GPU run that is kept was asked above.
    if check is not None and decoder != "cuda":
        if (why := _checked(check, outputs, result.stderr)) is not None:
            for out in outputs:
                out.partial.unlink(missing_ok=True)
            raise TranscodeError(f"{why}; nothing handed off")
    results: list[RungResult] = []
    for out in sorted(outputs, key=lambda o: o.rung.id == "v0"):
        os.replace(out.partial, out.final)
    for out in outputs:
        width, height, start = _probe_video(out.final)
        results.append(RungResult(
            rung=out.rung,
            path=out.final,
            size_bytes=out.final.stat().st_size,
            width=width or out.rung.width,
            height=height or out.rung.height,
            video_start=start,
            decoder=decoder,
            decode_error=decode_error(result.stderr),
        ))
    starts = {r.rung.id: r.video_start for r in results if r.video_start is not None}
    if starts and max(starts.values()) - min(starts.values()) > 0.002:
        # Every rung comes out of one ffmpeg run, so they should all start
        # on the same frame at the same instant. If a muxer shifted one
        # file, the packager's segments would no longer line up.
        log.warning("transcoder.encode.rung_start_mismatch", label=log_label, starts=starts)
    log.info(
        "transcoder.encode.done",
        label=log_label,
        decoder=decoder,
        elapsed_s=elapsed,
        out_size_mb=round(sum(r.size_bytes for r in results) / 1_000_000, 1),
    )
    return results, elapsed


# ------------------------------------------------------- NVENC self-test
# Its clip: 2 s of 720p at 23.976 fps (past NVENC's lookahead and its
# B-frames), as MPEG-2, which ffmpeg's own encoder writes in every build
# and whose source rung is an HEVC encode; and the rungs it is encoded to.
SELFTEST_SOURCE = "testsrc2=s=1280x720:r=24000/1001:d=2"
SELFTEST_RUNGS = (("source", "hevc"), ("480p", "h264"))


@dataclass(frozen=True)
class SelfTest:
    """What nvenc_selftest found. `status`: "ok"; "skipped" (no NVENC
    encoder); "unread" (an output's DPB could not be read: every GPU run
    would fail the check and be made again on the CPU); "failed" (an output
    of this host's NVENC is not what the check holds it to, or the encode
    failed: every NVENC encode would fail its step). `why`: the check's or
    ffmpeg's words."""

    status: str
    why: str | None = None


def nvenc_selftest(settings: EncodeSettings, ffmpeg_bin: str = "ffmpeg") -> SelfTest:
    """Encode a short clip (SELFTEST_SOURCE) to a source-size HEVC rung and
    a 480p H.264 rung, those of the two whose encoder is NVENC, with the
    CPU path's command (system memory frames) and the settings every
    encode takes, and check the outputs as every encode's are
    (_nvenc_failure). Another GPU, driver or ffmpeg whose NVENC picks
    another DPB, level or profile than the check holds it to would fail
    every NVENC encode's step, again on each retry. About 1 s, at startup;
    one log line, transcoder.nvenc.selftest (an error but for "ok" and
    "skipped")."""
    codecs = {codec for codec, encoder in (("hevc", settings.encoders.hevc),
                                           ("h264", settings.encoders.h264))
              if encoder.endswith("_nvenc")}
    t0 = time.monotonic()

    def done(status: str, why: str | None = None) -> SelfTest:
        emit = log.info if status in ("ok", "skipped") else log.error
        emit("transcoder.nvenc.selftest", status=status, why=why,
             seconds=round(time.monotonic() - t0, 2))
        return SelfTest(status, why)

    if not codecs:
        return done("skipped")
    with tempfile.TemporaryDirectory(prefix="transcoder-selftest-") as tmp:
        clip = Path(tmp) / "clip.mkv"
        try:
            made = subprocess.run(
                [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", SELFTEST_SOURCE, "-c:v", "mpeg2video", "-q:v", "2", str(clip)],
                capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
            )
            if made.returncode != 0:
                return done("failed", f"the clip: {(made.stderr or '').strip()[-300:]}")
            probe = ffprobe(clip)
            ladder = parse_ladder(",".join(f"{name}:{codec}" for name, codec in SELFTEST_RUNGS
                                           if codec in codecs))
            plan = plan_renditions(
                probe, ladder, settings.encoders, segment_seconds=settings.segment_seconds,
                nvenc_caps_mbps=(settings.maxrate_1080p_mbps, settings.maxrate_2160p_mbps),
                caps=settings.caps)
            args, outputs = build_encode_command(clip, Path(tmp) / "out", plan, settings,
                                                 probe_subtitles=[],
                                                 video_index=probe.get("video_index"))
            for out in outputs:
                out.partial.parent.mkdir(parents=True, exist_ok=True)
            run = subprocess.run(args, capture_output=True, text=True, timeout=300,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired, TranscodeError, ValueError) as e:
            return done("failed", str(e)[-300:])
        if run.returncode != 0:
            return done("failed", f"exit {run.returncode}: {(run.stderr or '').strip()[-300:]}")
        unread: list[str] = []
        if (why := _nvenc_failure(outputs, gpu=False, log_label="selftest",
                                  unread=unread)) is not None:
            return done("failed", why)
    if unread:
        return done("unread", f"the DPB of {', '.join(unread)} could not be read")
    return done("ok")
