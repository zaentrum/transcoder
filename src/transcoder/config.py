"""Runtime configuration. Everything from env vars; defaults are
sized for a single-replica GPU deployment doing one encode at a time
(a single 3090 saturates on a 1080p hevc_nvenc encode, two concurrent
encodes on the same card cut the per-item throughput by ~30 % with no
end-to-end win — so we consume one Kafka message at a time). The
extras (trailers and other bonus material, README "Extras") are the one
exception: a consumer of their own, so a feature's encode never holds a
two-minute trailer up behind it."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .decision import DEFAULT_DEINTERLACE, DEINTERLACE_RATES, GIB, Caps, parse_ladder
from .mounts import media_place

# The extras' ladder when EXTRA_LADDER is unset or empty: two H.264
# rungs. An extra is served without an on-the-fly fallback, so keep every
# rung in a codec every device decodes. A rung the source already fits in
# is the source's own size, and a stream copy when the source is
# browser-friendly H.264. HEVC only is EXTRA_LADDER=source:hevc, for once
# the streaming side transcodes extras on the fly from their package.
DEFAULT_EXTRA_LADDER = "720p:h264,480p:h264"
DEFAULT_TOPIC_PREFIX = "stube."


@dataclass(frozen=True)
class Config:
    katalog_api_url: str
    oidc_token_url: str
    oidc_client_id: str
    oidc_client_secret: str
    # Kafka event-chain wiring. The transcoder consumes
    # stube.catalog.item.analyzed and produces stube.catalog.item.transcoded.
    # Broker list is comma-separated (e.g. "kafka:9092"). The bundled demo
    # broker is PLAINTEXT (no TLS); override security_protocol only for a
    # TLS/SASL cluster.
    kafka_brokers: str = "kafka:9092"
    kafka_group_id: str = "transcoder-workers"
    consume_topic: str = "stube.catalog.item.analyzed"
    produce_topic: str = "stube.catalog.item.transcoded"
    security_protocol: str = "PLAINTEXT"
    # The legacy layout's _inbox root, the tree the packager reads: a
    # worker record without `library` hands off into
    # `{packages_root}/_inbox/{itemId}/` (an extra: `_inbox/extra-<id>/`).
    # On the v2 library layout the record names the inbox
    # (`library.inboxDir`) and this is not used.
    packages_root: str = f"{media_place()}/packages"
    # NVENC quality / rate-control knobs, tuned for the packager:
    #   - preset p5: NVENC "slow" — best quality on the 3090 family
    #     without falling off the realtime curve. p6/p7 are higher
    #     quality but ~2x slower per frame.
    #   - cq 23: target constant quality; visually lossless at 1080p
    #     in our sample set, ~20-30 % smaller than a cq-28 baseline
    #     (we have storage; we'd rather not re-encode again to gain
    #     quality).
    #   - the maxrate of a source-size HEVC encode is the cap of the item's
    #     kind and bucket (below). NVENC_MAXRATE_1080P / 2160P_MBPS, when
    #     set, override it per bucket for every kind; unset (None) leaves
    #     it to the caps.
    nvenc_preset: str = "p5"
    nvenc_cq: int = 23
    maxrate_1080p_mbps: int | None = None
    maxrate_2160p_mbps: int | None = None
    # The caps (README "Caps"), Mbit/s of the video and GiB of the file,
    # by kind and by the 1080 / 2160 bucket (2160 from 2000 lines or 3200
    # wide). A copy is kept only within them; every source-size HEVC
    # encode is capped at them. 0 switches a rule off.
    cap_movie_1080_mbps: float = 8.0
    cap_movie_2160_mbps: float = 14.0
    cap_movie_max_gib: float = 15.0
    cap_episode_1080_mbps: float = 6.0
    cap_episode_2160_mbps: float = 8.0
    # Rendition ladder, e.g. "source,720p,480p" (README "Ladder"). Empty
    # = ONE rendition per item, exactly as before — an install that never
    # sets it doesn't grow its storage. "source:hevc" = HEVC only, on a
    # host without NVENC too (README "HEVC only").
    ladder: str = ""
    # Encoder backend: auto (probe NVENC at startup, fall back to
    # libx265/libx264), nvenc (require it), cpu (never use it).
    encoder: str = "auto"
    # Where a source is decoded: auto (NVDEC into GPU memory, for the
    # sources it serves, when the startup probe finds it working and HEVC
    # is encoded with NVENC; README "GPU decoding"), cpu (never on the GPU).
    decoder: str = "auto"
    # The rate a source in fields is deinterlaced at (README "Fields"):
    # frame (the default: 25 or 29.97, every second field's moment
    # dropped) or field (its field rate, 50 or 59.94
    # frames a second: no motion dropped). A telecined film is brought back
    # to its own frames either way.
    deinterlace: str = DEFAULT_DEINTERLACE
    # Whether an encode's whole title is read through for fields (README "The
    # read-through"): on, or off (what the sample said is not borne out then:
    # whole frames are found "unexamined", and no film is decimated).
    read_through: bool = True
    # Forced keyframe interval. MUST equal the packager's segment
    # duration (it reads this value back from renditions.json).
    segment_seconds: int = 6
    # CPU encoders (the no-GPU path). x264 for H.264 rungs; x265 only for
    # source-size HEVC encodes of sources nothing plays as-is.
    x264_preset: str = "medium"
    x264_crf: int = 23
    x265_preset: str = "medium"
    x265_crf: int = 24
    # The extras mode. Its topics are the tenant's, named as katalog-manager
    # names them: <KAFKA_TOPIC_PREFIX>catalog.extra.queued in,
    # <KAFKA_TOPIC_PREFIX>catalog.extra.transcoded out.
    topic_prefix: str = DEFAULT_TOPIC_PREFIX
    extras_group_id: str = "transcoder-extras"
    extra_ladder: str = DEFAULT_EXTRA_LADDER

    @property
    def caps(self) -> Caps:
        """The caps in the planner's units: bit/s and bytes."""
        return Caps(
            movie_1080=round(self.cap_movie_1080_mbps * 1_000_000),
            movie_2160=round(self.cap_movie_2160_mbps * 1_000_000),
            movie_max_bytes=round(self.cap_movie_max_gib * GIB),
            episode_1080=round(self.cap_episode_1080_mbps * 1_000_000),
            episode_2160=round(self.cap_episode_2160_mbps * 1_000_000),
        )

    @property
    def extras_consume_topic(self) -> str:
        return f"{self.topic_prefix}catalog.extra.queued"

    @property
    def extras_produce_topic(self) -> str:
        return f"{self.topic_prefix}catalog.extra.transcoded"

    @classmethod
    def from_env(cls) -> Config:
        cfg = cls(
            katalog_api_url=_require("KATALOG_API_URL"),
            oidc_token_url=_require("OIDC_TOKEN_URL"),
            oidc_client_id=_require("OIDC_CLIENT_ID"),
            oidc_client_secret=_require("OIDC_CLIENT_SECRET"),
            kafka_brokers=os.environ.get("KAFKA_BROKERS", "kafka:9092"),
            kafka_group_id=os.environ.get("KAFKA_GROUP_ID", "transcoder-workers"),
            consume_topic=os.environ.get("CONSUME_TOPIC", "stube.catalog.item.analyzed"),
            produce_topic=os.environ.get("PRODUCE_TOPIC", "stube.catalog.item.transcoded"),
            security_protocol=os.environ.get("KAFKA_SECURITY_PROTOCOL", "PLAINTEXT"),
            packages_root=os.environ.get("PACKAGES_ROOT", f"{media_place()}/packages"),
            nvenc_preset=os.environ.get("NVENC_PRESET", "p5"),
            nvenc_cq=int(os.environ.get("NVENC_CQ", "23")),
            maxrate_1080p_mbps=_override("NVENC_MAXRATE_1080P_MBPS"),
            maxrate_2160p_mbps=_override("NVENC_MAXRATE_2160P_MBPS"),
            cap_movie_1080_mbps=_cap("CAP_MOVIE_1080_MBPS", 8.0),
            cap_movie_2160_mbps=_cap("CAP_MOVIE_2160_MBPS", 14.0),
            cap_movie_max_gib=_cap("CAP_MOVIE_MAX_GIB", 15.0),
            cap_episode_1080_mbps=_cap("CAP_EPISODE_1080_MBPS", 6.0),
            cap_episode_2160_mbps=_cap("CAP_EPISODE_2160_MBPS", 8.0),
            ladder=os.environ.get("LADDER", ""),
            encoder=os.environ.get("ENCODER", "auto"),
            decoder=os.environ.get("DECODER", "auto"),
            deinterlace=_choice("DEINTERLACE", DEINTERLACE_RATES, DEFAULT_DEINTERLACE),
            read_through=_choice("READ_THROUGH", ("on", "off"), "on") == "on",
            segment_seconds=int(os.environ.get("SEGMENT_SECONDS", "6")),
            x264_preset=os.environ.get("X264_PRESET", "medium"),
            x264_crf=int(os.environ.get("X264_CRF", "23")),
            x265_preset=os.environ.get("X265_PRESET", "medium"),
            x265_crf=int(os.environ.get("X265_CRF", "24")),
            topic_prefix=normalize_topic_prefix(os.environ.get("KAFKA_TOPIC_PREFIX")),
            extras_group_id=os.environ.get("EXTRAS_GROUP_ID") or "transcoder-extras",
            extra_ladder=os.environ.get("EXTRA_LADDER", "").strip() or DEFAULT_EXTRA_LADDER,
        )
        # Fail at startup on a typo rather than silently falling back to
        # the single-rendition default.
        parse_ladder(cfg.ladder)
        parse_ladder(cfg.extra_ladder)
        if not 1 <= cfg.segment_seconds <= 30:
            raise RuntimeError(f"SEGMENT_SECONDS must be 1..30 (got {cfg.segment_seconds})")
        return cfg


def normalize_topic_prefix(raw: str | None) -> str:
    """KAFKA_TOPIC_PREFIX as katalog-manager reads it: blank is "stube.",
    and a missing trailing dot is added ("tenant" -> "tenant.")."""
    prefix = (raw or "").strip() or DEFAULT_TOPIC_PREFIX
    return prefix if prefix.endswith(".") else prefix + "."


def _require(key: str) -> str:
    val = os.environ.get(key)
    if not val:
        raise RuntimeError(f"required env var {key} is empty/unset")
    return val


def _choice(key: str, choices: tuple[str, ...], default: str) -> str:
    """One of `choices`, case and blanks aside: `default` when unset or
    empty, and a startup failure for anything else."""
    raw = (os.environ.get(key) or "").strip().lower()
    if not raw:
        return default
    if raw not in choices:
        raise RuntimeError(f"{key} must be {' or '.join(choices)} (got {raw!r})")
    return raw


def _override(key: str) -> int | None:
    """An optional positive integer: None when unset or empty (the caps
    decide), and a startup failure for anything that is not one."""
    raw = (os.environ.get(key) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"{key} must be a whole number of Mbit/s (got {raw!r})") from None
    if value <= 0:
        raise RuntimeError(f"{key} must be above 0 (got {raw!r}); unset it to use the caps")
    return value


def _cap(key: str, default: float) -> float:
    """A cap, Mbit/s or GiB: `default` when unset or empty, 0 to switch the
    rule off, and a startup failure for a typo or a negative number."""
    raw = (os.environ.get(key) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError(f"{key} must be a number (got {raw!r}); 0 switches it off") from None
    if not value >= 0 or value == float("inf"):
        raise RuntimeError(f"{key} must be 0 or above (got {raw!r})")
    return value
