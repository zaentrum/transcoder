"""Entry point. One process runs:
  - the worker loop (thread)
  - the extras loop (a second thread: trailers and other bonus material)
  - the report of the rules it runs with to the catalog, at start and
    every ten minutes (a third thread, rules.py)
  - a tiny FastAPI server for /healthz and /readyz, so kubelet probes
    work.

Same shape as packager.main and analyzer.main — intentionally — so
anyone reading all three can map them onto each other line-for-line.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import structlog
import uvicorn
from fastapi import FastAPI, Response

from . import mounts
from .config import Config
from .decision import parse_ladder
from .extras import run_extras_worker
from .ffmpeg import (
    EncodeSettings,
    detect_decoder,
    detect_encoders,
    nvenc_selftest,
    unkillable,
    vulkan_preflight,
)
from .katalog import KatalogClient
from .rules import RulesReporter, image_version, rules_payload
from .worker import run_worker

# Pods run with random non-root UID in GID 0. Without this, mkdir under
# /var/lib/katalog/packages creates 0750 dirs the *other* packager pod
# (different UID, same GID 0) cannot write into. 0002 → group rwx.
os.umask(0o002)

# How long main waits for the two consumer loops to end after a stop.
STOP_SECONDS = 15.0


def _configure_logging() -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=logging.INFO)
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            mounts.log_names,   # a name where the record had a name
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    )


def main() -> int:
    _configure_logging()
    log = structlog.get_logger("transcoder.main")
    try:
        mounts.table()      # MEDIA_VOLUMES, refused as a whole or not at all
    except ValueError as e:
        log.error("transcoder.mount_table_refused", error=str(e))
        return 1
    cfg = Config.from_env()
    # Probe NVENC once: a box without a GPU (or with ENCODER=cpu) encodes
    # with libx265 / libx264 instead of never transcoding at all.
    encoders = detect_encoders(cfg.encoder)
    # Whether NVDEC decodes the sources into GPU memory (one log line,
    # transcoder.decoder.probe): "cuda", else "cpu" as before.
    decoder = detect_decoder(cfg.decoder, encoders)
    # The Vulkan device a Dolby Vision 5 source is reshaped on, found once
    # (one log line, transcoder.vulkan.preflight). Without one, such a
    # source fails its step and keeps its original.
    vulkan = vulkan_preflight()
    ladder = parse_ladder(cfg.ladder)
    settings = EncodeSettings(
        ladder=tuple(ladder),
        encoders=encoders,
        segment_seconds=cfg.segment_seconds,
        nvenc_preset=cfg.nvenc_preset,
        nvenc_cq=cfg.nvenc_cq,
        maxrate_1080p_mbps=cfg.maxrate_1080p_mbps,
        maxrate_2160p_mbps=cfg.maxrate_2160p_mbps,
        caps=cfg.caps,
        x264_preset=cfg.x264_preset,
        x264_crf=cfg.x264_crf,
        x265_preset=cfg.x265_preset,
        x265_crf=cfg.x265_crf,
        vulkan=vulkan,
        decoder=decoder,
        deinterlace=cfg.deinterlace,
        read_through=cfg.read_through,
    )
    # NVENC's own output, checked as every encode's is (one log line,
    # transcoder.nvenc.selftest). One that fails the check (another GPU or
    # driver) would fail every NVENC encode's step on each retry: no item
    # is taken then, and /readyz answers 503 with why. One whose DPB cannot
    # be read would send every GPU run to the CPU after it: the sources
    # are decoded on the CPU, where the check logs it.
    selftest = nvenc_selftest(settings)
    if selftest.status == "unread":
        decoder = "cpu"
        settings = replace(settings, decoder=decoder)
    # The extras encode with the same encoders and knobs, on their own ladder.
    extra_ladder = parse_ladder(cfg.extra_ladder)
    extras_settings = replace(settings, ladder=tuple(extra_ladder))
    log.info(
        "transcoder.start",
        katalog=cfg.katalog_api_url,
        kafka_brokers=cfg.kafka_brokers,
        kafka_group_id=cfg.kafka_group_id,
        consume_topic=cfg.consume_topic,
        produce_topic=cfg.produce_topic,
        extras_group_id=cfg.extras_group_id,
        extras_consume_topic=cfg.extras_consume_topic,
        extras_produce_topic=cfg.extras_produce_topic,
        backend=encoders.backend,
        hevc_encoder=encoders.hevc,
        h264_encoder=encoders.h264,
        decoder=decoder,
        nvenc_selftest=selftest.status,
        vulkan_device=vulkan.name if vulkan.ok else None,
        # The parsed rungs, and the specs as given: the empty default and
        # "source:hevc" both print as source:hevc, but only the named codec
        # stays HEVC on a host without NVENC (decision.plan_renditions,
        # rule 3).
        ladder=[f"{r.name}:{r.codec}" for r in ladder],
        ladder_spec=cfg.ladder,
        extra_ladder=[f"{r.name}:{r.codec}" for r in extra_ladder],
        extra_ladder_spec=cfg.extra_ladder,
        segment_seconds=cfg.segment_seconds,
        # The rate a source in fields is deinterlaced at (README "Fields").
        deinterlace=cfg.deinterlace,
        read_through=cfg.read_through,
        nvenc_preset=cfg.nvenc_preset,
        nvenc_cq=cfg.nvenc_cq,
        # None: the caps set the source rung's maxrate.
        maxrate_1080p_mbps=cfg.maxrate_1080p_mbps,
        maxrate_2160p_mbps=cfg.maxrate_2160p_mbps,
        caps_mbps={"movie_1080": cfg.cap_movie_1080_mbps, "movie_2160": cfg.cap_movie_2160_mbps,
                   "episode_1080": cfg.cap_episode_1080_mbps,
                   "episode_2160": cfg.cap_episode_2160_mbps},
        cap_movie_max_gib=cfg.cap_movie_max_gib,
    )

    def katalog_client() -> KatalogClient:
        return KatalogClient(
            base_url=cfg.katalog_api_url,
            token_url=cfg.oidc_token_url,
            client_id=cfg.oidc_client_id,
            client_secret=cfg.oidc_client_secret,
        )

    # One client per loop: a client keeps one token and one connection
    # pool, and was written for one thread.
    client = katalog_client()
    extras_client = katalog_client()
    rules_client = katalog_client()

    stop = threading.Event()

    def _handle_sigterm(signum: int, _frame: object) -> None:
        log.info("transcoder.signal", signum=signum)
        stop.set()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # A SINGLE consumer thread for the items (was the claim poll loop).
    # One item encode at a time per pod; scale with Deployment replicas in
    # the same consumer group, not with more threads.
    worker_thread = threading.Thread(
        target=run_worker,
        kwargs={
            "client": client,
            "packages_root": Path(cfg.packages_root),
            "kafka_brokers": cfg.kafka_brokers,
            "kafka_group_id": cfg.kafka_group_id,
            "consume_topic": cfg.consume_topic,
            "produce_topic": cfg.produce_topic,
            "security_protocol": cfg.security_protocol,
            "settings": settings,
            "stop": stop,
        },
        daemon=True,
        name="transcoder-worker",
    )
    if selftest.status != "failed":
        worker_thread.start()

    # The extras' consumer, on its own thread and in its own group, so a
    # feature's encode never holds a trailer up: at most one item encode
    # and one extra encode at a time per pod.
    extras_thread = threading.Thread(
        target=run_extras_worker,
        kwargs={
            "client": extras_client,
            "packages_root": Path(cfg.packages_root),
            "kafka_brokers": cfg.kafka_brokers,
            "kafka_group_id": cfg.extras_group_id,
            "consume_topic": cfg.extras_consume_topic,
            "produce_topic": cfg.extras_produce_topic,
            "security_protocol": cfg.security_protocol,
            "settings": extras_settings,
            "stop": stop,
        },
        daemon=True,
        name="transcoder-extras",
    )
    if selftest.status != "failed":
        extras_thread.start()

    # The rules this transcoder runs with, which the catalog holds its
    # library against: reported now and every ten minutes. A catalog that
    # takes no report, or one that fails, never stops the worker.
    reporter = RulesReporter(rules_client, rules_payload(cfg, encoders, ladder, extra_ladder,
                                                         image_version(), vulkan=vulkan))
    threading.Thread(target=reporter.run, kwargs={"stop": stop}, daemon=True,
                     name="transcoder-rules").start()

    app = FastAPI()

    @app.get("/healthz")
    def healthz(response: Response) -> dict:
        # An ffmpeg that would not die after its kill (a call into the
        # driver that does not return) holds the GPU: restart the pod.
        why = unkillable()
        if why is not None:
            response.status_code = 503
        return {"ok": why is None, "why": why}

    @app.get("/readyz")
    def readyz(response: Response) -> dict:
        ok = worker_thread.is_alive() and extras_thread.is_alive()
        if not ok:
            response.status_code = 503
        return {"ok": ok, "extras": extras_thread.is_alive(),
                "nvenc_selftest": selftest.status, "why": selftest.why}

    uvicorn.run(app, host="0.0.0.0", port=8080, log_config=None)
    stop.set()
    client.close()
    extras_client.close()
    rules_client.close()
    # One deadline for both loops, which were told at once. A stop can take
    # one 3 s for the send in flight and 5 s for the producer's last flush
    # before it leaves its group.
    deadline = time.monotonic() + STOP_SECONDS
    for thread in (worker_thread, extras_thread):
        if thread.is_alive():  # neither starts after a failed self-test
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
