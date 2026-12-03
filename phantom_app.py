"""Phase 10 Unified Application Server: Offline replay, multi-page dashboard, and explainability.

Integrates:
- Phase 8 adaptive five-stream fusion engine
- Phase 9 environmental intelligence (temporal tracker, supervisor, anomaly monitor, simulated automation)
- Phase 10 spatial stabilization (dual-radar range tracking, 80% credible region, zone dwell filter)
- Dedicated offline replay transport (play, pause, restart, seek, variable speed 0.5x-8x, category picker)
- Deep AI & Model Explainability (actual CNN weights, filters, and feature maps, RF feature importances, exact fusion trace)
- Cross-environment adaptation framework and modular sensor adapters (thermal, multi-target radar, depth)
- Research & Benchmarking loader for Phase 7, 8, 9, 10 offline evaluation datasets
"""
import argparse
import bisect
from collections import deque
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import signal
import statistics
import sys
import threading
import time
from urllib.parse import urlparse, parse_qs

import numpy as np

import phantom_adaptive as A
import phantom_anomaly as N
import phantom_automation as M
import phantom_benchmarks as B
import phantom_calibration as C
import phantom_care as CARE
import phantom_uncertainty as U
import phantom_five_prelim as P7
import phantom_fusionq as FQ
import phantom_history as H
import phantom_live8 as L8
import phantom_live9 as L9
from phantom_live_session import LiveSession
from phantom_modular_adapters import CrossEnvironmentManager
from phantom_recording import encode, sha
import phantom_sensing_modes as SM
import phantom_trials as PT
import device_registry as DREG
import hdi_plan as HPLAN
import hdi_room as HROOM
import phantom_hdi as HDI
import phantom_spatial as S
import phantom_spatial10 as SP
import phantom_supervisor as V
import phantom_temporal as T
import phantom_wifi as W
from phantom_train import cnn_model

STATUS = "EXPLORATORY_OFFLINE_STUDIO"
CAVEAT = ("Offline Studio: operates entirely on real Phase 7 recorded data and clearly labeled simulations. "
          "Radar targets do not equal person counts; not independently validated.")
SPEEDS = (0.5, 1.0, 2.0, 4.0, 8.0)
HERE = Path(__file__).resolve().parent

# Feature names for explainability
RADAR_BASE_CHANNELS = [
    "presence", "moving_target", "stationary_target", "moving_dist_m",
    "stationary_dist_m", "detection_dist_m", "moving_energy", "stationary_energy"
]
RADAR_STATS = ["mean", "std", "range", "mean_abs_diff"]
RADAR_FEATURE_NAMES = [f"{ch}_{st}" for st in RADAR_STATS for ch in RADAR_BASE_CHANNELS]

CSI_FEATURE_NAMES = (
    [f"amp_std_band_{i+1}" for i in range(8)] +
    [f"amp_diff_band_{i+1}" for i in range(8)] +
    ["correlation_motion_index", "subcarrier_variation", "rssi_std", "rssi_first_diff"]
)

# Default disconnection drill for simulated-live: radar1 link drops 18-26 s into the trial.
SIM_LIVE_DEFAULT_DROP = [(18.0, 26.0, "radar1")]


class SimulatedLiveFeed(threading.Thread):
    """SIMULATED live acquisition: streams a recorded trial through the LIVE intake path
    (accept -> ring buffers -> LIVE decide) with live-mapped timestamps, optional looping,
    and scripted disconnect/reconnect drills. Exercises the physical-live code path —
    disconnection detection, reconnection buffer resets, stale-data degradation and
    timestamp synchronization — without hardware. Labeled SIMULATED in every output."""

    def __init__(self, app, recording_id, speed=1.0, loop=True, drop_windows=None):
        super().__init__(daemon=True)
        self.app = app
        self.trial = app.trials[recording_id]
        self.speed = float(speed)
        self.loop = bool(loop)
        self.drop_windows = list(drop_windows if drop_windows is not None else SIM_LIVE_DEFAULT_DROP)
        self._stop_evt = threading.Event()
        self.stats = dict(packets=0, loops=0, disconnects=0, reconnects=0, error=None)

    def stop(self):
        self._stop_evt.set()

    def _journal_events(self):
        """Rebuilds collector-journal-like events from recorded points, preserving original
        inter-sensor timing (all streams were recorded on the same host clock)."""
        t = self.trial
        items = []

        def common(p):
            return dict(index=p.get("source_index", 0), sha256=p.get("source_sha256") or "sim-live")

        for board in ("radar1", "radar2"):
            for p in t["points"][board]:
                items.append((p["host_ns"], board, dict(kind="packet", **common(p), payload=dict(
                    host_ns=p["host_ns"], epoch=p.get("epoch", 1),
                    host_frame_sequence=p.get("sequence", 0), bridge_receipt_us=p.get("device_us", 0),
                    values=p["values"], raw_hex=p.get("raw_hex")))))
        for p in t["points"]["csi1"]:
            items.append((p["host_ns"], "radar2", dict(kind="csi_packet", **common(p), payload=dict(
                host_ns=p["host_ns"], epoch=p.get("epoch", 1), sequence=p.get("sequence", 0),
                device_us=p.get("device_us", 0), values=p["values"], raw_hex=p.get("raw_hex")))))
        acc = t["points"]["accelerometer1"]
        light = t["points"]["light1"]
        for i, p in enumerate(acc):
            lv = light[i] if i < len(light) else None
            items.append((p["host_ns"], "radar2", dict(kind="peripheral_packet", **common(p), payload=dict(
                host_ns=p["host_ns"], epoch=p.get("epoch", 1), sequence=p.get("sequence", 0),
                device_us=p.get("device_us", 0),
                values={"accelerometer1": p["values"], "light1": lv["values"] if lv else None},
                errors={"accelerometer1": None, "light1": None},
                timing="simulated live re-emit of recorded peripheral packet"))))
        items.sort(key=lambda x: x[0])
        return items

    def run(self):
        try:
            events = self._journal_events()
            t0 = self.trial["start_ns"]
            while not self._stop_evt.is_set():
                origin = self.app.clock() + 300_000_000  # start 0.3 s in the future
                dropped = set()
                for host_ns, board, ev in events:
                    if self._stop_evt.is_set():
                        return
                    rel_s = (host_ns - t0) / 1e9
                    due = origin + int((host_ns - t0) / self.speed)
                    in_drop = any(a <= rel_s < b and bd == board for a, b, bd in self.drop_windows)
                    if in_drop and board not in dropped:
                        dropped.add(board)
                        self.stats["disconnects"] += 1
                        self.app.accept(board, dict(kind="connection", index=-1, sha256="sim-live",
                                                    payload=dict(state="disconnected", host_ns=due)))
                    elif not in_drop and board in dropped:
                        dropped.discard(board)
                        self.stats["reconnects"] += 1
                        self.app.accept(board, dict(kind="connection", index=-1, sha256="sim-live",
                                                    payload=dict(state="connected", host_ns=due)))
                    if in_drop:
                        continue  # packet never arrives while the link is down
                    wait = (due - self.app.clock()) / 1e9
                    if wait > 0 and self._stop_evt.wait(wait):
                        return
                    ev["payload"]["host_ns"] = due  # live-mapped timestamp, original deltas preserved
                    self.app.accept(board, ev)
                    self.stats["packets"] += 1
                self.stats["loops"] += 1
                if not self.loop:
                    return
        except Exception as exc:
            self.stats["error"] = f"{type(exc).__name__}: {exc}"


NODE_STREAMS = ("radar1", "radar2")
NODE_RATE_WINDOW_NS = 60_000_000_000
NODE_CSI_GAP_WINDOW_NS = 600_000_000_000
NODE_TAIL_BACKFILL_BYTES = 8_000_000


class NodesTracker:
    """Display-scoped incremental tail of the per-stream acquisition journals
    (radar1/radar2) for the distributed sensor-node status card.

    ADVISORY / EXPERIMENTAL: everything produced here is read-only display
    state; nothing is consumed by any decision, prediction, or routing path.
    Serial-only recordings simply have no wireless events and every wireless
    field stays None.
    """

    def __init__(self, source):
        self.source = Path(source)
        self.lock = threading.Lock()
        self.streams = {}
        try:
            session = json.loads((self.source/"session.json").read_text())
        except Exception:
            session = {}
        boards = {b.get("sensor"): b for b in session.get("boards", []) if isinstance(b, dict)}
        for sid in NODE_STREAMS:
            sdir = self.source/sid
            journal = sdir/"events.jsonl"
            if not journal.is_file():
                continue
            board = boards.get(sid, {})
            mac, transport = board.get("mac"), board.get("transport")
            child_session = sdir/"session.json"
            if child_session.is_file():
                try:
                    hw = json.loads(child_session.read_text()).get("hardware", {})
                    mac = mac or hw.get("bridge_mac")
                    transport = transport or hw.get("transport")
                except Exception:
                    pass
            self.streams[sid] = dict(
                id=sid, mac=mac, transport=transport or "serial",
                journal=journal, offset=None, partial=b"",
                radar=deque(), csi=deque(), aux=deque(), receipts=deque(),
                health=None, health_ns=None, node_health=None, last_ns=None)

    def poll(self):
        with self.lock:
            return self._poll()

    def _poll(self):
        for s in self.streams.values():
            try:
                size = s["journal"].stat().st_size
            except OSError:
                continue
            if s["offset"] is None:
                s["offset"] = max(0, size-NODE_TAIL_BACKFILL_BYTES)
            if size < s["offset"]:  # journal rotated; restart from the backfill window
                s["offset"], s["partial"] = max(0, size-NODE_TAIL_BACKFILL_BYTES), b""
            try:
                with s["journal"].open("rb") as f:
                    f.seek(s["offset"])
                    data = s["partial"]+f.read()
            except OSError:
                continue
            lines = data.split(b"\n")
            s["partial"] = lines.pop() if data and not data.endswith(b"\n") else b""
            s["offset"] = size-len(s["partial"])
            for raw in lines:
                if not raw.strip():
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                self._handle(s, entry)
        now = max((s["last_ns"] or 0) for s in self.streams.values()) or None
        if now is not None:
            for s in self.streams.values():
                self._prune(s, now)
        return now

    def _handle(self, s, entry):
        kind, p = entry.get("kind"), entry.get("payload") or {}
        host_ns = p.get("host_ns")
        if isinstance(host_ns, (int, float)):
            s["last_ns"] = max(s["last_ns"] or 0, int(host_ns))
        if kind == "packet":
            s["radar"].append(host_ns)
        elif kind == "csi_packet":
            s["csi"].append((host_ns, p.get("sequence")))
        elif kind == "peripheral_packet":
            s["aux"].append(host_ns)
        elif kind == "wireless_receipt":
            s["receipts"].append((host_ns, p.get("payload_seq"), p.get("device_us"), p.get("bytes")))
        elif kind == "node_health":
            s["node_health"] = p
        elif kind == "health" and "status" in p:
            s["health"], s["health_ns"] = p.get("status"), host_ns

    @staticmethod
    def _prune(s, now):
        def drop_old(dq, window, key=lambda x: x):
            while dq and (key(dq[0]) or 0) < now-window:
                dq.popleft()
        drop_old(s["radar"], NODE_RATE_WINDOW_NS)
        drop_old(s["aux"], NODE_RATE_WINDOW_NS)
        drop_old(s["receipts"], NODE_RATE_WINDOW_NS*2, key=lambda x: x[0])
        drop_old(s["csi"], NODE_CSI_GAP_WINDOW_NS, key=lambda x: x[0])

    @staticmethod
    def _rate(times, now):
        count = sum(1 for t in times if t is not None and now-NODE_RATE_WINDOW_NS <= t <= now)
        return count/60. if count else None

    @staticmethod
    def _gaps(seqs):
        ordered = sorted(q for q in seqs if isinstance(q, int))
        gaps = sum(max(0, b-a-1) for a, b in zip(ordered, ordered[1:]))
        span = ordered[-1]-ordered[0] if len(ordered) > 1 else 0
        return gaps, span

    def snapshot(self, now, room_layout=None, wifi_diag=None):
        with self.lock:
            return self._snapshot(now, room_layout=room_layout, wifi_diag=wifi_diag)

    def _snapshot(self, now, room_layout=None, wifi_diag=None):
        nodes = []
        layout_nodes = (room_layout or {}).get("nodes", {}) if isinstance(room_layout, dict) else {}
        layout_by_mac = {str(k).lower(): v for k, v in layout_nodes.items() if isinstance(v, dict)}
        for sid in NODE_STREAMS:
            s = self.streams.get(sid)
            if s is None:
                continue
            recent_receipts = [r for r in s["receipts"]
                               if r[0] is not None and now-NODE_RATE_WINDOW_NS <= r[0] <= now]
            if s["health"] is not None:
                status = s["health"]
                status_age_s = (now-s["health_ns"])/1e9 if s["health_ns"] is not None else None
            elif s["last_ns"] is not None:
                age = (now-s["last_ns"])/1e9
                status = "AVAILABLE" if age <= 1 else "STALE" if age <= 5 else "DISCONNECTED"
                status_age_s = age
            else:
                status, status_age_s = None, None
            csi_times = [t for t, _ in s["csi"]]
            gaps, span = self._gaps([q for _, q in s["csi"]])
            gap_fraction = gaps/span if span > 0 else None
            health = None
            if s["node_health"]:
                h = s["node_health"]
                health = dict(rssi=h.get("rssi"), heap_free=h.get("heap_free"),
                              telemetry_drops=h.get("telemetry_drops"),
                              csi_drops=h.get("csi_drops"),
                              association_uptime_s=h.get("association_uptime_s"))
            wireless = latency_ms = None
            if recent_receipts:
                seq_gaps, _ = self._gaps([r[1] for r in recent_receipts])
                sizes = [r[3] for r in recent_receipts if isinstance(r[3], (int, float))]
                wireless = dict(
                    datagram_rate_hz=round(len(recent_receipts)/60., 3),
                    avg_bytes=round(sum(sizes)/len(sizes), 1) if sizes else None,
                    sequence_gaps=seq_gaps)
                offsets = [r[0]-r[2]*1000 for r in recent_receipts
                           if isinstance(r[0], (int, float)) and isinstance(r[2], (int, float))]
                if offsets:
                    latency_ms = round(float(statistics.median(offsets))/1e6, 2)
            layout = layout_by_mac.get(str(s["mac"]).lower()) if s["mac"] else None
            nodes.append(dict(
                id=sid, mac=s["mac"], transport=s["transport"],
                room=None if layout is None else layout.get("room_label"),
                status=status, status_age_s=None if status_age_s is None else round(status_age_s, 2),
                rates_hz=dict(radar=self._rate(s["radar"], now),
                              csi=self._rate(csi_times, now),
                              peripheral=self._rate(s["aux"], now)),
                csi_gap_fraction_10m=gap_fraction,
                health=health,
                wireless=wireless,
                latency_ms_estimate=latency_ms,
                latency_basis=("Median(host receipt ns - node device us) over trailing 60 s; "
                               "includes the unsynchronized host<->node clock offset, so it is an "
                               "approximation of one-way latency, not a measurement")
                if latency_ms is not None else None))
        links = []
        radar2 = self.streams.get("radar2")
        if radar2 is not None and radar2["csi"]:
            csi_rate = self._rate([t for t, _ in radar2["csi"]], now)
            diag = wifi_diag if isinstance(wifi_diag, dict) and wifi_diag.get("available") else {}
            phase = diag.get("phase") or {}
            links.append(dict(
                id="csi1", source="dedicated ESP-NOW link",
                rate_hz=csi_rate,
                motion_index=diag.get("motion_index"),
                phase_coherence=phase.get("coherence_1s") if phase.get("available") else None))
        return nodes, links


class UnifiedApp(L9.Live9):
    """Unified application backend supporting complete replay transport and explainability."""

    def __init__(self, deployment_dir, recordings_dir, run9_dir=None, history_file=None, room_file=None,
                 source=None, mode=None, baseline=None, session_dir=None, environment=None,
                 trials_dir=None, collector_url="http://localhost:8772", **kw):
        self.environment = dict(environment or {"id": "original-room", "name": "Original room"})
        # NEW-I: four-node multilink panel (lazy provider; unavailable until a
        # NodeRegistry file exists - Phase-10). Never fabricates link data.
        self._multilink_provider = None
        self.multilink_registry_path = kw.pop("multilink_registry", None)
        self.activity_bundle_dir = kw.pop("activity_bundle", None)
        # Ph16: blind replay - truth redacted from all API responses until an
        # explicit, logged reveal. Created only with --blind-replay.
        self.blind_session = None
        self._blind_last_trial = None
        if kw.pop("blind_replay", False):
            import phantom_blind_replay as PBR
            self.blind_session = PBR.BlindSession(
                str(HERE / "logs" / "blind-reveals.jsonl"))
        # Classroom data-collection conductor (phantom_trials). Named trial_conductor
        # because Live9 already owns self.trials (the replay catalog). Created lazily
        # on the first trial_* action so replay-only sessions pay nothing.
        self.trial_conductor = None
        self.trials_dir = Path(trials_dir) if trials_dir else None
        self.collector_url = collector_url
        # HDI (Human & Device Intelligence) guided-acquisition workspace.
        # Same lazy pattern as trial_conductor; the /hdi page and hdi_*
        # actions pay nothing until first used.
        self.hdi_conductor = None
        self.hdi_dir = Path(kw.pop("hdi_dir", HERE / "recordings" / "hdi"))
        self.hdi_registry = None
        self.hdi_room = None
        # Classroom Intelligence prototype (Wi-Fi-only). Lazy: the dataset and
        # activity-v1 bundle load on first /classroom use, never at boot.
        self._classroom_svc = None
        # Active decision engine. All three modality pipelines always run (see
        # _compare_modalities); this selects which one is routed to the tracker,
        # automation, supervisor and history. Default is the combined engine:
        # Wi-Fi-only is experimental and radar-only is a degradation mode, so
        # routing to them is always an explicit operator choice.
        self.inference_mode = "combined"
        self.comparison = None
        self.wifi_diagnostics = dict(available=False, reason="Waiting for CSI")
        self.wifi_transitions = W.Transitions()
        self.wifi_reference = None
        self.wifi_calibration = None
        self._comparison_end = None
        # Cache of per-tick modality predictions computed inside route_decision so
        # the comparison step reuses them instead of running the models twice.
        self._modality_cache = None
        # Bounded per-tick decision history across all three pipelines, plus a
        # bounded log of cross-modal disagreement events.
        self.decision_history = deque(maxlen=720)
        self.disagreement_events = deque(maxlen=50)
        self._disagreement_state = None
        # Per-tick CSI signal-quality timeline (native 20 Hz stream health).
        self.signal_history = deque(maxlen=720)
        # Experimental activity intelligence engine (packaged overnight models).
        # Independent of the deployed engines above; those stay untouched as the
        # fallback path. Loads from models/activity-v1, never retrains.
        self.activity = None
        self.activity_error = None
        self.activity_checkpoint = None
        try:
            import phantom_activity_live as PAL
            import phantom_activity_model as PAM
            # Ph15: experimental selector. Default stays the stable activity-v1
            # bundle; --activity-bundle picks an alternative checkpoint-verified
            # bundle dir (same phantom-activity-bundle-v1 schema).
            bundle_dir = Path(self.activity_bundle_dir) if getattr(
                self, "activity_bundle_dir", None) else HERE / "models" / "activity-v1"
            if (bundle_dir / "checkpoint.json").is_file():
                self.activity = PAL.ActivityEngine(
                    PAM.load(str(bundle_dir)),
                    events_dir=str(HERE / "experiments" / "unknown-events"))
                ck = json.loads((bundle_dir / "checkpoint.json").read_text())
                self.activity_checkpoint = {k: ck.get(k) for k in
                                            ("cv_metrics", "labels", "feature_spec",
                                             "created_utc", "deployable", "research_only",
                                             "provenance", "lof_thr")}
        except Exception as exc:  # never block the studio on the experimental engine
            self.activity = None
            self.activity_error = f"{type(exc).__name__}: {exc}"
        deployment = Path(deployment_dir)
        engine, dep = A.load_engine(deployment, "final")
        engines = {"final": engine}
        for name in dep["model_sets"]:
            if name != "final":
                engines[name] = A.load_engine(deployment, name)[0]

        trials, _ = P7.catalog(recordings_dir)
        training = None
        if run9_dir and (Path(run9_dir) / "training-baseline.json").is_file():
            training = json.loads((Path(run9_dir) / "training-baseline.json").read_text())

        hist = json.loads(Path(history_file).read_text()) if history_file and Path(history_file).is_file() else None
        if self.environment["id"] != "original-room":
            hist = None
        room_cfg = json.loads(Path(room_file).read_text()) if room_file and Path(room_file).is_file() else None

        source_path = Path(source).resolve() if source else None
        initial_mode = mode or ("LIVE" if source_path else "REPLAY")

        predictor = None
        baseline_path = Path(baseline) if baseline else (HERE / "experiments" / "phase7-prelim-20261128" / "run-02")
        if (baseline_path / "models" / "dual_radar-cnn" / "checkpoint.json").is_file():
            try:
                from phantom_five_prelim import LivePredictor
                predictor = LivePredictor(baseline_path)
            except Exception:
                predictor = None

        super().__init__(
            engines=engines,
            deployment=dep,
            trials=trials,
            source=source_path,
            evaluation=L8.evaluation_summary(deployment / "results.json"),
            training=training,
            room=room_cfg,
            room_path=room_file,
            history=L9.summarize_history(hist),
            interval_s=0.4,
            mode=initial_mode,
            trial=kw.pop("trial", "B02-05-ENTRY_EXIT-A01"),
            **kw,
        )

        if predictor is not None:
            self.baseline = predictor

        # Cross-environment manager and modular sensor adapters
        self.modular_mgr = CrossEnvironmentManager(self.room.room)

        # Load CNN model from Phase 7 preliminary run
        self.cnn_model = None
        self.cnn_meta = None
        self.cnn_weights = None
        self._load_cnn()

        # Load Phase 7 dual-radar RF
        self.dual_radar_rf = None
        self._load_dual_radar_rf()

        # Load Research & Benchmark results
        self.benchmarks = self._load_benchmarks()
        # Wi-Fi Intelligence workspace evidence. The capability study (run-03) is loaded
        # explicitly so the workspace never silently switches to whatever sorts last;
        # the cross-room study is loaded separately. Missing files degrade to None.
        capability = HERE/"experiments"/"wifi-research"/"20261129-run-03"/"results.json"
        if not capability.is_file():
            reports = sorted((HERE/"experiments"/"wifi-research").glob("*/results.json"))
            capability = reports[-1] if reports else None
        self.wifi_research = json.loads(capability.read_text()) if capability else None
        self.wifi_research_dir = capability.parent if capability else None
        crossroom = HERE/"experiments"/"wifi-research"/"20261130-crossroom-01"/"results.json"
        self.wifi_crossroom = json.loads(crossroom.read_text()) if crossroom.is_file() else None

        # ADVISORY ONLY (fusionq-01): isotonic probability calibrator for the deployed CSI
        # model's raw p_occupied, fitted on training folds only. The deployed fusion and all
        # decision paths are unchanged; this only adds calibrated display values and the
        # fusion_quality indicators. Loads gracefully when the artifact is absent.
        self.fusion_calibrator, self.fusion_calibrator_info = FQ.load(FQ.DEFAULT_ARTIFACT)
        corr01 = HERE/"experiments"/"wifi-research"/"20261130-corr-01"/"results.json"
        self.fusion_reference_ece = None
        if corr01.is_file():
            try:
                cal = json.loads(corr01.read_text())["calibration"]
                self.fusion_reference_ece = dict(
                    corr_only_rf=cal["corr_only_rf"]["expected_calibration_error"],
                    deployed_features_rf=cal["deployed_features_rf"]["expected_calibration_error"])
            except Exception:
                self.fusion_reference_ece = None

        # Sensing-mode workspace selection (advisory/display-scoped; see SM.ADVISORY_NOTE).
        # Persisted next to the Studio data dir when one exists, in-memory otherwise.
        self.sensing_mode = SM.load_selection(self.data)
        if self.data:
            references = sorted((self.data/"wifi-calibration").glob("empty-*.json"))
            if references:
                ref = json.loads(references[-1].read_text())
                if ref.get("environment") == self.environment["id"]:
                    self.wifi_reference = ref

        # Single-resident care layer (controlled research prototype): care state machine,
        # caregiver check-in protocol, confirmed-transition activity timeline and daily
        # totals. Additive only: it consumes the combined engine's decisions and never
        # re-routes, retrains or replaces any inference. Persists under <data>/care.
        self.care = CARE.CareMachine(self.data/"care" if self.data else None)
        self.care_error = None

        # Repeatable sensor-failure experiment results (computed on demand, cached, deterministic)
        self.failure_experiments = {}

        # Uncertainty & reliability analysis report (computed on demand, cached)
        self.uncertainty_report = None

        # Simulated live acquisition (SIMULATED_LIVE input source): recorded trial streamed
        # through the LIVE intake path. None when the studio is in REPLAY or hardware LIVE.
        self.sim_live = None
        self.sim_live_feed = None

        # ADVISORY / EXPERIMENTAL (Phase 7 distributed nodes): display-scoped tail of the
        # acquisition journals for the sensor-node status card. Never read by any decision
        # path; None when the studio runs without a live acquisition source.
        self._nodes_tracker = NodesTracker(self.source) if self.source else None

        # Continuous record of every LIVE hardware decision, with optional operator-marked ground truth.
        self.session = None
        self._logged_end = None
        if session_dir and source_path and initial_mode == "LIVE":
            import hashlib
            self.session = LiveSession(session_dir, dict(
                source=str(source_path), calibration=self.store.active_id,
                environment=self.environment, ground_truth="UNLABELED until operator marks",
                deployment=str(deployment), model_sets=sorted(engines), cnn_baseline=str(baseline_path),
                deployment_sha256=sha(deployment/"deployment.json"),
                code_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                             for f in ("phantom_adaptive.py", "phantom_temporal.py", "phantom_spatial10.py", "phantom_wifi.py")}))

    def reset(self):
        super().reset()
        self._comparison_end = None
        self.comparison = None
        self.wifi_transitions = W.Transitions()
        self._modality_cache = None
        self.decision_history.clear()
        self.disagreement_events.clear()
        self._disagreement_state = None
        self.signal_history.clear()

    def _log_live(self):
        with self.lock:
            if self.session is None or self.mode != "LIVE" or self.sim_live or self.result is None:
                return
            d = self.result["adaptive"]
            end = d["window_end_ns"]
            if end == self._logged_end:
                return
            self._logged_end = end
            p9 = self.p9 or {}
            track = p9.get("track") or {}
            est, est10 = p9.get("estimate"), p9.get("estimate10")
            health = self.live_health(self.clock())
            links = {b: dict(state=v["state"], fault=v["fault"]) for b, v in self.links.items()}
            base = self.result.get("baseline")
            simulated = bool(self.simulated())
        probs = d.get("probabilities") or {}
        experts = {}
        for sid, e in (d.get("experts") or {}).items():
            if e:
                info = e.get("info") or {}
                experts[sid] = dict(label=e.get("label"), p_occupied=e.get("p_occupied"), confidence=e.get("confidence"),
                                    reason=e.get("reason"),
                                    info={k: info.get(k) for k in ("detection_m", "presence", "moving", "stationary",
                                                                   "moving_energy", "stationary_energy", "motion",
                                                                   "packets", "rssi") if k in info})
        rec = dict(
            t_ns=end, utc=time.strftime("%H:%M:%S"), simulated=simulated,
            phase8=dict(occupancy=d.get("occupancy"), label=d.get("label"), confidence=d.get("confidence"),
                        p_occupied=None if "EMPTY" not in probs else round(1 - probs["EMPTY"], 4),
                        probabilities=probs, mode=d.get("mode"), reliability=d.get("reliability"),
                        missing=d.get("missing"), basis=d.get("basis"), disagreement=d.get("disagreement"),
                        flags=(d.get("context") or {}).get("flags"), compute_ms=d.get("compute_ms")),
            experts=experts,
            tracker=dict(state=track.get("state"), activity=track.get("activity"), since_s=track.get("since_s"),
                         reliability=track.get("reliability"), events=[e.get("kind") for e in track.get("events") or []],
                         radars=track.get("radars")),
            spatial=dict(raw=None if not est else {k: v for k, v in est.items() if k != "cells"},
                         stabilized=None if not est10 else {k: v for k, v in est10.items() if k != "cells"}),
            cnn=None if not base else dict(occupancy=base.get("occupancy"), label=base.get("label"),
                                           confidence=base.get("confidence")),
            health=health, links=links, environment=self.environment,
            comparison=copy.deepcopy(self.comparison),
            wifi_reference=None if not self.wifi_reference else dict(kind=self.wifi_reference["kind"],
                                                                      start_ns=self.wifi_reference["start_ns"],
                                                                      stop_ns=self.wifi_reference["stop_ns"]))
        # Caregiver privacy mode pauses detailed resident activity logging in the session
        # journal too: occupancy and sensor health keep recording, activity detail does not.
        if getattr(self, "care", None) is not None and self.care.state == "PRIVACY":
            rec = CARE.redact_for_privacy(rec)
        self.session.log(rec, simulated)

    def start_sim_live(self, recording_id, speed=1.0, drop_windows=None):
        """Switches the studio to SIMULATED_LIVE: the recorded trial streams through the same
        accept -> buffer -> LIVE decide pipeline that physical hardware uses."""
        if self.sim_live:
            self.stop_sim_live(to_replay=False)
        if recording_id not in self.trials:
            raise ValueError("Unknown recorded trial for simulated live")
        if float(speed) not in SPEEDS:
            raise ValueError("Unsupported simulated-live speed")
        self.links = {b: dict(state=None, state_ns=None, fault=None, fault_ns=None, packet_ns=None)
                      for b in A.RADARS}
        self.source_errors = {}
        self.mode, self.replay = "LIVE", None
        self.engine = self.engines["final"]
        self.reset()
        feed = SimulatedLiveFeed(self, recording_id, speed, loop=True, drop_windows=drop_windows)
        self.sim_live = dict(recording_id=recording_id, speed=float(speed),
                             drop_windows=[list(w) for w in feed.drop_windows],
                             basis="Recorded trial re-streamed through the LIVE pipeline; SIMULATED, not hardware")
        self.sim_live_feed = feed
        feed.start()
        return self.state()

    def stop_sim_live(self, to_replay=True):
        feed = self.sim_live_feed
        self.sim_live_feed = None
        if feed is not None:
            feed.stop()
            feed.join(3)
        previous = self.sim_live
        self.sim_live = None
        # The drill ends here: clear any injection flags so the follow-on
        # replay/live view is not silently simulated (stale SIMULATION banner).
        self.sim["missing"] = []
        self.sim["csi_drop"] = 0.0
        self.sim["blind"] = None
        if previous and to_replay:
            self.set_replay(previous["recording_id"], 1.0)
        return self.state()

    def close(self):
        feed = getattr(self, "sim_live_feed", None)
        if feed is not None:
            feed.stop()
            feed.join(3)
            self.sim_live_feed = None
        super().close()
        if getattr(self, "session", None):
            self.session.close()

    def decide_once(self):
        super().decide_once()
        self._compare_modalities()
        if getattr(self, "care", None) is not None:
            try:
                self._care_tick()
                self.care_error = None
            except Exception as exc:
                self.care_error = f"{type(exc).__name__}: {exc}"
        if self.activity is not None and self.last_end is not None:
            try:
                pts = self.window_points(self.last_end, L8.LOOKBACK_NS)
                self.activity.tick(self.last_end, pts)
                self.activity_error = None
            except Exception as exc:
                self.activity_error = f"{type(exc).__name__}: {exc}"
        if (self.baseline and self.result is not None and self.last_end is not None
                and self.result.get("baseline") is None):
            try:
                raw = self.window_points(self.last_end, L8.LOOKBACK_NS)
                pts = L8.simulate(raw, dict(self.sim))
                t0 = time.perf_counter()
                b = self.baseline.predict(pts, self.last_end)
                base = {k: b[k] for k in ("label", "occupancy", "confidence", "probabilities", "low_confidence",
                                          "reason", "radar_agreement", "model", "status") if k in b}
                base["compute_ms"] = (time.perf_counter() - t0) * 1000
                with self.lock:
                    self.result["baseline"] = base
            except Exception as exc:
                with self.lock:
                    self.result["baseline"] = dict(label="UNKNOWN", occupancy="UNKNOWN", confidence=None,
                                                   reason=f"Baseline model error: {exc}")
        if self.session is not None:
            try:
                self._log_live()
                self.session.error = None
            except Exception as exc:
                self.session.error = f"{type(exc).__name__}: {exc}"

    def _care_action(self, name, body):
        """Manual caregiver protocol, care configuration and experiment ground-truth marks.
        Every operation is an explicit operator/caregiver action recorded in the care
        journal; none of them feed back into any inference or scoring path."""
        if self.mode != "LIVE" or self.sim_live:
            raise ValueError("Care actions need LIVE hardware mode")
        care, t = self.care, self.clock()
        if name == "care_checkin":
            basis = body.get("basis", "manual_ui")
            if basis not in ("manual_ui", "manual_button"):
                raise ValueError("Check-in basis must be manual_ui or manual_button")
            care.request_checkin(t, basis=basis)
            if body.get("confirmed") is True:
                care.confirm(t)  # direct manual check-in: request + explicit confirm
        elif name == "care_confirm":
            care.confirm(t)
        elif name == "care_cancel":
            care.cancel_request(t)
        elif name == "care_checkout":
            care.checkout(t)
        elif name == "care_resident_confirm":
            care.resident_confirm(t, basis="operator")
        elif name == "care_door":
            care.set_door(t, body.get("open") is True)
        elif name == "care_mark":
            out = care.mark_truth(t, body.get("label"), body.get("note", ""))
            # Optional passthrough to the existing session truth-marking (occupancy/activity).
            if self.session is not None and (body.get("occupancy") or body.get("activity")):
                self.session.mark(body.get("occupancy"), body.get("note", ""), t,
                                  activity=body.get("activity"))
            return dict(care_mark=out, state=care.snapshot(t)["state"])
        elif name == "care_doorway":
            dw = {}
            if "enabled" in body:
                dw["enabled"] = bool(body["enabled"])
            limits = dict(persist_s=(1, 15), dev_threshold=(0.5, 20), pass_max_s=(0.5, 10),
                          motion_low=(0.005, 0.5), motion_high=(0.01, 1.0), cooldown_s=(5, 3600))
            for k, (lo, hi) in limits.items():
                if k in body:
                    v = float(body[k])
                    if not lo <= v <= hi:
                        raise ValueError(f"doorway {k} must be within [{lo}, {hi}]")
                    dw[k] = v
            care.apply_config({"doorway": dw})
        elif name == "care_doorway_baseline":
            with self.lock:
                pts = self.window_points(self.clock(), 10_000_000_000).get("csi1", [])
            care.capture_doorway_baseline(t, pts, note=str(body.get("note") or "operator capture")[:200])
        elif name == "care_config":
            care.apply_config({k: body[k] for k in CARE.CONFIG_LIMITS if k in body})
        else:
            raise ValueError(f"Unknown care action {name!r}")
        return self.state()

    def _care_tick(self):
        """Feeds the combined engine's untouched decision into the care layer once per
        tick. The care layer is display/protocol-scoped: nothing it produces is fed back
        into any inference, tracking or scoring path. Active only on real LIVE hardware;
        in REPLAY or SIMULATED_LIVE it records INACTIVE time instead of resident events."""
        with self.lock:
            if self.result is None or self.last_end is None:
                return
            live = self.mode == "LIVE" and not self.sim_live and not self.simulated()
            end = self.last_end
            decision = copy.deepcopy(self.combined_decision or self.result["adaptive"])
            streams = self.live_health(self.clock()) if live else None
            est10 = (self.p9 or {}).get("estimate10") or {}
            zone = est10.get("zone") if isinstance(est10, dict) else None
            if isinstance(zone, dict):
                zone = zone.get("label")
            csi = self.window_points(end, 1_200_000_000).get("csi1") if live else None
        self.care.update(end, decision, streams=streams, location=zone,
                         doorway_packets=csi, live=live)

    def route_decision(self, out, pts, end, mask, engine):
        """Computes the independent Wi-Fi-only and radar-only predictions for this
        tick, caches them for the comparison step, and re-routes the downstream
        decision when the operator selected a single-modality inference mode.

        Combined mode returns the combined engine's decision untouched. Wi-Fi-only
        and radar-only predictions are computed from their designated sensors only
        (phantom_wifi.wifi_only accepts no radar/context; radar_only uses radar
        experts with empty context). An UNKNOWN prediction routes as UNKNOWN,
        never as an empty room.
        """
        # Uses the same simulated evidence window the combined engine just consumed
        # (LOOKBACK_NS covers the feature span), so no second window fetch is needed
        # and all three pipelines decide on identical inputs each tick.
        wifi = W.wifi_only([] if "csi1" in mask else pts.get("csi1", []), end,
                           engine.models["csi1"], engine.csi_variant)
        radar = W.radar_only(pts, end, engine, mask)
        with self.lock:
            self._modality_cache = dict(end=end, wifi=wifi, radar=radar)
            mode = self.inference_mode
        if mode == "combined":
            return out
        selected = wifi if mode == "wifi" else radar
        return W.route_prediction(selected, out, mode)

    def _compare_modalities(self):
        with self.lock:
            if self.result is None or self.last_end == self._comparison_end:
                return
            end, generation, engine = self.last_end, self.generation, self.engine
            mask = set(self.sim["missing"])
            # The combined engine's own decision; result["adaptive"] may already be
            # re-routed to a single modality, so never read it from there.
            combined = copy.deepcopy(self.combined_decision or self.result["adaptive"])
            cache = self._modality_cache
        if cache is not None and cache["end"] == end:
            wifi, radar = cache["wifi"], cache["radar"]
        else:
            # route_decision did not run this tick (e.g. replay seek); compute directly.
            with self.lock:
                raw = self.window_points(end, 30_000_000_000)
                pts = L8.simulate(raw, dict(self.sim))
            wifi = W.wifi_only([] if "csi1" in mask else pts.get("csi1", []), end,
                               engine.models["csi1"], engine.csi_variant)
            radar = W.radar_only(pts, end, engine, mask)
        probs = combined.get("probabilities")
        fusion = W.prediction(None if not probs else [probs[c] for c in A.CLASSES],
                              combined["basis"], combined.get("compute_ms", 0.))
        # Preserve the original combined engine's decisions and benchmark semantics.
        fusion.update(label=combined["label"], occupancy=combined["occupancy"],
                      validation=A.STATUS, sensors=combined.get("available", []))
        with self.lock:
            raw30 = self.window_points(end, 30_000_000_000)
            pts30 = L8.simulate(raw30, dict(self.sim))
        diag = W.diagnostics([] if "csi1" in mask else pts30.get("csi1", []), end, self.wifi_reference)
        with self.lock:
            if generation != self.generation:
                return
            if self._comparison_end is not None and end <= self._comparison_end:
                self.wifi_transitions = W.Transitions()
            wifi["transitions"] = self.wifi_transitions.update(wifi, end)
            # Advisory calibrated display value; never consumed by any decision path.
            wifi["p_occupied_calibrated"] = FQ.predict_scalar(self.fusion_calibrator,
                                                              wifi.get("p_occupied"))
            paths = dict(wifi=wifi, radar=radar, combined=fusion)
            known = {k: d["occupancy"] for k, d in paths.items() if d["occupancy"] != "UNKNOWN"}
            occ_disagreement = len(set(known.values())) > 1
            occupied = {k: d["label"] for k, d in paths.items()
                        if d["occupancy"] == "OCCUPIED" and d["label"] not in ("EMPTY", "UNKNOWN")}
            act_disagreement = not occ_disagreement and len(set(occupied.values())) > 1
            disagreement = occ_disagreement or act_disagreement
            detail = None
            if occ_disagreement:
                detail = "occupancy: " + ", ".join(f"{k}={v}" for k, v in sorted(known.items()))
            elif act_disagreement:
                detail = "activity: " + ", ".join(f"{k}={v}" for k, v in sorted(occupied.items()))
            state_key = (occ_disagreement, act_disagreement, detail)
            if disagreement and state_key != self._disagreement_state:
                self.disagreement_events.appendleft(dict(
                    t_ns=end, kind="OCCUPANCY" if occ_disagreement else "ACTIVITY",
                    detail=detail, active_mode=self.inference_mode))
            self._disagreement_state = state_key if disagreement else None
            self.decision_history.append(dict(
                t=end, active=self.inference_mode, disagreement=disagreement,
                **{k: dict(occupancy=d["occupancy"], label=d["label"],
                           p_occupied=d.get("p_occupied"), confidence=d.get("confidence"),
                           **({"p_occupied_calibrated": d.get("p_occupied_calibrated")}
                              if k == "wifi" else {}),
                           uncertain=d.get("uncertain"), compute_ms=d.get("compute_ms"))
                   for k, d in paths.items()}))
            self.comparison = dict(t_ns=end, predictions=paths, disagreement=disagreement,
                                   disagreement_kind="OCCUPANCY" if occ_disagreement else
                                   ("ACTIVITY" if act_disagreement else None),
                                   disagreement_detail=detail,
                                   active_mode=self.inference_mode,
                                   confidence_basis="Uncalibrated model probabilities, not measured accuracy")
            self.wifi_diagnostics = diag
            if diag.get("available"):
                self.signal_history.append(dict(
                    t=end, motion_index=diag.get("motion_index"), rate_hz=diag.get("rate_hz"),
                    observed_hz=diag.get("observed_hz"),
                    gap_fraction=diag.get("sequence_gap_fraction"),
                    change_db=diag.get("environmental_change_db")))
            if self.wifi_calibration and self.mode == "LIVE" and not self.simulated() and not self.sim_live:
                previous = self.wifi_calibration.state
                self.wifi_calibration.update(raw30.get("csi1", []), end)
                if previous != "COMPLETE" and self.wifi_calibration.state == "COMPLETE":
                    from phantom_recording import write_new
                    ref = dict(self.wifi_calibration.reference, environment=self.environment["id"])
                    folder = self.data/"wifi-calibration"
                    folder.mkdir(parents=True, exist_ok=True)
                    write_new(folder/f"empty-{end}.json", ref)
                    self.wifi_reference = ref
            self._comparison_end = end

    def _load_cnn(self):
        cnn_dir = HERE / "experiments" / "phase7-prelim-20261128" / "run-02" / "models" / "dual_radar-cnn"
        if not (cnn_dir / "checkpoint.json").is_file():
            return
        try:
            import torch
            self.cnn_meta = json.loads((cnn_dir / "checkpoint.json").read_text())
            weights = torch.load(cnn_dir / "weights.pt", map_location="cpu", weights_only=True)
            self.cnn_weights = weights
            model = cnn_model(self.cnn_meta["input_shape"][0], len(self.cnn_meta["classes"]))
            model.load_state_dict(weights)
            model.eval()
            self.cnn_model = model
        except Exception as exc:
            self.cnn_error = str(exc)

    def _load_dual_radar_rf(self):
        rf_path = HERE / "experiments" / "phase7-prelim-20261128" / "run-02" / "models" / "dual_radar-rf" / "forest.joblib"
        if rf_path.is_file():
            try:
                import joblib
                self.dual_radar_rf = joblib.load(rf_path)
            except Exception:
                self.dual_radar_rf = None

    def _load_benchmarks(self):
        """Loads actual evaluation metrics from Phase 7, 8, 9, 10."""
        b = {}
        # Phase 7
        p7_path = HERE / "experiments" / "phase7-prelim-20261128" / "run-02" / "results.json"
        if p7_path.is_file():
            try:
                d = json.loads(p7_path.read_text())
                b["phase7"] = {
                    "selection": d.get("selection", {}),
                    "reports": [
                        {
                            "name": r["name"],
                            "modality": r["modality"],
                            "family": r["family"],
                            "macro_f1": round(r["window_metrics"]["macro_f1"], 3),
                            "accuracy": round(r["window_metrics"]["accuracy"], 3),
                            "occupancy_accuracy": round(r["occupancy_metrics"]["accuracy"], 3),
                            "trial_macro_f1": round(r["trial_metrics"]["macro_f1"], 3),
                            "latency_ms": round(r["latency"]["end_to_end_median_ms"], 2),
                            "selectable": r.get("selectable", True),
                        }
                        for r in d.get("reports", [])
                    ],
                }
            except Exception:
                pass

        # Phase 8
        p8_path = HERE / "experiments" / "phase8-adaptive-20261128" / "run-01" / "results.json"
        if p8_path.is_file():
            try:
                d = json.loads(p8_path.read_text())
                b["phase8"] = {
                    "latency": d.get("latency", {}),
                    "csi_variant": d.get("csi_variant_selection", {}).get("selected"),
                    "static_scenarios": [
                        {
                            "scenario": k,
                            "simulated": v.get("simulated", False),
                            "description": d.get("scenarios", {}).get(k, {}).get("description", k),
                            "adaptive_macro_f1": round(v.get("adaptive", {}).get("macro_f1", 0.0), 3),
                            "adaptive_false_empty": round(v.get("adaptive", {}).get("false_empty_rate", 0.0), 3),
                            "dual_cnn_macro_f1": round(v.get("p7_dual_cnn", {}).get("macro_f1", 0.0), 3),
                            "dual_cnn_false_empty": round(v.get("p7_dual_cnn", {}).get("false_empty_rate", 0.0), 3),
                        }
                        for k, v in d.get("static", {}).items()
                    ],
                }
            except Exception:
                pass

        # Phase 9
        p9_path = HERE / "experiments" / "phase9-intelligence-20261129" / "run-01" / "evaluation.json"
        if p9_path.is_file():
            try:
                d = json.loads(p9_path.read_text())
                b["phase9"] = {
                    "runtime": d.get("runtime", {}),
                    "steady_trials_spurious_events": d.get("scenarios", {}).get("recorded", {}).get("steady_trials_spurious_events", 0),
                    "tampers": [
                        {
                            "tamper": k,
                            "detected": v.get("labeled_simulated", True),
                            "false_occupancy_changes": v.get("occupancy_changed_instants", 0),
                        }
                        for k, v in d.get("tamper", {}).items()
                    ],
                }
            except Exception:
                pass

        # Phase 10
        p10_path = HERE / "experiments" / "phase10-spatial-20261129" / "run-01" / "evaluation.json"
        if p10_path.is_file():
            try:
                d = json.loads(p10_path.read_text())
                b["phase10"] = {
                    "pooled": d.get("pooled", {}),
                    "runtime": d.get("runtime", {}),
                    "headline": "Spatial Stabilization reduced pooled still zone changes from 43.8/min to 0.0/min while bounding 80% credible area to 1.3 m².",
                }
            except Exception:
                pass

        return b

    def set_replay(self, recording_id, speed):
        """Extended set_replay accepting speeds in SPEEDS."""
        if recording_id not in self.trials:
            raise ValueError(f"Unknown recorded trial: {recording_id}")
        if float(speed) not in SPEEDS:
            raise ValueError(f"Unsupported replay speed: {speed}; must be in {SPEEDS}")
        trial = self.trials[recording_id]
        name = L8.model_set_for(trial)
        if name not in self.engines:
            raise ValueError("Replay experts unavailable: " + name)
        self.mode = "REPLAY"
        self.engine = self.engines[name]
        if self.sim["blind"] and trial["block"] not in self.empties:
            self.sim["blind"] = None
        self.replay = dict(
            trial=trial,
            model_set=name,
            speed=float(speed),
            paused=False,
            anchor=self.clock(),
            offset=0,
            cycle=0,
            previous=None,
        )
        self.prepare_replay()
        self.reset()

    def seek_replay(self, position_s):
        """Seeks replay timeline to position_s seconds from trial start."""
        if not self.replay:
            raise ValueError("Seek applies only in REPLAY mode")
        trial = self.replay["trial"]
        dur = trial["duration_s"]
        pos = max(0.0, min(float(position_s), dur - 0.1))
        self.replay["offset"] = int(pos * 1e9)
        self.replay["anchor"] = self.clock()
        self.reset()

    def restart_replay(self):
        """Restarts replay from trial start."""
        if not self.replay:
            raise ValueError("Restart applies only in REPLAY mode")
        self.replay["offset"] = 0
        self.replay["anchor"] = self.clock()
        self.replay["cycle"] = 0
        self.reset()

    def set_speed(self, speed):
        """Smoothly adjusts replay speed without jumping timeline."""
        if not self.replay:
            raise ValueError("Speed applies only in REPLAY mode")
        s = float(speed)
        if s not in SPEEDS:
            raise ValueError(f"Speed must be in {SPEEDS}")
        r = self.replay
        if not r["paused"]:
            r["offset"] += int((self.clock() - r["anchor"]) * r["speed"])
            r["anchor"] = self.clock()
        r["speed"] = s

    def _trial_conductor(self):
        """Lazy TrialConductor: default prioritized sequence, collector health gate."""
        if self.trial_conductor is None:
            if not self.trials_dir:
                raise ValueError("Trial collection not configured (launch with --trials-dir)")
            self.trial_conductor = PT.TrialConductor(
                str(self.trials_dir),
                sequence=PT.default_sequence(),
                health_fn=lambda: PT.default_health(f"{self.collector_url}/api/state"),
                cue_fn=PT.default_cue,
                countdown_s=5.0)
        return self.trial_conductor

    def _trial_action(self, op, body):
        tc = self._trial_conductor()
        if op == "state":
            return {"trials": tc.state()}
        if op == "setup":
            return {"trials": tc.setup(
                room=body.get("room", ""),
                participants=body.get("participants"),
                sensor_positions=body.get("sensor_positions", ""),
                acquisition_dir=body.get("acquisition_dir", ""),
                environment_notes=body.get("notes", ""))}
        if op == "start":
            return {"trials": tc.start()}
        if op == "stop":
            return {"trials": tc.stop(notes=body.get("notes", ""))}
        if op == "skip":
            return {"trials": tc.skip(reason=body.get("reason", ""))}
        if op == "repeat":
            return {"trials": tc.repeat()}
        if op == "select":
            return {"trials": tc.select(body.get("trial_id"))}
        raise ValueError(f"Unknown trial operation {op!r}")

    # ------------------------------------------------------------- HDI workspace
    def _hdi_conductor(self):
        if self.hdi_conductor is None:
            self.hdi_dir.mkdir(parents=True, exist_ok=True)
            self.hdi_conductor = HDI.HDIConductor(
                str(self.hdi_dir),
                health_fn=lambda: PT.default_health(f"{self.collector_url}/api/state"),
                cue_fn=PT.default_cue, countdown_s=5.0, auto_stop=True)
        return self.hdi_conductor

    def _hdi_registry(self):
        if self.hdi_registry is None:
            self.hdi_dir.mkdir(parents=True, exist_ok=True)
            self.hdi_registry = DREG.DeviceRegistry(str(self.hdi_dir / "devices.json"))
        return self.hdi_registry

    def _hdi_room(self):
        if self.hdi_room is None:
            path = self.hdi_dir / "room.json"
            if path.exists():
                self.hdi_room = HROOM.HDIRoom.load(str(path))
            else:
                self.hdi_room = HROOM.classroom_default()
        return self.hdi_room

    def _hdi_state(self):
        """Full workspace snapshot for /api/hdi/state."""
        hc = self._hdi_conductor()
        room = self._hdi_room()
        st = hc.state()
        st["readiness"] = hc.readiness(
            registry=self._hdi_registry(),
            room_ok=bool(room.zones and room.sensors))
        st["registry"] = self._hdi_registry().state()
        st["plan_blocks"] = [{
            "block": bk, "title": HPLAN.plan()["blocks"][bk]["title"],
            "n_trials": len(HPLAN.plan()["blocks"][bk]["trials"]),
            "note": HPLAN.plan()["blocks"][bk].get("note")}
            for bk in "ABCDEFG"]
        st["room"] = {"width_m": room.width_m, "length_m": room.length_m,
                      "sensors": room.sensors,
                      "zones": [{"name": z.name,
                                 "label": HROOM.ZONE_LABELS.get(z.name, z.name),
                                 "polygon": [list(p) for p in z.polygon]}
                                for z in room.zones]}
        st["compat_protocol"] = DREG.compatibility_check_protocol()
        st["done"] = [{"trial_id": r["trial_id"], "status": r.get("status"),
                       "split": r.get("split"), "blind": r.get("blind", False),
                       "sealed": r.get("sealed", True),
                       "duration_actual_s": r.get("duration_actual_s"),
                       "n_annotations": len(r.get("annotations") or [])}
                      for r in hc.done]
        st["e_pending"] = [{"trial_id": t["trial_id"],
                            "duration_s": t.get("duration_s"),
                            "instruction": t.get("instruction")}
                           for t in hc.e_phases]
        return st

    def _hdi_action(self, op, body):
        hc = self._hdi_conductor()
        reg = self._hdi_registry()
        if op == "state":
            return {"hdi": self._hdi_state()}
        if op == "plan":
            return {"hdi_plan": HPLAN.plan()}
        if op == "setup":
            kw = {}
            if "room" in body:
                kw["room"] = body["room"]
            if "participants" in body:
                kw["participants"] = body["participants"]
            if "environment_notes" in body:
                kw["environment_notes"] = body["environment_notes"]
            if "acquisition_dir" in body:
                kw["acquisition_dir"] = body["acquisition_dir"]
            kw["sensors"] = [s["sensor_id"] for s in self._hdi_room().sensors]
            kw["registry_summary"] = reg.state()["n_enrolled"]
            return {"hdi": hc.setup(**kw)}
        if op == "room":
            room = self._hdi_room()
            if "width_m" in body:
                room.width_m = float(body["width_m"])
                room.length_m = float(body["length_m"])
            for s in body.get("sensors", []):
                sid = s["sensor_id"]
                existing = {x["sensor_id"]: x for x in room.sensors}
                if sid in existing:
                    existing[sid].update({k: s[k] for k in
                                          ("x", "y", "z", "facing_deg") if k in s})
                else:
                    room.add_sensor(sid, s["kind"], s["x"], s["y"],
                                    z=s.get("z", 1.0),
                                    facing_deg=s.get("facing_deg", 0.0),
                                    role=s.get("role"))
            for z in body.get("zones", []):
                if z["name"] not in room.zone_names():
                    room.add_zone(z["name"], z["polygon"], label=z.get("label"))
            room.save(str(self.hdi_dir / "room.json"))
            return {"hdi": self._hdi_state()}
        if op == "coverage":
            room = self._hdi_room()
            links = [(t["sensor_id"], r["sensor_id"])
                     for t in room.sensors if t.get("role") == "tx"
                     for r in room.sensors if r.get("role") == "rx"]
            return {"coverage": room.zone_coverage(links)}
        if op == "enroll":
            return {"device": reg.enroll(body.get("device_id"),
                                         body.get("device_type"),
                                         consent=body.get("consent", False),
                                         notes=body.get("notes", ""))}
        if op == "compat":
            return {"device": reg.set_compatibility(
                body.get("device_id"), body.get("status"),
                method=body.get("method"), detail=body.get("detail"))}
        if op == "unenroll":
            return {"device": reg.unenroll(body.get("device_id"))}
        if op == "select":
            return {"hdi": hc.select(body.get("trial_id"))}
        if op == "start":
            return {"hdi": hc.start(override_health=body.get("override_health", False))}
        if op == "pause":
            return {"hdi": hc.pause()}
        if op == "resume":
            return {"hdi": hc.resume()}
        if op == "stop":
            return {"hdi": hc.stop(notes=body.get("notes", ""))}
        if op == "abort":
            return {"hdi": hc.abort(reason=body.get("reason", ""))}
        if op == "skip":
            return {"hdi": hc.skip(reason=body.get("reason", ""))}
        if op == "repeat":
            return {"hdi": hc.repeat()}
        if op == "annotate":
            return {"hdi": hc.annotate(body.get("kind"), body.get("detail", ""))}
        if op == "truth":
            return {"hdi": hc.confirm_truth(**(body.get("fields") or {}))}
        if op == "reveal":
            rec = hc.reveal(body.get("trial_id"))
            if self.blind_session is not None:
                pass  # reveal logging is handled by the blind-replay flow
            return {"hdi_reveal": {"trial_id": rec["trial_id"],
                                   "revealed_utc": rec["revealed_utc"],
                                   "truth": rec.get("truth", {})}}
        raise ValueError(f"Unknown hdi operation {op!r}")

    def action(self, name, body):
        with self.lock:
            if name == "blind_reveal":
                if self.blind_session is None:
                    raise ValueError("Blind replay is not active "
                                     "(start the studio with --blind-replay)")
                if self.blind_session.revealed:
                    raise ValueError("This blind session was already revealed")
                def truth(tid):
                    t = self.trials.get(tid)
                    if not t:
                        return None
                    return t.get("activity") or t.get("kind")
                result = self.blind_session.reveal(truth)
                return {"blind_reveal": result}
            if name == "wifi_empty_reference":
                if (self.mode != "LIVE" or self.sim_live or self.simulated() or not self.data
                        or body.get("confirmed_empty") is not True):
                    raise ValueError("Requires live hardware, environment storage and operator empty-room confirmation")
                if self.wifi_calibration and self.wifi_calibration.state not in ("COMPLETE", "FAILED"):
                    raise ValueError("An empty reference is already in progress")
                self.wifi_calibration = W.EmptyReference(self.clock())
                return self.state()
            if name in ("mode", "simulation", "sim_live_start") and self.session and self.session.truth:
                self.session.mark(None, "Ground truth cleared on source or simulation change", self.clock())
            if name == "sensing_mode":
                # Advisory/display-scoped only: selects which workspace panel and metrics
                # are emphasized. This deliberately does NOT change inference_mode or any
                # part of the live prediction pipeline (see SM.ADVISORY_NOTE).
                mode_id = body.get("mode")
                if mode_id not in SM.REGISTRY:
                    raise ValueError(f"Sensing mode must be one of {sorted(SM.REGISTRY)}")
                self.sensing_mode = mode_id
                if self.data:
                    SM.save_selection(self.data, mode_id)
                return self.state()
            if name == "inference_mode":
                choice = body.get("mode")
                if choice not in W.MODES:
                    raise ValueError("Inference mode must be wifi, radar or combined")
                self.inference_mode = choice
                return self.state()
            if name == "truth":
                if self.session is None:
                    raise ValueError("Ground-truth marking needs LIVE hardware mode")
                self.session.mark(body.get("occupancy"), body.get("note", ""), self.clock(),
                                  activity=body.get("activity"))
                return self.state()
            if name.startswith("care_"):
                return self._care_action(name, body)
            if name == "seek":
                pos = body.get("position_s", body.get("offset_s", 0.0))
                self.seek_replay(pos)
                return self.state()
            elif name == "restart":
                self.restart_replay()
                return self.state()
            elif name == "speed":
                self.set_speed(body.get("speed", 1.0))
                return self.state()
            elif name == "play":
                if self.replay and self.replay["paused"]:
                    self.replay["anchor"] = self.clock()
                    self.replay["paused"] = False
                return self.state()
            elif name == "pause":
                if self.replay:
                    p = body.get("paused", not self.replay["paused"])
                    if p and not self.replay["paused"]:
                        self.replay["offset"] += int((self.clock() - self.replay["anchor"]) * self.replay["speed"])
                    elif not p and self.replay["paused"]:
                        self.replay["anchor"] = self.clock()
                    self.replay["paused"] = bool(p)
                return self.state()
            elif name == "mode":
                m = body.get("mode")
                if m == "REPLAY":
                    if self.sim_live:
                        self.stop_sim_live(to_replay=False)
                    t = body.get("trial", self.replay["trial"]["recording_id"] if self.replay else self.default_trial())
                    sp = body.get("speed", 1.0)
                    self.set_replay(t, sp)
                elif m in ("SIM_LIVE", "SIMULATED_LIVE"):
                    t = body.get("trial", self.replay["trial"]["recording_id"] if self.replay else self.default_trial())
                    sp = body.get("speed", 1.0)
                    drop = body.get("drop_windows")
                    self.start_sim_live(t, sp, drop)
                elif m == "LIVE":
                    if self.sim_live:
                        self.stop_sim_live(to_replay=False)
                    self.set_live()
                else:
                    raise ValueError("Mode must be LIVE, SIM_LIVE or REPLAY")
                return self.state()
            elif name in ("sim_live_start", "start_sim_live"):
                t = body.get("trial", self.replay["trial"]["recording_id"] if self.replay else self.default_trial())
                sp = body.get("speed", 1.0)
                drop = body.get("drop_windows")
                return self.start_sim_live(t, sp, drop)
            elif name in ("sim_live_stop", "stop_sim_live"):
                return self.stop_sim_live(to_replay=body.get("to_replay", True))
            elif name in ("simulation", "simulate"):
                missing = body.get("missing", [])
                drop = float(body.get("csi_drop", body.get("csi_drop_prob", 0.0)))
                blind = body.get("blind") or None
                super().action("simulate", {"missing": missing, "csi_drop": drop, "blind": blind})
                return self.state()
            elif name == "free_movement":
                if self.activity is None:
                    raise ValueError("Activity engine unavailable: " + str(self.activity_error))
                return self.activity.set_free_movement(body.get("enabled", True))
            elif name == "activity_events":
                if self.activity is None:
                    raise ValueError("Activity engine unavailable")
                return {"events": self.activity.recorder.list()}
            elif name == "activity_label":
                if self.activity is None:
                    raise ValueError("Activity engine unavailable")
                meta = self.activity.label_event(body.get("event_id"), body.get("label"),
                                                 body.get("group"))
                if meta is None:
                    raise ValueError("Unknown event_id")
                return meta
            elif name == "activity_group":
                if self.activity is None:
                    raise ValueError("Activity engine unavailable")
                meta = self.activity.group_event(body.get("event_id"), body.get("group"))
                if meta is None:
                    raise ValueError("Unknown event_id")
                return meta
            elif name == "activity_candidate_train":
                if self.activity is None:
                    raise ValueError("Activity engine unavailable")
                import phantom_activity_learn as LEARN
                return LEARN.train_candidate(
                    str(HERE / "models" / "activity-v1"),
                    str(HERE / "experiments" / "overnight-20261201" / "dataset" / "dataset-meta.json"),
                    str(HERE / "experiments" / "overnight-20261201" / "dataset" / "dataset.npz"),
                    self.activity.recorder.folder,
                    note=body.get("note"))
            elif name == "activity_candidates":
                import phantom_activity_learn as LEARN
                return {"candidates": LEARN.list_candidates()}
            elif name == "activity_candidate_decide":
                import phantom_activity_learn as LEARN
                return LEARN.decide_candidate(body.get("candidate_id"), body.get("decision"))
            elif name in ("simulation_clear", "simulate_clear"):
                super().action("simulate", {"missing": [], "csi_drop": 0.0, "blind": None})
                return self.state()
            elif name == "room_default":
                super().action("room", {"default": True})
                return self.state()
            elif name == "calibrate_start":
                super().action("calibrate", {"room_empty": body.get("empty", True), "placement_final": body.get("placed", True)})
                return self.state()
            elif name == "calibrate_accept":
                super().action("calibration", {"decision": "accept"})
                return self.state()
            elif name == "calibrate_cancel":
                super().action("calibration", {"decision": "cancel"})
                return self.state()
            elif name == "timescale":
                super().action("automation", {"timescale": body.get("timescale")})
                return self.state()
            elif name == "analytics_reset":
                self.reset()
                return self.state()
            elif name == "modular_adapt":
                room = body.get("room", self.room.room)
                res = self.modular_mgr.update_room(room)
                return {"status": "ok", "result": res}
            elif name == "failure_experiment":
                # Run (or return cached) a repeatable sensor-failure experiment with quantified degradation.
                failure_type = body.get("failure_type")
                severity = float(body.get("severity", 0.5))
                if not failure_type:
                    raise ValueError("Send failure_type (one of: " + ", ".join(B.FAILURE_TYPES) + ")")
                key = f"{failure_type}@{round(severity, 3)}"
                if key not in self.failure_experiments:
                    self.failure_experiments[key] = B.run_failure_experiment(self, failure_type, severity)
                return self.failure_experiments[key]
            elif name == "uncertainty_report":
                # Run (or return cached) the offline AI reliability & uncertainty analysis.
                if self.uncertainty_report is None:
                    self.uncertainty_report = U.run_uncertainty_report(self)
                return self.uncertainty_report
            elif name.startswith("trial_"):
                return self._trial_action(name[len("trial_"):], body)
            elif name.startswith("hdi_"):
                return self._hdi_action(name[len("hdi_"):], body)
            elif name.startswith("classroom_"):
                return self._classroom_action(name[len("classroom_"):], body)
            else:
                return super().action(name, body)

    # ---------------------------------------------------------- classroom
    def _classroom_service(self):
        """Lazy ClassroomService: real recorded CSI + simulated device layer."""
        if self._classroom_svc is None:
            import classroom_proto
            self._classroom_svc = classroom_proto.ClassroomService()
            self._classroom_svc.set_scenario("empty")
        return self._classroom_svc

    def classroom_state(self, step=False):
        svc = self._classroom_service()
        if step:
            svc.playing = True
            return svc.step()
        return svc.state()

    def _classroom_action(self, op, body):
        svc = self._classroom_service()
        if op == "scenario":
            return svc.set_scenario(str(body.get("name", "empty")))
        if op == "step":
            return svc.step()
        if op == "device":
            return svc.device_control(str(body.get("id")), str(body.get("action")),
                                      value=body.get("value"), x=body.get("x"),
                                      y=body.get("y"))
        if op == "mode":
            journal = body.get("journal")
            if not journal and str(body.get("mode")) == "live":
                journal = self._classroom_live_journal()
            return svc.set_mode(str(body.get("mode")), journal_path=journal)
        if op == "heartbeat":
            return svc.heartbeat(str(body.get("id")), dtype=body.get("type"),
                                 ip=body.get("_client_ip"),
                                 enroll=bool(body.get("enroll")))
        if op == "mark":
            return svc.mark_truth(str(body.get("label")))
        return {"error": f"unknown classroom action {op!r}"}

    @staticmethod
    def _classroom_live_journal():
        """Active wireless acquisition's CSI journal (stamped by the collector)."""
        profile = HERE / "environments" / "classroom" / "profile.json"
        acq = json.loads(profile.read_text()).get("active_acquisition")
        if not acq:
            raise FileNotFoundError("no active acquisition in classroom profile")
        journal = HERE / acq / "radar2" / "events.jsonl"
        return str(journal)

    def explain(self):
        """Computes comprehensive deep explainability metrics for current decision window."""
        with self.lock:
            now = self.now()
            if self.mode == "LIVE":
                end = (now // A.STEP_NS - 1) * A.STEP_NS
            else:
                start = self.replay["trial"]["start_ns"]
                end = start + (now - start) // A.STEP_NS * A.STEP_NS
            raw = self.window_points(end, L8.LOOKBACK_NS)
            sim = dict(self.sim)

        pts = L8.simulate(raw, sim)
        mask = set(sim["missing"])
        engine = self.engine

        # 1. Feature extraction
        f_r1, info_r1 = A.radar_features(A.clean(pts.get("radar1", []), end), end)
        f_r2, info_r2 = A.radar_features(A.clean(pts.get("radar2", []), end), end)
        f_csi, info_csi = A.csi_features(A.clean(pts.get("csi1", []), end), end, engine.csi_variant)

        acc = [] if "accelerometer1" in mask else A.clean(pts.get("accelerometer1", []), end)
        light = [] if "light1" in mask else A.clean(pts.get("light1", []), end)
        ctx = A.context_features(acc, light, end, engine.reference, engine.cfg)

        ev = engine.evidence(pts, end, mask)
        decision = engine.decide(ev, "adaptive")

        # 2. Random Forest feature values & importances
        rf_models = engine.models
        rf_data = {}
        for sid, feat, names in [
            ("radar1", f_r1, RADAR_FEATURE_NAMES),
            ("radar2", f_r2, RADAR_FEATURE_NAMES),
            ("csi1", f_csi, CSI_FEATURE_NAMES),
        ]:
            if sid in rf_models and feat is not None:
                model = rf_models[sid]
                imps = model.feature_importances_.tolist()
                vals = feat.tolist()
                top_idx = np.argsort(model.feature_importances_)[::-1][:8].tolist()
                rf_data[sid] = {
                    "available": True,
                    "top_features": [
                        {"name": names[i], "importance": round(imps[i], 4), "value": round(vals[i], 4)}
                        for i in top_idx
                    ],
                    "all_importances": [round(x, 4) for x in imps],
                    "all_values": [round(x, 4) for x in vals],
                    "feature_names": names,
                    "probabilities": {c: round(float(p), 4) for c, p in zip(A.CLASSES, ev["experts"][sid]["p"])}
                    if ev["experts"][sid]["p"] is not None else None,
                }
            else:
                rf_data[sid] = {"available": False, "reason": ev["experts"][sid].get("reason", "No data")}

        # 3. CNN Explanation (Dual-Radar CNN)
        cnn_data = {"available": False}
        if self.cnn_model is not None:
            try:
                import torch
                # Build causal 16-channel x 20-step input tensor for dual radar
                grid_r1 = A.radar_grid(A.clean(pts.get("radar1", []), end), end)
                grid_r2 = A.radar_grid(A.clean(pts.get("radar2", []), end), end)

                if not any(v is None for v in grid_r1) and not any(v is None for v in grid_r2):
                    rows_r1 = [A.channels("radar", v) for v in grid_r1]
                    rows_r2 = [A.channels("radar", v) for v in grid_r2]
                    t1 = np.array(rows_r1, dtype=np.float32).T  # (8, 20)
                    t2 = np.array(rows_r2, dtype=np.float32).T  # (8, 20)
                    tensor = np.concatenate([t1, t2], axis=0)   # (16, 20)

                    # Normalize using Phase 7 preliminary checkpoint mean and scale
                    mean = np.asarray(self.cnn_meta["mean"], dtype=np.float32)[:, None]
                    scale = np.asarray(self.cnn_meta["scale"], dtype=np.float32)[:, None]
                    norm_tensor = np.clip((tensor - mean) / scale, -P7.CLIP, P7.CLIP)

                    tx = torch.tensor(norm_tensor[None, :, :], dtype=torch.float32)

                    # Forward activations
                    c1_out = torch.relu(self.cnn_model[0](tx))     # (1, 16, 20)
                    c2_out = torch.relu(self.cnn_model[2](c1_out)) # (1, 16, 20)
                    pooled = self.cnn_model[4](c2_out).squeeze(-1) # (1, 16)
                    logits = self.cnn_model[6](pooled)             # (1, 3)
                    probs = torch.softmax(logits, dim=1).detach().numpy()[0]

                    # Filter weights
                    conv1_w = self.cnn_weights["0.weight"].numpy()  # (16, 16, 3)
                    conv2_w = self.cnn_weights["2.weight"].numpy()  # (16, 16, 3)

                    cnn_data = {
                        "available": True,
                        "probabilities": {c: round(float(p), 4) for c, p in zip(P7.CLASSES, probs)},
                        "predicted_label": P7.CLASSES[int(np.argmax(probs))],
                        "conv1_feature_maps": c1_out[0].detach().numpy().round(3).tolist(),  # 16 x 20
                        "conv2_feature_maps": c2_out[0].detach().numpy().round(3).tolist(),  # 16 x 20
                        "pooled_vector": pooled[0].detach().numpy().round(3).tolist(),       # 16
                        "conv1_filter_summaries": [
                            {"filter": i, "mean_weight": round(float(conv1_w[i].mean()), 4),
                             "norm": round(float(np.linalg.norm(conv1_w[i])), 4)}
                            for i in range(16)
                        ],
                        "input_shape": list(norm_tensor.shape),
                    }
                else:
                    cnn_data = {"available": False, "reason": "Dual-radar grid has missing or stale steps"}
            except Exception as exc:
                cnn_data = {"available": False, "reason": f"CNN inference error: {exc}"}

        # 4. Exact Fusion Logic Step-by-Step Trace
        trace = []
        trace.append({
            "step": 1,
            "title": "Data Sufficiency Check",
            "detail": f"Radar 1 steps: {info_r1.get('steps', 0)}/20 (req {A.MIN_RADAR_STEPS}); "
                      f"Radar 2 steps: {info_r2.get('steps', 0)}/20 (req {A.MIN_RADAR_STEPS}); "
                      f"CSI packets: {info_csi.get('packets', 0)} (req {A.MIN_CSI_PACKETS}).",
            "passed": bool(ev["experts"]["radar1"]["p"] is not None or ev["experts"]["radar2"]["p"] is not None or ev["experts"]["csi1"]["p"] is not None),
        })

        trace.append({
            "step": 2,
            "title": "Environmental Context Assessment",
            "detail": f"Light state: {ctx['light']['state'] if ctx['light'] else 'N/A'}; "
                      f"Vibration std: {ctx['accelerometer']['vibration_std']:.4f} m/s² (threshold 0.08); "
                      f"Tilt: {ctx['accelerometer']['tilt_deg']:.2f}° (threshold 2.0°)."
                      if ctx['accelerometer'] else "Accelerometer: N/A",
            "flags": ctx["flags"],
        })

        trace.append({
            "step": 3,
            "title": "Expert Independent Predictions",
            "detail": "Each expert outputs probabilities [P(EMPTY), P(STATIONARY), P(WALKING)].",
            "experts": {
                s: {
                    "p_occupied": round(float(1 - ev["experts"][s]["p"][0]), 4) if ev["experts"][s]["p"] is not None else None,
                    "confidence": round(float(np.max(ev["experts"][s]["p"])), 4) if ev["experts"][s]["p"] is not None else None,
                    "label": A.CLASSES[int(np.argmax(ev["experts"][s]["p"]))] if ev["experts"][s]["p"] is not None else "UNAVAILABLE",
                }
                for s in A.EXPERTS
            },
        })

        trace.append({
            "step": 4,
            "title": "Cross-Sensor Disagreement Analysis",
            "detail": f"Radar disagreement: {decision['disagreement']['radars']}; "
                      f"CSI vs Radar disagreement: {decision['disagreement']['csi_vs_radar']}. "
                      f"Coverage rule: person outside one radar's FOV is protected by conservative any-radar union.",
            "disagreement": decision["disagreement"],
        })

        trace.append({
            "step": 5,
            "title": "Decision Level Fusion Synthesis",
            "basis": decision["basis"],
            "strategy": decision["strategy"],
            "reliability": decision["reliability"],
            "final_label": decision["label"],
            "final_occupancy": decision["occupancy"],
            "probabilities": decision["probabilities"],
        })

        return {
            "timestamp_ns": end,
            "rf_experts": rf_data,
            "cnn_model": cnn_data,
            "fusion_trace": trace,
            "explanation_lines": decision["explanation"],
            "reliability": decision["reliability"],
            "decision": decision,
        }

    def multilink_state(self):
        """NEW-I: four-node topology/health snapshot for the /multilink page."""
        if self._multilink_provider is None:
            import phantom_multilink_ui as PMU
            self._multilink_provider = PMU.MultilinkProvider(
                registry_path=self.multilink_registry_path)
        st = super().state()
        return self._multilink_provider.snapshot(
            input_source=st.get("input_source", "REPLAY"),
            is_simulated=bool(st.get("is_simulated")))

    def state(self):
        base = super().state()
        # Add enriched playback and category metadata
        trials_by_category = {
            "EMPTY": [],
            "STATIONARY": [],
            "WALKING": [],
            "ENTRY_EXIT": [],
            "ENVIRONMENT": [],
        }
        for t in self.trials.values():
            act = t["activity"]
            if act in trials_by_category:
                trials_by_category[act].append({
                    "recording_id": t["recording_id"],
                    "activity": t["activity"],
                    "duration_s": t["duration_s"],
                    "block": t["block"],
                    "kind": t["kind"],
                    "notes": t.get("notes", ""),
                })

        base["trials_by_category"] = trials_by_category
        base["supported_speeds"] = list(SPEEDS)
        if self.sim_live:
            base["input_source"] = "SIMULATED_LIVE"
            base["is_simulated"] = True
            now_clock = self.clock()
            base["source"]["streams"] = self.live_health(now_clock)
            base["sim_live"] = dict(
                self.sim_live,
                stats=dict(self.sim_live_feed.stats) if self.sim_live_feed else {},
            )
        else:
            base["input_source"] = "LIVE_HARDWARE" if self.mode == "LIVE" else "REPLAY"
            base["is_simulated"] = bool(self.simulated())
            base["sim_live"] = None
        base["sim_detail"] = dict(missing=list(self.sim.get("missing", [])),
                                  csi_drop=self.sim.get("csi_drop", 0.0),
                                  blind=self.sim.get("blind"),
                                  tamper=(getattr(self, "tamper", None) or {}).get("kind"))
        base["offline_studio_status"] = STATUS
        base["offline_studio_caveat"] = CAVEAT
        base["failure_experiments"] = {k: v for k, v in self.failure_experiments.items()}
        base["failure_experiment_types"] = dict(B.FAILURE_TYPES)
        base["uncertainty_report"] = self.uncertainty_report
        base["live_session"] = self.session.summary(self.clock()) if self.session else None
        # Classroom trial conductor (None until the first trial_* action creates it).
        base["collection_trials"] = self.trial_conductor.state() if self.trial_conductor else None
        if self.activity is not None:
            base["activity"] = self.activity.state()
            base["activity"]["checkpoint"] = self.activity_checkpoint
            if self.activity_error:
                base["activity"]["error"] = self.activity_error
        else:
            base["activity"] = dict(available=False, error=self.activity_error)
        base["trials_configured"] = bool(self.trials_dir)
        base["environment"] = self.environment if self.mode == "LIVE" and not self.sim_live else dict(id="original-room", name="Original-room replay")
        base["inference_mode"] = self.inference_mode
        # Single-resident care layer (controlled research prototype): state machine,
        # caregiver protocol, confirmed-transition timeline, daily totals and the
        # EXPERIMENTAL doorway check-in request detector. Additive: all existing
        # prediction, comparison and diagnostic fields above are unchanged. During
        # caregiver privacy mode the UI suppresses activity detail and resident maps;
        # this diagnostic API still carries full predictions.
        base["care"] = self.care.snapshot(self.clock())
        base["care"]["error"] = self.care_error
        base["comparison"] = self.comparison
        base["selected_decision"] = ((self.comparison or {}).get("predictions") or {}).get(self.inference_mode)
        # Decision routing: which pipeline actually drives tracker/automation/history.
        history = list(self.decision_history)
        base["decision_routing"] = dict(
            active=self.inference_mode,
            modes=list(W.MODES),
            note=("The selected mode is the ACTIVE decision engine: its predictions drive "
                  "tracking, automation, supervisor and history. All three pipelines always "
                  "run for comparison. Wi-Fi-only is experimental; radar-only is a "
                  "degradation mode; combined is the validated default."),
            spatial_provenance=(None if self.inference_mode != "wifi" else
                                "Wi-Fi-only mode: spatial and zone estimates are radar-derived "
                                "and are NOT Wi-Fi localization; they are de-emphasized in the UI."),
        )
        base["decision_history"] = history[-240:]
        base["decision_history_span_s"] = (history[-1]["t"]-history[0]["t"])/1e9 if len(history) > 1 else 0
        base["disagreement_events"] = list(self.disagreement_events)[:20]
        # ADVISORY / EXPERIMENTAL (fusionq-01): calibrator status + rolling fusion-quality
        # indicators. Deployed fusion is unchanged; nothing here re-routes decisions.
        base["fusion_quality"] = dict(
            advisory="ADVISORY / EXPERIMENTAL",
            note=FQ.ADVISORY_NOTE,
            calibrator=self.fusion_calibrator_info,
            reference_ece_corr01=self.fusion_reference_ece,
            rolling_disagreement=FQ.rolling_disagreement_stats(history),
        )
        base["signal_history"] = list(self.signal_history)[-240:]
        # ADVISORY / EXPERIMENTAL (Phase 7 distributed nodes): per-node transport, health,
        # and link status tailed read-only from the acquisition journals. Display only;
        # all wireless fields are None for serial-only recordings. Room layout is an
        # optional operator config in the Studio data dir, surfaced verbatim when present.
        room_layout = None
        layout_path = self.data/"room_layout.json" if self.data else None
        if layout_path is not None and layout_path.is_file():
            try:
                room_layout = json.loads(layout_path.read_text())
                base["room_layout"] = room_layout
            except Exception:
                room_layout = None
        nodes, links = None, None
        if self._nodes_tracker is not None:
            try:
                now_ns = self._nodes_tracker.poll()
                if now_ns is not None:
                    nodes, links = self._nodes_tracker.snapshot(
                        now_ns, room_layout=room_layout, wifi_diag=self.wifi_diagnostics)
            except Exception:
                nodes, links = None, None
        base["nodes"] = nodes
        base["links"] = links
        base["wifi"] = self.wifi_diagnostics
        base["wifi_calibration"] = self.wifi_calibration.summary(self.clock()) if self.wifi_calibration else dict(state="NOT_STARTED")
        base["wifi_research"] = self.wifi_research
        base["wifi_crossroom"] = self.wifi_crossroom
        # Evidence is resolved from results files on disk on every state call.
        base["sensing_modes"] = dict(
            active=self.sensing_mode,
            advisory_only=True,
            note=SM.ADVISORY_NOTE,
            modes=SM.load_registry(HERE),
        )
        # Ph16: blind replay. While active and unrevealed, truth-bearing fields
        # are redacted from this response; predictions stay visible. Recording
        # hooks off the replay trial id changing between polls.
        if self.blind_session is not None:
            if self.mode == "REPLAY" and not self.blind_session.revealed:
                trial = ((self.replay or {}).get("trial") or {})
                tid = trial.get("recording_id") or trial.get("id")
                if tid and tid != self._blind_last_trial:
                    track = base.get("track") or {}
                    pred_occ = track.get("state") in ("ENTERING", "OCCUPIED") \
                        if track.get("state") else None
                    self.blind_session.record(tid, pred_occ)
                    self._blind_last_trial = tid
                import phantom_blind_replay as PBR
                # category keys themselves are truth (activity names)
                total = sum(len(v) for v in
                            (base.get("trials_by_category") or {}).values())
                base["trials_by_category"] = {
                    "[hidden: blind replay]": [{"recording_id": "redacted",
                                                "count": total}]}
                base = PBR.sanitize(base)
            base["blind_replay"] = {
                "active": not self.blind_session.revealed,
                "session_id": self.blind_session.session_id,
                "n_recorded": len(self.blind_session.trials),
                "note": ("Truth redacted until POST /api/blind_reveal; the "
                         "reveal is logged and returns aggregate agreement "
                         "only. Predictions are never ground truth.")}
        # Caregiver privacy mode: suppress detailed individual activity inference and
        # resident spatial estimates across every surface of this diagnostic payload.
        # Basic occupancy, occupancy probabilities and sensor health stay visible.
        if self.care.state == "PRIVACY":
            base = self._privacy_redact_state(base)
        return base

    @staticmethod
    def _privacy_redact_state(base):
        def shrink(p):
            if not p:
                return p
            p = dict(p)
            p["label"] = None
            p["probabilities"] = None
            return p
        base = dict(base, privacy_redacted=True)
        if base.get("decision"):
            d = dict(base["decision"], label=None, probabilities=None)
            d["experts"] = {s: (dict(e, label=None, probabilities=None) if e else e)
                            for s, e in (d.get("experts") or {}).items()}
            d["explanation"] = ["Caregiver privacy mode: detailed activity inference is "
                                "suppressed; basic occupancy and sensor health continue."]
            base["decision"] = d
        if base.get("comparison"):
            base["comparison"] = dict(
                base["comparison"],
                predictions={k: shrink(v) for k, v in
                             (base["comparison"].get("predictions") or {}).items()})
        if base.get("selected_decision"):
            base["selected_decision"] = shrink(base["selected_decision"])
        if base.get("decision_history"):
            rows = []
            for row in base["decision_history"]:
                rows.append({k: (dict(v, label=None) if isinstance(v, dict) and "label" in v else v)
                             for k, v in row.items()})
            base["decision_history"] = rows
        if base.get("history"):
            base["history"] = [dict(h, label=None) for h in base["history"]]
        if base.get("track"):
            base["track"] = dict(base["track"], activity=None)
        if base.get("spatial"):
            base["spatial"] = dict(base["spatial"], estimate=None, stabilized=None,
                                   range_debug=None)
        if base.get("activity"):
            base["activity"] = dict(available=False,
                                    privacy="Caregiver privacy mode: activity intelligence hidden")
        if base.get("anomalies"):
            base["anomalies"] = None
        return base


def app_handler(app: UnifiedApp, token: str, html_path: Path, allow_lan=False):
    """Robust HTTP RequestHandler for the Unified 8-page Application."""
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format, *args):
            # Suppress normal noise
            pass

        def send(self, code, data, content="application/json"):
            raw = data.encode("utf-8") if isinstance(data, str) else encode(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", f"{content}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'self'; script-src 'self' 'nonce-{token}'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(raw)

        def allowed_host(self):
            host = self.headers.get("Host", "").split(":")[0]
            if host in {"127.0.0.1", "localhost", "0.0.0.0"}:
                return True
            # LAN access (e.g. devices on the closed PHANTOM-LOCAL AP) is only
            # accepted when the operator explicitly bound the server to a LAN
            # interface with --bind; the studio token still gates all writes.
            if allow_lan:
                import ipaddress
                try:
                    ip = ipaddress.ip_address(host)
                    return ip.is_private or ip.is_link_local
                except ValueError:
                    return host.endswith(".local")
            return False

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self.allowed_host():
                return self.send(403, {"error": "Invalid Host header"})

            parsed = urlparse(self.path)
            clean_path = parsed.path

            if clean_path in {
                "/", "/index.html", "/app", "/app.html",
                "/command-center", "/spatial", "/sensors", "/explainability",
                "/history", "/environment", "/automation", "/research", "/wifi"
            }:
                try:
                    html = html_path.read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading dashboard HTML: {exc}"})

            if clean_path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return

            if clean_path == "/trials":
                try:
                    html = html_path.with_name("phantom_trials.html").read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading trials page: {exc}"})

            if clean_path == "/api/state":
                return self.send(200, app.state())
            if clean_path == "/multilink":
                try:
                    html = html_path.with_name("phantom_multilink.html").read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading multilink page: {exc}"})
            if clean_path == "/api/multilink/state":
                return self.send(200, app.multilink_state())
            if clean_path == "/hdi":
                try:
                    html = html_path.with_name("phantom_hdi.html").read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading hdi page: {exc}"})
            if clean_path == "/api/hdi/state":
                try:
                    return self.send(200, app._hdi_state())
                except Exception as exc:
                    return self.send(409, {"error": str(exc)})
            if clean_path == "/classroom":
                try:
                    html = html_path.with_name("phantom_classroom.html").read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading classroom page: {exc}"})
            if clean_path == "/classroom-device":
                try:
                    html = html_path.with_name("phantom_classroom_device.html").read_text(encoding="utf-8")
                    return self.send(200, html.replace("__TOKEN__", token), "text/html")
                except Exception as exc:
                    return self.send(500, {"error": f"Failed reading classroom device page: {exc}"})
            if clean_path == "/api/classroom/state":
                try:
                    qs = parse_qs(urlparse(self.path).query)
                    step = qs.get("step", [""])[0] in ("1", "true")
                    return self.send(200, app.classroom_state(step=step))
                except Exception as exc:
                    return self.send(409, {"error": str(exc)})
            if clean_path == "/wifi.js":
                return self.send(200, html_path.with_name("phantom_wifi_ui.js").read_text(), "application/javascript")
            if clean_path in ("/wifi-model-comparison.png", "/wifi-confusion-matrices.png") and app.wifi_research_dir:
                name = "model-comparison.png" if clean_path == "/wifi-model-comparison.png" else "confusion-matrices.png"
                raw = (app.wifi_research_dir/name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if self.command != "HEAD": self.wfile.write(raw)
                return

            if clean_path == "/api/explain":
                return self.send(200, app.explain())

            if clean_path == "/api/benchmarks":
                return self.send(200, app.benchmarks)

            if clean_path == "/api/adapters":
                # Returns real-time simulated modular telemetry frame
                st = app.state()
                track = (st.get("track") if isinstance(st.get("track"), dict) else {}) or {}
                occ = []
                if track.get("state") in ("ENTERING", "OCCUPIED", "EXITING"):
                    radars = (track.get("radars") if isinstance(track.get("radars"), dict) else {}) or {}
                    d1 = radars.get("radar1", {}).get("distance_m", 2.0) if (isinstance(radars.get("radar1"), dict) and radars.get("radar1")) else 2.0
                    occ.append({"x_m": min(d1, 4.0), "y_m": 2.0, "speed_m_s": 0.5})
                frame = app.modular_mgr.generate_simulated_frame(occupants=occ)
                return self.send(200, frame)

            return self.send(404, {"error": f"Not found: {clean_path}"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if not self.allowed_host():
                return self.send(403, {"error": "Invalid Host"})
            if self.headers.get("X-Studio-Token") != token:
                return self.send(403, {"error": "Invalid token"})
            if origin and not (origin == f"http://{host}" or origin.endswith(host)):
                return self.send(403, {"error": "Invalid origin"})

            parsed = urlparse(self.path)
            clean_path = parsed.path

            if not clean_path.startswith("/api/"):
                return self.send(404, {"error": "Invalid API path"})

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 262144 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid payload size")
                body = json.loads(self.rfile.read(length)) if length > 0 else {}
                action_name = clean_path[5:]
                # client ip is recorded for classroom device heartbeats only
                # (proof the device is on the PHANTOM-LOCAL subnet)
                if action_name == "classroom_heartbeat":
                    body["_client_ip"] = self.client_address[0]
                res = app.action(action_name, body)
                return self.send(200, res)
            except Exception as exc:
                return self.send(409, {"error": str(exc)})

    return Handler


def create_app(deployment=None, recordings=None, run=None, history=None, room=None,
               source=None, mode=None, baseline=None, **kw):
    dep = deployment or (HERE / "experiments" / "phase8-adaptive-20261128" / "run-01")
    rec = recordings or (HERE / "recordings" / "phase7" / "P7-S01")
    r9 = run or (HERE / "experiments" / "phase9-intelligence-20261129" / "run-01")
    hist = history or (r9 / "history" / "acquisition-01-history.json")
    return UnifiedApp(dep, rec, r9, hist, room, source=source, mode=mode, baseline=baseline, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deployment", type=Path, default=HERE / "experiments" / "phase8-adaptive-20261128" / "run-01")
    p.add_argument("--recordings", type=Path, default=HERE / "recordings" / "phase7" / "P7-S01")
    p.add_argument("--source", type=Path, help="Running collector acquisition folder (read-only tail)")
    p.add_argument("--mode", choices=("LIVE", "REPLAY"), help="Initial mode (LIVE or REPLAY)")
    p.add_argument("--baseline", type=Path, default=HERE / "experiments" / "phase7-prelim-20261128" / "run-02", help="Phase 7 preliminary baseline model folder")
    p.add_argument("--run", type=Path, default=HERE / "experiments" / "phase9-intelligence-20261129" / "run-01")
    p.add_argument("--history", type=Path, default=HERE / "experiments" / "phase9-intelligence-20261129" / "run-01" / "history" / "acquisition-01-history.json")
    p.add_argument("--room", type=Path)
    p.add_argument("--environment-profile", type=Path, help="Separate environment metadata; does not modify model calibration")
    p.add_argument("--data", type=Path, help="Environment-specific calibration and event storage")
    p.add_argument("--http-port", type=int, default=8776, help="Port to serve the unified studio app")
    p.add_argument("--bind", default="127.0.0.1",
                   help="Bind address (default localhost). Use 0.0.0.0 to also serve "
                        "devices on the LAN/PHANTOM-LOCAL; Host-header validation then "
                        "accepts private/link-local addresses and writes stay token-gated.")
    p.add_argument("--sessions", type=Path, default=HERE / "experiments" / "live-sessions",
                   help="Folder for continuous LIVE decision recordings")
    p.add_argument("--trials-dir", type=Path,
                   help="Classroom trial-conductor session folder (trials.jsonl + manifest.json)")
    p.add_argument("--hdi-dir", type=Path, default=HERE / "recordings" / "hdi",
                   help="HDI workspace folder (hdi-trials.jsonl, devices.json, room.json)")
    p.add_argument("--collector-url", default="http://localhost:8772",
                   help="Collector base URL for the trial health gate")
    p.add_argument("--multilink-registry", default=None,
                   help="NodeRegistry JSON for the four-node /multilink panel "
                        "(NEW-I; panel reports Phase-10-pending when absent)")
    p.add_argument("--activity-bundle", default=None,
                   help="Experimental activity bundle dir (Ph15 selector; "
                        "default keeps the stable models/activity-v1)")
    p.add_argument("--blind-replay", action="store_true",
                   help="Ph16: redact ground truth from API responses during "
                        "REPLAY until an explicit logged /api/blind_reveal")
    args = p.parse_args()

    # If --source not specified, check if active hardware acquisition exists
    source_dir = args.source
    if source_dir is None:
        candidate = HERE / "experiments" / "phase7-recovery-20261128" / "acquisition-03"
        if (candidate / "session.json").is_file():
            source_dir = candidate

    mode = args.mode or ("LIVE" if source_dir else "REPLAY")
    app = create_app(
        deployment=args.deployment,
        recordings=args.recordings,
        run=args.run,
        history=args.history,
        room=args.room,
        source=source_dir,
        mode=mode,
        baseline=args.baseline,
        session_dir=args.sessions,
        environment=json.loads(args.environment_profile.read_text()) if args.environment_profile else None,
        data=args.data,
        trials_dir=args.trials_dir,
        collector_url=args.collector_url,
        hdi_dir=args.hdi_dir,
        multilink_registry=args.multilink_registry,
        activity_bundle=args.activity_bundle,
        blind_replay=args.blind_replay,
    )
    token = secrets.token_hex(24)
    html_file = HERE / "phantom_app.html"

    server = ThreadingHTTPServer(
        (args.bind, args.http_port),
        app_handler(app, token, html_file, allow_lan=(args.bind != "127.0.0.1")))
    server.daemon_threads = True

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    app.launch()
    print(f"PHANTOM Unified Studio: http://127.0.0.1:{args.http_port} (Mode: {app.mode}, Token: {token[:8]}...)", flush=True)
    if args.bind != "127.0.0.1":
        try:
            import subprocess as _sp
            lan_ip = _sp.run(["ipconfig", "getifaddr", "en0"], capture_output=True,
                             text=True, timeout=2).stdout.strip() or None
        except Exception:
            lan_ip = None
        if lan_ip:
            print(f"LAN access enabled: http://{lan_ip}:{args.http_port}/classroom-device "
                  f"(device heartbeats) - writes remain token-gated", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()


if __name__ == "__main__":
    main()
