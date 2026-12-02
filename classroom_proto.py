"""Wi-Fi-only classroom intelligence prototype (hardware-free).

Human side: replays REAL recorded CSI windows from
experiments/overnight-20261201/dataset/dataset.npz through the trained
activity-v1 CSI-only heads (csi:count 0/1/2, csi:cls3, csi:occ). No radar,
BLE, accelerometer or light inputs are used anywhere.

Device side: the dataset contains no device-specific observations, so the
device inventory (3 phones + 3 laptops) runs on SIMULATED heartbeats and
SIMULATED RSSI localization against the four ESP32 positions from
hdi_room.classroom_default(). Every device output carries simulated=True
and is kept strictly separate from the real CSI predictions.

Conventions: predictions are never ground truth; stitched scenario
boundaries are marked; the frozen classroom test partition is never used
(interactive scenarios draw from train trials only).

PHYSICAL LIVE mode (2026-12-02): tails the wireless collector's journal
(HMAC-verified UDP telemetry from the ESP32 TX/RX pair), decodes CSI with
the same CRC-verified decoder as the offline pipeline, and runs the same
HumanModel + tracker on live windows. Replay and ALL simulated inputs are
disabled in live mode. Real device counting uses consenting, enrolled
devices that heartbeat over PHANTOM-LOCAL; device localization is reported
UNAVAILABLE until real multi-receiver RSSI measurements exist.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from phantom_activity_model import ActivityModel
from phantom_classroom_dataset import _decode_csi_z
from phantom_rep_study_classroom import trial_grid, iter_windows
import hdi_room

HERE = Path(__file__).resolve().parent
DATASET = HERE / "experiments" / "overnight-20261201" / "dataset" / "dataset.npz"
META = DATASET.with_name("dataset-meta.json")
MODEL_DIR = HERE / "models" / "activity-v1"

FS = 20.0
WIN_S = 4.0

# ---------------------------------------------------------------- CSI windows


class TrialStream:
    """Replays one recorded trial's CSI as a sequence of 4 s windows.

    Yields dicts with the raw complex window plus timing. Labels are NEVER
    attached to what the classifier sees; truth lives only in the scenario.
    """

    def __init__(self, ds, trial_id):
        self.trial_id = trial_id
        t = ds[f"{trial_id}__csi_t"].astype(np.float64)
        z = ds[f"{trial_id}__csi_z"]
        grid, gz, mask = trial_grid(z, t)
        self.windows = []
        if grid is not None:
            for _, ts, zw in iter_windows(trial_id, grid, gz, mask, WIN_S):
                self.windows.append(dict(t_ns=int(ts), z=zw))
        self.idx = 0

    def __len__(self):
        return len(self.windows)

    def next(self):
        if self.idx >= len(self.windows):
            return None
        w = self.windows[self.idx]
        self.idx += 1
        return w


def load_dataset(path=DATASET):
    return np.load(path, allow_pickle=False)


def load_meta(path=META):
    return json.loads(Path(path).read_text())


def train_trials_by_label(meta):
    """label -> [trial_ids], TRAIN partition only (test stays frozen)."""
    out = {}
    for t in meta["trials"]:
        if t.get("split") != "train":
            continue
        if t["occupant_count"] == 0:
            lab = "empty_room"
        elif t["occupant_count"] == 2:
            lab = t.get("two_person_activity") or "two_person"
        else:
            parts = t.get("participants") or {}
            lab = next(iter(parts.values()), "unknown")
        dur = t["end_mono_ns"] - t["start_mono_ns"]
        out.setdefault(lab, []).append((dur, t["trial_id"]))
    # longest first: short trials yield too few 4 s windows for tracking
    return {k: [tid for _, tid in sorted(v, reverse=True)] for k, v in out.items()}


# ---------------------------------------------------------------- human model


class HumanModel:
    """Thin Wi-Fi-only wrapper over activity-v1 CSI heads (count/cls3/occ)."""

    def __init__(self, folder=MODEL_DIR):
        self.m = ActivityModel.load(str(folder))

    def infer(self, z_window):
        """z_window complex[80,56] on the 20 Hz grid -> prediction dict."""
        csi = self.m.csi_features(z_window).reshape(1, -1)
        X = self.m.b["scalers"]["csi"].transform(csi)
        out = {}
        for head in ("count", "cls3", "occ"):
            h = self.m.b["heads"].get(f"csi:{head}")
            if h is None:
                continue
            pred = str(h.predict(X)[0])
            probs = None
            if hasattr(h, "predict_proba"):
                pr = h.predict_proba(X)[0]
                probs = {str(c): round(float(p), 4) for c, p in zip(h.classes_, pr)}
            out[head] = dict(pred=pred, probs=probs,
                             conf=(max(probs.values()) if probs else None))
        cnt = out.get("count", {})
        return dict(
            count=(int(cnt["pred"]) if cnt.get("pred") is not None else None),
            count_probs=cnt.get("probs"),
            count_conf=cnt.get("conf"),
            cls3=out.get("cls3", {}).get("pred"),
            occ=out.get("occ", {}).get("pred"),
            occ_conf=out.get("occ", {}).get("conf"),
        )


# ---------------------------------------------------------------- tracker


class ClassroomTracker:
    """Temporal occupancy tracker with hysteresis.

    Rules (by design, tested):
    - Vacancy is declared ONLY from sustained high-confidence count==0
      predictions, never from lack of motion (a stationary occupant must not
      be read as absent) and never from missing windows.
    - Count changes require `count_k` consecutive agreeing windows.
    - count drops to a pending 0 emit LAST_PERSON_LEAVING (potential, not
      confirmed) until VACANCY_CONFIRMED.
    """

    UNKNOWN, VACANT, OCCUPIED, VACANCY_PENDING, CONFIRMED_VACANT = (
        "UNKNOWN", "VACANT", "OCCUPIED", "VACANCY_PENDING", "CONFIRMED_VACANT")

    def __init__(self, enter_k=2, vacant_k=4, count_k=2, empty_conf=0.6):
        self.enter_k, self.vacant_k, self.count_k = enter_k, vacant_k, count_k
        self.empty_conf = empty_conf
        self.state = self.UNKNOWN
        self.count = None            # last confirmed count
        self.events = []             # [{event, t, detail}]
        self._occ_run = 0
        self._empty_run = 0
        self._pending_count = None
        self._pending_run = 0
        self.last_departed = None    # event dict when vacancy confirmed after occupancy
        self._ever_occupied = False

    def _emit(self, event, detail=""):
        e = dict(event=event, t=round(time.time(), 2), detail=detail,
                 seq=len(self.events) + 1)
        self.events.append(e)
        return e

    def _set_count(self, c):
        prev = self.count
        self.count = c
        if prev is None:
            return
        if c > prev:
            self._emit("COUNT_UP", f"{prev} -> {c}")
        elif c < prev:
            self._emit("COUNT_DOWN", f"{prev} -> {c}")

    def update(self, est):
        """est: HumanModel.infer() output. Missing/None est -> no vacancy progress."""
        if est is None or est.get("count") is None:
            return None           # missing data is not vacancy evidence
        c = int(est["count"])
        conf = float(est.get("count_conf") or 0.0)
        empty_confident = (c == 0 and conf >= self.empty_conf
                           and (est.get("occ") in (None, "EMPTY")))

        # --- count hysteresis (applies to non-zero targets) ---
        if self.count is None:
            self._set_count(c)
        elif c != self.count:
            if self._pending_count == c:
                self._pending_run += 1
            else:
                self._pending_count, self._pending_run = c, 1
            if c > 0 and self._pending_run >= self.count_k:
                self._set_count(c)
                self._pending_count, self._pending_run = None, 0
        else:
            self._pending_count, self._pending_run = None, 0

        # --- occupancy / vacancy state machine ---
        if c > 0:
            self._empty_run = 0
            self._occ_run += 1
            if self.state in (self.UNKNOWN, self.VACANT, self.CONFIRMED_VACANT,
                              self.VACANCY_PENDING) and self._occ_run >= self.enter_k:
                prev_state = self.state
                self.state = self.OCCUPIED
                self._ever_occupied = True
                if prev_state in (self.VACANT, self.CONFIRMED_VACANT):
                    self._emit("REENTERED", f"count={c}")
                elif prev_state in (self.UNKNOWN, self.VACANCY_PENDING):
                    self._emit("OCCUPIED", f"count={c}")
        elif empty_confident:
            self._occ_run = 0
            self._empty_run += 1
            if self.state == self.OCCUPIED and self._empty_run == 1:
                self.state = self.VACANCY_PENDING
                if (self.count or 0) >= 1:
                    self._emit("LAST_PERSON_LEAVING",
                               "sustained empty predictions pending confirmation")
            if self.state == self.VACANCY_PENDING and self._empty_run >= self.vacant_k:
                self.state = self.CONFIRMED_VACANT
                self._set_count(0)
                self.last_departed = self._emit(
                    "VACANCY_CONFIRMED",
                    f"{self._empty_run} consecutive confident empty windows")
            elif self.state in (self.UNKNOWN, self.VACANT) and self._empty_run >= self.vacant_k:
                self.state = self.CONFIRMED_VACANT if self._ever_occupied else self.VACANT
                if self.state == self.VACANT:
                    self._set_count(0)
        else:
            # low-confidence empty: neither occupancy nor vacancy evidence
            self._occ_run = 0
        return self.snapshot()

    def snapshot(self):
        return dict(state=self.state, count=self.count,
                    events=list(self.events[-50:]),
                    last_person_departed=(self.last_departed is not None
                                          and self.state == self.CONFIRMED_VACANT),
                    vacancy_pending=(self.state == self.VACANCY_PENDING))


# ---------------------------------------------------------------- devices (SIMULATED)


class DeviceSim:
    """Simulated device inventory: heartbeats + RSSI localization.

    Ground truth (presence, position, transmitting) is set by scenarios or
    UI controls. The engine only ever sees simulated per-receiver RSSI;
    outputs are marked simulated=True and never feed the human model.
    """

    PATH_LOSS_N = 2.5
    NOISE_DBM = 2.0
    REF_RSSI_1M = -40.0
    STALE_AFTER_S = 30.0

    def __init__(self, room=None, seed=7):
        self.room = room or hdi_room.classroom_default()
        self.rx = [s for s in self.room.sensors if s["kind"] == "esp32"]
        self.rng = np.random.default_rng(seed)
        self.devices = {}
        for i in range(1, 4):
            self._add(f"phone_{i}", "phone")
        for i in range(1, 4):
            self._add(f"laptop_{i}", "laptop")

    def _add(self, did, dtype):
        self.devices[did] = dict(
            id=did, type=dtype, present=False, transmitting=True,
            x=float(self.rng.uniform(1.5, 6.5)), y=float(self.rng.uniform(1.5, 8.5)),
            last_heartbeat=None, rssi={},   # truth fields: present/x/y
        )

    # -- ground-truth controls (UI/scenario: alter TRUTH, never predictions) --
    def set_present(self, did, present):
        d = self.devices[did]
        d["present"] = bool(present)
        if not present:
            d["rssi"] = {}

    def set_transmitting(self, did, on):
        self.devices[did]["transmitting"] = bool(on)

    def move(self, did, x, y):
        self.devices[did]["x"], self.devices[did]["y"] = float(x), float(y)

    # -- simulated measurement + inference --
    def tick(self, now=None):
        now = now if now is not None else time.time()
        for d in self.devices.values():
            if not (d["present"] and d["transmitting"]):
                continue
            d["last_heartbeat"] = now
            for s in self.rx:
                dist = math.hypot(d["x"] - s["x"], d["y"] - s["y"])
                rssi = (self.REF_RSSI_1M - 10 * self.PATH_LOSS_N * math.log10(max(dist, 0.5))
                        + float(self.rng.normal(0, self.NOISE_DBM)))
                d["rssi"][s["sensor_id"]] = round(rssi, 1)

    def inventory(self, now=None):
        now = now if now is not None else time.time()
        out = []
        for d in self.devices.values():
            seen = d["last_heartbeat"]
            status = ("PRESENT" if seen is not None and now - seen <= self.STALE_AFTER_S
                      else "STALE" if seen is not None else "UNOBSERVED")
            est = self._locate(d) if status == "PRESENT" and d["rssi"] else None
            out.append(dict(id=d["id"], type=d["type"], status=status,
                            last_heartbeat=seen, location=est,
                            simulated=True))
        return out

    def _locate(self, d):
        """Weighted-centroid RSSI localization + strongest-receiver zone."""
        pts, wts = [], []
        for sid, rssi in d["rssi"].items():
            s = next(r for r in self.rx if r["sensor_id"] == sid)
            w = 10 ** (rssi / 20.0)          # linear power weight
            pts.append((s["x"], s["y"], s["sensor_id"]))
            wts.append(w)
        if not pts:
            return None
        w = np.asarray(wts)
        x = float(np.dot([p[0] for p in pts], w) / w.sum())
        y = float(np.dot([p[1] for p in pts], w) / w.sum())
        strongest = pts[int(np.argmax([r for _, r in d["rssi"].items()]))][2]
        spread = float(np.sqrt(np.average((np.array([p[0] for p in pts]) - x) ** 2
                                          + (np.array([p[1] for p in pts]) - y) ** 2,
                                          weights=w)))
        return dict(x=round(x, 2), y=round(y, 2),
                    strongest_receiver=strongest,
                    uncertainty_m=round(max(1.0, spread), 2), simulated=True)

    def counts(self, now=None):
        inv = self.inventory(now)
        present = [d for d in inv if d["status"] == "PRESENT"]
        return dict(phones=sum(1 for d in present if d["type"] == "phone"),
                    laptops=sum(1 for d in present if d["type"] == "laptop"),
                    total=len(present), simulated=True)


# ---------------------------------------------------------------- live CSI (PHYSICAL)


class LiveCsiSource:
    """Tails the wireless collector journal and assembles live 4 s windows.

    The collector journals only HMAC-verified datagrams (bad tags are dropped
    upstream), and every CSI line is re-checked here with the CRC-verified
    decoder shared with the offline pipeline. Bad lines are skipped, never
    inferred. Window = 80 samples on the 20 Hz grid (4 s), emitted every
    2 s (50% hop); a window requires >= 90% grid coverage.
    """

    HOP_S = 2.0
    KEEP = 6000                     # ~5 min at 20 Hz; bounds every poll's cost

    def __init__(self, journal_path):
        self.journal = Path(journal_path)
        self._offset = 0
        self._t = np.empty(0, dtype=np.float64)
        self._z = np.empty((0, 56), dtype=np.complex64)
        self._last_emit_t = None    # center t_ns of the latest emitted window
        self.skipped_bad = 0

    def _append_new(self):
        if not self.journal.is_file():
            return 0
        ts, zs = [], []
        with open(self.journal) as fh:
            fh.seek(self._offset)
            for line in fh:
                if '"csi_packet"' not in line:
                    continue
                try:
                    p = json.loads(line)["payload"]
                    z, _rssi, ok = _decode_csi_z(p.get("raw_hex", ""))
                    if not ok:
                        self.skipped_bad += 1
                        continue
                    t = np.float64(p["host_ns"])
                    if getattr(z, "shape", None) != (56,):
                        self.skipped_bad += 1
                        continue
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    self.skipped_bad += 1
                    continue
                ts.append(t)
                zs.append(z)
            self._offset = fh.tell()
        # Atomic append: t and z grow together or not at all (2026-12-02:
        # a mid-loop exception wedged the live service into permanent
        # np.interp "fp and xp" errors; the page then silently froze).
        if ts:
            self._t = np.concatenate([self._t, np.asarray(ts, dtype=np.float64)])
            self._z = np.vstack([self._z, np.stack(zs)])
        return len(ts)

    def _resync(self):
        """Self-heal a t/z length mismatch (defense in depth)."""
        if len(self._t) != len(self._z):
            n = min(len(self._t), len(self._z))
            self._t, self._z = self._t[:n], self._z[:n]
            self.resyncs = getattr(self, "resyncs", 0) + 1

    def series(self, bins=90, bin_s=1.0):
        """Recent live signal for the dashboard: per-`bin_s` second mean CSI
        amplitude and temporal std (motion intensity), so the operator can
        verify with their own eyes that the input responds to movement.
        Empty bins (gaps) are null, never interpolated into fake content."""
        self._resync()
        if len(self._t) < 40:
            return None
        amp = np.abs(self._z).astype(np.float32)
        t = self._t
        t_end = t[-1]
        t0 = t_end - bins * bin_s * 1e9
        out_amp, out_motion, out_cov = [], [], []
        for b in range(bins):
            a = t0 + b * bin_s * 1e9
            m = (t >= a) & (t < a + bin_s * 1e9)
            cnt = int(m.sum())
            if cnt < 8:                      # <40% of the 20 Hz grid: gap
                out_amp.append(None); out_motion.append(None); out_cov.append(0.0)
                continue
            w = amp[m]
            out_amp.append(round(float(w.mean()), 3))
            out_motion.append(round(float(w.std(axis=0).mean()), 3))
            out_cov.append(round(cnt / (bin_s * FS), 3))
        return dict(bin_s=bin_s, amp=out_amp, motion=out_motion,
                    coverage=out_cov, latest_t_ns=int(t_end))

    def _trim(self):
        if len(self._t) > self.KEEP:
            self._t = self._t[-self.KEEP:]
            self._z = self._z[-self.KEEP:]

    def poll_window(self):
        """Latest complete live-edge window, or None until a hop (2 s) of new
        data exists. LIVE means live: only the newest window is emitted (no
        backlog replay), and the grid is built over the trimmed tail only.
        (2026-12-02: the previous whole-journal re-grid cost ~2 s per poll
        and starved the stepper thread once the journal reached ~1 h.)"""
        self._append_new()
        self._resync()
        self._trim()
        if len(self._t) < 24:
            return None
        grid, gz, mask = trial_grid(self._z, self._t)
        if grid is None:
            return None
        w = int(WIN_S * FS)
        n = len(grid)
        if n < w:
            return None
        s = n - w
        center = grid[s + w // 2]
        if self._last_emit_t is not None and \
                center < self._last_emit_t + self.HOP_S * 1e9:
            return None                      # wait for one hop of new data
        self._last_emit_t = center
        m = mask[s:s + w]
        if m.mean() < 0.9:
            return dict(t_ns=int(center), z=None, rate_hz=0.0,
                        live=True, coverage=float(m.mean()))
        rate = float(w / ((grid[s + w - 1] - grid[s]) / 1e9)) if grid[s + w - 1] > grid[s] else 0.0
        return dict(t_ns=int(center), z=gz[s:s + w],
                    rate_hz=round(rate, 1), live=True,
                    coverage=float(m.mean()))


class LiveDeviceEngine:
    """Real device inventory from consenting, enrolled PHANTOM-LOCAL devices.

    A device is counted only while it actively heartbeats to the studio
    (explicit consent in action) from an address on the PHANTOM-LOCAL
    subnet. Enrollment (type, pseudonymous id) is owner-controlled via the
    device_registry flow. Localization is UNAVAILABLE: no real
    multi-receiver RSSI exists yet, so no positions are reported.
    """

    PRESENT_AFTER_S = 45.0
    STALE_AFTER_S = 180.0

    def __init__(self):
        self._beats = {}   # device_id -> dict(type, ip, first, last, count)
        self._excluded = {}  # ip -> dict(role, last, count) infrastructure heartbeats

    def heartbeat(self, device_id, dtype=None, ip=None, now=None, enroll=False):
        now = now if now is not None else time.time()
        # Infrastructure hosts (ESP32 boards, collector computer) are never
        # user devices unless the owner explicitly enrolls one as a test
        # device (enroll=true from the heartbeat page).
        if ip in INFRA_HOSTS and not enroll:
            e = self._excluded.setdefault(ip, dict(ip=ip,
                                                   role=INFRA_HOSTS[ip], count=0))
            e.update(last=now, attempted_id=device_id)
            e["count"] += 1
            return dict(recorded=False, excluded="infrastructure",
                        role=INFRA_HOSTS[ip], id=device_id, at=now,
                        hint="infrastructure host; re-enroll with enroll=true to "
                             "register it as an explicit test device")
        d = self._beats.setdefault(device_id, dict(
            id=device_id, type=dtype or "unknown", first=now, count=0))
        if dtype and d["type"] == "unknown":
            d["type"] = dtype
        d.update(ip=ip, last=now)
        d["count"] += 1
        if ip in INFRA_HOSTS:
            d["enrolled_infra_test_device"] = True
        return dict(recorded=True, id=device_id, at=now,
                    enrolled_test_device=bool(d.get("enrolled_infra_test_device")))

    def inventory(self, now=None):
        now = now if now is not None else time.time()
        out = []
        for d in self._beats.values():
            age = now - d["last"]
            status = ("PRESENT" if age <= self.PRESENT_AFTER_S
                      else "STALE" if age <= self.STALE_AFTER_S else "UNOBSERVED")
            out.append(dict(id=d["id"], type=d["type"], status=status,
                            last_heartbeat=d["last"], heartbeats=d["count"],
                            ip=d.get("ip"),
                            enrolled_test_device=bool(d.get("enrolled_infra_test_device")),
                            location=None,
                            localization="UNAVAILABLE (no real multi-receiver RSSI)",
                            simulated=False))
        return out

    def excluded(self, now=None):
        """Infrastructure hosts whose heartbeats were refused (visible so the
        exclusion is auditable, never silent)."""
        now = now if now is not None else time.time()
        return [dict(ip=e["ip"], role=e["role"], attempts=e["count"],
                     last_attempt=e.get("last"), attempted_id=e.get("attempted_id"),
                     age_s=round(now - e["last"], 1) if e.get("last") else None)
                for e in self._excluded.values()]

    def counts(self, now=None):
        inv = self.inventory(now)
        present = [d for d in inv if d["status"] == "PRESENT"]
        return dict(phones=sum(1 for d in present if d["type"] == "phone"),
                    laptops=sum(1 for d in present if d["type"] == "laptop"),
                    total=len(present), simulated=False)


# ---------------------------------------------------------------- infrastructure
# PHANTOM-LOCAL static addresses of the sensing infrastructure itself. These
# hosts are never user devices: heartbeats from them are excluded from the
# user-device count unless the owner explicitly enrolls the device as a test
# device (enroll=true from the heartbeat page).
INFRA_HOSTS = {
    "192.168.4.1": "esp32-tx (N1, PHANTOM-LOCAL SoftAP)",
    "192.168.4.2": "esp32-rx (N2, CSI receiver)",
    "192.168.4.7": "esp32-board3 (unknown firmware, PHANTOM_LINKS_V1 telemetry)",
    "192.168.4.10": "collector computer (studio host)",
}


class ZoneEstimator:
    """Preliminary zone-level device location from per-node RSSI vectors.

    Method: inverse-path-loss weighted centroid over the ESP32 node positions
    (weights = (rssi - FLOOR)^2, clamped >=1), then zone lookup in the room
    geometry. The method is implemented and unit-tested; the INPUT is not
    available on the deployed firmware (no board reports third-party RSSI:
    the RX CSI path filters to the TX MAC, verified in
    firmware-experiments/wireless-telemetry-v1/rx/main/app_main.c). With no
    real rssi_by_node vector, estimate() returns None and the UI reports
    UNAVAILABLE instead of fabricating positions.
    """

    FLOOR_DBM = -90.0

    def __init__(self, room):
        esp = [s for s in room.sensors if s["kind"] == "esp32"]
        self.nodes = [(s["sensor_id"], s["x"], s["y"]) for s in esp]
        self._geom, _ = room.to_room_geometry()

    def estimate(self, rssi_by_node):
        """rssi_by_node: {sensor_id: rssi_dbm} -> dict(x, y, zone, method) or
        None when no/one node heard the device (centroid needs >= 2)."""
        if not rssi_by_node:
            return None
        ws = []
        for nid, x, y in self.nodes:
            r = rssi_by_node.get(nid)
            if r is None:
                continue
            w = max(float(r) - self.FLOOR_DBM, 1.0) ** 2
            ws.append((w, x, y))
        if len(ws) < 2:
            return None
        total = sum(w for w, _, _ in ws)
        x = sum(w * x for w, x, _ in ws) / total
        y = sum(w * y for w, _, y in ws) / total
        return dict(x=round(x, 2), y=round(y, 2),
                    zone=self._geom.zone_of(x, y),
                    method="rssi-weighted-centroid", n_nodes=len(ws),
                    simulated=False)


class BoardHealth:
    """Tails the collector journals for per-board health (node_health events)
    and wireless sequence-gap totals. Read-only; never blocks inference."""

    TAIL_BYTES = 262144

    def __init__(self, journal_paths):
        # {"N1": path(radar1), "N2": path(radar2)}
        self.journals = dict(journal_paths)

    def _tail(self, path):
        p = Path(path)
        if not p.is_file():
            return ""
        with open(p, "rb") as fh:
            size = p.stat().st_size
            fh.seek(max(0, size - self.TAIL_BYTES))
            return fh.read().decode("utf-8", "replace")

    def snapshot(self, now_ns=None):
        now_ns = now_ns if now_ns is not None else time.monotonic_ns()
        out = {}
        for node, path in self.journals.items():
            health = None
            gaps_total = 0
            for line in self._tail(path).splitlines():
                if '"node_health"' in line:
                    try:
                        health = json.loads(line)["payload"]
                    except (json.JSONDecodeError, KeyError):
                        continue
                elif '"wireless_sequence_gap"' in line:
                    try:
                        gaps_total = max(gaps_total, int(
                            json.loads(line)["payload"].get("total_gaps", 0)))
                    except (json.JSONDecodeError, KeyError, ValueError):
                        continue
            entry = {"journal": str(path), "wireless_sequence_gaps": gaps_total}
            if health:
                entry.update(
                    heap_free=health.get("heap_free"), heap_min=health.get("heap_min"),
                    uptime_s=health.get("uptime_s"),
                    own_rssi_dbm=health.get("rssi"),
                    csi_drops=health.get("csi_drops"),
                    telemetry_drops=health.get("telemetry_drops"),
                    uart_faults=health.get("uart_faults"),
                    last_seen_age_s=max(0.0, round((now_ns - health["host_ns"]) / 1e9, 1))
                    if health.get("host_ns") else None)
            out[node] = entry
        return out


class Board3Listener:
    """Receives the third board's HMAC-authenticated telemetry on UDP 8792.

    The board at 192.168.4.7 sends PHW1 datagrams (valid HMAC with the
    deployment PSK) carrying PHANTOM_LINKS_V1 records at 2 Hz, but its PHW1
    MAC field is zero-filled and its firmware is NOT in this repository
    (verified 2026-12-02: backups + firmware-experiments have no such build).
    Empirically established (3-min capture, experiments/classroom-proto-20261201/
    board3-capture-8792.jsonl): field1=0 constant; field2 is a monotonic
    counter growing at the TX CSI rate (~19.7/s: the board hears the TX
    broadcasts); field4 is a monotonic counter growing ~40.9/s; field3/field5
    are gauges in [0.17, 0.49]. Exact semantics UNVERIFIED without firmware
    source. It sends NO CSI records, so it cannot feed the model.
    Everything it reports is journaled raw for later firmware identification.
    """

    def __init__(self, journal_path, bind="0.0.0.0", port=8792, key=None,
                 clock=time.monotonic_ns):
        self.journal = Path(journal_path)
        self.bind, self.port = bind, int(port)
        if key is None:
            import phantom_wireless as W
            key = W.key_from_env()
        self.key = key
        self.clock = clock
        self.received = 0
        self.bad = 0
        self.gaps = 0
        self.last_seq = None
        self.last_addr = None
        self.last_record = None
        self.last_seen_ns = None
        self._times = deque(maxlen=240)      # ~2 min at 2 Hz
        self._f2 = deque(maxlen=240)         # (t_ns, field2) for counter rate
        self._stop = threading.Event()
        self._thread = None
        self._sock = None
        self.error = None

    def start(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind((self.bind, self.port))
            self._sock.settimeout(0.5)
        except OSError as exc:
            self.error = f"cannot bind udp:{self.bind}:{self.port}: {exc}"
            self._sock = None
            return self
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="board3-listener")
        self._thread.start()
        return self

    @property
    def bound_port(self):
        return self._sock.getsockname()[1] if self._sock else None

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._sock:
            self._sock.close()

    def _loop(self):
        import phantom_wireless as W
        with open(self.journal, "a") as fh:
            while not self._stop.is_set():
                try:
                    dg, addr = self._sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                now = self.clock()
                try:
                    rec = W.decode(self.key, dg)
                except Exception:
                    self.bad += 1
                    continue
                seq = rec["payload_seq"]
                if self.last_seq is not None and seq > self.last_seq + 1:
                    self.gaps += seq - self.last_seq - 1
                if self.last_seq is None or seq > self.last_seq:
                    self.last_seq = seq
                self.received += 1
                self.last_seen_ns = now
                self.last_addr = addr[0]
                self._times.append(now)
                fields = None
                for line in rec["lines"]:
                    if line.startswith("PHANTOM_LINKS_V1,"):
                        fields = line.split(",")[1:]
                        break
                if fields is not None:
                    self.last_record = fields
                    try:
                        self._f2.append((now, float(fields[1])))
                    except (IndexError, ValueError):
                        pass
                fh.write(json.dumps(dict(
                    wall_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    host_ns=now, addr=addr[0], seq=seq,
                    device_us=rec["device_us"], lines=rec["lines"])) + "\n")
                fh.flush()

    def snapshot(self, now_ns=None):
        now_ns = now_ns if now_ns is not None else self.clock()
        rate = 0.0
        if len(self._times) >= 2:
            span = (self._times[-1] - self._times[0]) / 1e9
            if span > 0:
                rate = (len(self._times) - 1) / span
        f2_rate = None
        if len(self._f2) >= 2:
            (t0, v0), (t1, v1) = self._f2[0], self._f2[-1]
            if t1 > t0:
                f2_rate = round((v1 - v0) / ((t1 - t0) / 1e9), 2)
        return dict(bound=(self._sock is not None), port=self.port,
                    error=self.error, received=self.received, bad=self.bad,
                    sequence_gaps=self.gaps, rate_hz=round(rate, 2),
                    last_addr=self.last_addr,
                    last_seen_age_s=(round((now_ns - self.last_seen_ns) / 1e9, 1)
                                     if self.last_seen_ns else None),
                    last_record_fields=list(self.last_record) if self.last_record else None,
                    tx_counter_rate_per_s=f2_rate,
                    schema_note="PHANTOM_LINKS_V1 semantics UNVERIFIED (firmware not in repo)")


# ---------------------------------------------------------------- scenarios


SCENARIOS = {
    "empty": dict(title="Empty classroom", segments=[("empty_room", None)]),
    "one-enters": dict(title="One person enters",
                       segments=[("entering", None), ("sitting", None)],
                       stitched=True),
    "two-enter": dict(title="Two people enter",
                      segments=[("both_entering", None), ("both_sitting", None)],
                      stitched=True),
    "both-sit-still": dict(title="Both people sit still",
                           segments=[("both_sitting", None)]),
    "one-leaves": dict(title="One person leaves, one stays",
                       segments=[("both_sitting", None), ("one_exits_one_stationary", None),
                                 ("sitting", None)], stitched=True),
    "everyone-leaves": dict(title="Everyone leaves",
                            segments=[("both_exiting", None), ("empty_room", None)],
                            stitched=True),
    "devices-left-behind": dict(title="Everyone leaves, devices stay",
                                segments=[("both_sitting", None), ("both_exiting", None),
                                          ("empty_room", None)],
                                stitched=True, devices_present=True),
}


class ClassroomService:
    """Scenario playback (replay) + physical live mode.

    replay: recorded CSI through the real model + SIMULATED device layer.
    live:   HMAC-verified collector journal through the same model + REAL
            heartbeat-counted devices. Replay and simulated inputs are fully
            disabled in live mode.
    """

    def __init__(self, dataset=DATASET, meta_path=META, model_dir=MODEL_DIR):
        self._dataset_path, self._meta_path, self._model_dir = dataset, meta_path, model_dir
        self._ds = None
        self._model = None
        self.room = hdi_room.classroom_default()
        self.devsim = DeviceSim(self.room)
        self.tracker = ClassroomTracker()
        self.scenario = "empty"
        self.segments = []
        self.seg_idx = 0
        self.stream = None
        self.last_est = None
        self.playing = True
        self._by_label = None
        # live mode
        self.mode = "replay"
        self.live = None                 # LiveCsiSource
        self.live_devices = LiveDeviceEngine()
        self.live_quality = None
        self._pred_fh = None
        self.pred_log_path = None
        self._infer_count = 0            # windows actually inferred this live session
        self._last_pred = None           # dict(t_ns, wall_utc) of latest prediction
        self._lock = threading.RLock()
        self._stepper = None             # background live stepper thread
        # hardware panels (live only)
        self.zone_estimator = ZoneEstimator(self.room)
        self.board_health = None         # BoardHealth
        self.board3 = None               # Board3Listener
        self._board3_journal = None

    # -- lazy loads (keeps studio boot fast) --
    def _ensure(self):
        if self._ds is None:
            self._ds = load_dataset(self._dataset_path)
            self._by_label = train_trials_by_label(load_meta(self._meta_path))
        if self._model is None:
            self._model = HumanModel(self._model_dir)

    def _trial_for(self, label, exclude=()):
        ids = [t for t in (self._by_label.get(label) or []) if t not in exclude]
        return ids[0] if ids else None

    # -- mode --
    def set_mode(self, mode, journal_path=None):
        """Switch replay <-> live. Live requires the collector journal path
        (radar2/events.jsonl of the ACTIVE acquisition); every prediction is
        journaled with timestamps for later physical evaluation."""
        self._ensure()
        if mode == self.mode:
            return self.state()
        if mode == "live":
            if not journal_path or not Path(journal_path).is_file():
                raise FileNotFoundError(
                    f"live mode needs the active collector journal, got {journal_path!r}")
            self.mode = "live"
            self.live = LiveCsiSource(journal_path)
            self.tracker = ClassroomTracker()
            self.last_est = None
            self.playing = True
            out = HERE / "experiments" / "classroom-proto-20261201"
            out.mkdir(parents=True, exist_ok=True)
            self.pred_log_path = out / f"live-predictions-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.jsonl"
            self._pred_fh = open(self.pred_log_path, "a")
            self._log_prediction(dict(event="live_start", journal=str(journal_path)))
            # hardware panels: board health from the collector journals
            # (radar1 = TX telemetry sits next to the radar2 CSI journal),
            # plus our own listener for the third board's 8792 telemetry.
            jp = Path(journal_path)
            radar1 = jp.parent.parent / "radar1" / "events.jsonl"
            self.board_health = BoardHealth({"N1": radar1, "N2": jp})
            self._board3_journal = out / f"board3-telemetry-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.jsonl"
            try:
                self.board3 = Board3Listener(self._board3_journal).start()
            except Exception as exc:                     # never block live mode
                self.board3 = None
                self._log_prediction(dict(event="board3_listener_failed", error=str(exc)))
            # Server-side stepping: physical inference must not depend on a
            # browser tab polling (background tabs throttle timers and froze
            # predictions on 2026-12-02). The thread emits as windows arrive.
            self._stepper = threading.Thread(target=self._step_loop, daemon=True,
                                             name="classroom-live-stepper")
            self._stepper.start()
        else:
            self.mode = "replay"
            stepper, self._stepper = self._stepper, None
            if stepper:
                stepper.join(timeout=2)
            self.live = None
            if self.board3:
                self.board3.stop()
                self.board3 = None
            self.board_health = None
            if self._pred_fh:
                self._log_prediction(dict(event="live_stop"))
                self._pred_fh.close()
                self._pred_fh = None
            self.set_scenario("empty")
        return self.state()

    def _step_loop(self):
        """Drive live inference server-side (~2 Hz poll; emit-on-arrival)."""
        while self.mode == "live" and self._stepper is not None \
                and threading.current_thread() is self._stepper:
            try:
                with self._lock:
                    self._step_live()
            except Exception:
                pass                            # state endpoint surfaces errors
            time.sleep(0.5)

    def _log_prediction(self, rec):
        if self._pred_fh:
            rec = dict(rec)
            rec["wall_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            rec["epoch_s"] = round(time.time(), 3)
            self._pred_fh.write(json.dumps(rec) + "\n")
            self._pred_fh.flush()

    def heartbeat(self, device_id, dtype=None, ip=None, enroll=False):
        """Real enrolled-device heartbeat (PHANTOM-LOCAL). Infrastructure
        hosts are excluded unless enroll=true (explicit test-device enroll)."""
        return self.live_devices.heartbeat(device_id, dtype=dtype, ip=ip,
                                           enroll=enroll)

    def set_scenario(self, name):
        self._ensure()
        if self.mode == "live":
            raise RuntimeError("scenarios are disabled in physical LIVE mode")
        if name not in SCENARIOS:
            raise KeyError(f"unknown scenario {name!r}; choices: {sorted(SCENARIOS)}")
        self.scenario = name
        spec = SCENARIOS[name]
        used, segs = set(), []
        for label, _ in spec["segments"]:
            tid = self._trial_for(label, exclude=used)
            if tid is None:
                raise LookupError(f"no train trial available for label {label!r}")
            used.add(tid)
            segs.append(dict(label=label, trial_id=tid))
        self.segments = segs
        self.seg_idx = 0
        self.stream = None
        self.tracker = ClassroomTracker()
        self.last_est = None
        self.devsim = DeviceSim(self.room)
        if spec.get("devices_present"):
            for did in ("phone_1", "laptop_1"):
                self.devsim.set_present(did, True)
        self.playing = True
        return self.state()

    # -- playback --
    def _next_window(self):
        while self.seg_idx < len(self.segments):
            if self.stream is None:
                seg = self.segments[self.seg_idx]
                self.stream = TrialStream(self._ds, seg["trial_id"])
                if len(self.stream) == 0:
                    self.seg_idx += 1
                    self.stream = None
                    continue
            w = self.stream.next()
            if w is not None:
                return w
            self.seg_idx += 1
            self.stream = None
        return None

    def step(self):
        """Advance one 4 s window (2 s hop). Idempotent when paused/finished."""
        self._ensure()
        with self._lock:
            if self.mode == "live":
                return self._step_live()
            if not self.playing:
                return self.state()
            w = self._next_window()
            if w is None:
                self.playing = False
                return self.state()
            self.last_est = self._model.infer(w["z"])
            self.tracker.update(self.last_est)
            self.devsim.tick()
            return self.state()

    def _step_live(self):
        """Consume the next available live window; no-op when none arrived."""
        w = self.live.poll_window() if self.live else None
        if w is None:
            return self.state()
        self.live_quality = dict(rate_hz=w.get("rate_hz"), coverage=w.get("coverage"),
                                 skipped_bad=self.live.skipped_bad)
        if w.get("z") is None:                # low-coverage window: not vacancy evidence
            self._log_prediction(dict(kind="window_skipped", quality=self.live_quality,
                                      t_ns=w.get("t_ns")))
            return self.state()
        self.last_est = self._model.infer(w["z"])
        snap = self.tracker.update(self.last_est)
        self._infer_count += 1
        self._last_pred = dict(t_ns=w["t_ns"],
                               wall_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               epoch_s=round(time.time(), 3),
                               n=self._infer_count)
        self._log_prediction(dict(
            kind="prediction", t_ns=w["t_ns"], quality=self.live_quality,
            n=self._infer_count,
            count=self.last_est.get("count"), count_probs=self.last_est.get("count_probs"),
            count_conf=self.last_est.get("count_conf"), cls3=self.last_est.get("cls3"),
            tracker_state=(snap or self.tracker.snapshot())["state"]))
        return self.state()

    def mark_truth(self, label):
        """Operator ground-truth marker for physical experiments: journaled
        alongside predictions (separate kind, never merged into model output)
        so prediction-vs-truth scoring happens offline."""
        if self.mode != "live":
            raise RuntimeError("truth markers only exist in physical LIVE mode")
        rec = dict(kind="truth", label=str(label))
        self._log_prediction(rec)
        return dict(recorded=True, **{k: rec[k] for k in ("kind", "label")})

    def device_control(self, did, action, **kw):
        """UI control: changes simulator truth, never predictions. REPLAY only."""
        self._ensure()
        if self.mode == "live":
            raise RuntimeError("simulated device controls are disabled in physical LIVE mode")
        if action == "present":
            self.devsim.set_present(did, bool(kw.get("value")))
        elif action == "transmitting":
            self.devsim.set_transmitting(did, bool(kw.get("value")))
        elif action == "move":
            self.devsim.move(did, kw.get("x", 4.0), kw.get("y", 5.0))
        else:
            raise KeyError(f"unknown device action {action!r}")
        return self.state()

    # -- hardware panels (live only) --
    @staticmethod
    def _firmware_manifest():
        """Deployed-firmware facts from the verified deploy backup; honest
        'unknown' when the backup is absent. Never guesses."""
        try:
            m = json.loads((HERE / "backups" / "wireless-deploy-20261130"
                            / "manifest.json").read_text())
            return {"tx": m["tx"]["file"].rsplit("/", 1)[-1].replace(".bin", ""),
                    "rx": m["rx"]["file"].rsplit("/", 1)[-1].replace(".bin", "")}
        except Exception:
            return {"tx": "unknown", "rx": "unknown"}

    def _boards_state(self):
        fw = self._firmware_manifest()
        health = self.board_health.snapshot() if self.board_health else {}
        b3 = self.board3.snapshot() if self.board3 else None
        n1, n2 = health.get("N1", {}), health.get("N2", {})
        boards = [
            dict(node="N1", role="tx", label="ESP32 TX (CSI transmitter, PHANTOM-LOCAL SoftAP)",
                 mac="30:76:f5:94:40:f8", ip="192.168.4.1",
                 firmware=fw["tx"], firmware_source="deploy manifest sha256-verified",
                 telemetry="node_health 0.2 Hz (heap, uptime, drop counters)",
                 health=n1 or None,
                 status=("LIVE" if n1.get("last_seen_age_s") is not None
                         and n1["last_seen_age_s"] < 15 else
                         "STALE" if n1 else "NO DATA")),
            dict(node="N2", role="rx", label="ESP32 RX (CSI receiver, model input link)",
                 mac="e0:8c:fe:e6:79:d0", ip="192.168.4.2",
                 firmware=fw["rx"], firmware_source="deploy manifest sha256-verified",
                 telemetry="CSI_B64 ~20 Hz + node_health 0.2 Hz",
                 health=n2 or None,
                 status=("LIVE" if n2.get("last_seen_age_s") is not None
                         and n2["last_seen_age_s"] < 15 else
                         "STALE" if n2 else "NO DATA")),
            dict(node="B3", role="unknown", label="ESP32 board 3 (firmware NOT in repo)",
                 mac="00:00:00:00:00:00 (PHW1 identity field zero-filled)",
                 ip=(b3 or {}).get("last_addr") or "192.168.4.7",
                 firmware="UNKNOWN - HMAC-authenticated PHANTOM_LINKS_V1 telemetry at ~2 Hz",
                 firmware_source="empirical (HMAC-verified datagrams, udp/8792)",
                 telemetry=("PHANTOM_LINKS_V1: counter growing at the TX CSI rate "
                            "(hears the TX), gauges UNVERIFIED; sends NO CSI"),
                 health=b3,
                 status=("LIVE" if b3 and b3.get("last_seen_age_s") is not None
                         and b3["last_seen_age_s"] < 15 else
                         "LISTENER ERROR" if (b3 or {}).get("error") else
                         "NO DATA" if b3 else "LISTENER OFF")),
        ]
        return boards

    def _links_state(self):
        q = self.live_quality or {}
        b3 = self.board3.snapshot() if self.board3 else {}
        health = self.board_health.snapshot() if self.board_health else {}
        n2 = health.get("N2", {})
        return [
            dict(id="N1->N2", kind="CSI", used_for_inference=True,
                 rate_hz=q.get("rate_hz"), coverage=q.get("coverage"),
                 rssi_dbm=n2.get("own_rssi_dbm"),
                 crc_rejected=q.get("skipped_bad"),
                 wireless_sequence_gaps=n2.get("wireless_sequence_gaps"),
                 note="single trained link: activity-v1 csi:count input (unchanged)"),
            dict(id="N1->B3", kind="telemetry-only", used_for_inference=False,
                 rate_hz=b3.get("rate_hz"),
                 tx_counter_rate_per_s=b3.get("tx_counter_rate_per_s"),
                 note=("board 3 hears the TX (counter tracks the ~20 Hz TX rate) "
                       "but reports link statistics only - no CSI records. Excluded "
                       "from inference until it carries rx firmware (reflash needs "
                       "owner approval) and multi-link inference is validated.")),
        ]

    def state(self):
        with self._lock:
            return self._state_locked()

    def _state_locked(self):
        snap = self.tracker.snapshot()
        live = self.mode == "live"
        if live:
            dev_counts = self.live_devices.counts()
            inventory = self.live_devices.inventory()
        else:
            # devices are wall-clock driven, independent of CSI window stepping:
            # a phone left in the room keeps beaconing even when playback pauses.
            self.devsim.tick()
            dev_counts = self.devsim.counts()
            inventory = self.devsim.inventory()
        spec = SCENARIOS.get(self.scenario, {})
        cur = self.segments[self.seg_idx] if self.seg_idx < len(self.segments) else None
        return dict(
            schema="phantom-classroom-proto-v1",
            mode=self.mode,
            scenario=dict(name=("PHYSICAL LIVE" if live else self.scenario),
                          title=("live collector telemetry" if live else spec.get("title")),
                          stitched=False if live else bool(spec.get("stitched")),
                          segment=cur, n_segments=len(self.segments),
                          playing=self.playing),
            live=(dict(quality=self.live_quality,
                       predictions_log=str(self.pred_log_path) if self.pred_log_path else None,
                       journal=str(self.live.journal) if self.live else None,
                       infer_count=self._infer_count,
                       last_prediction=self._last_pred,
                       csi_series=(self.live.series() if self.live else None)) if live else None),
            human=dict(
                count=snap["count"],
                count_probs=(self.last_est or {}).get("count_probs"),
                confidence=(self.last_est or {}).get("count_conf"),
                cls3=(self.last_est or {}).get("cls3"),
                state=snap["state"],
                source=("LIVE HMAC-verified CSI via activity-v1 csi:count (no replay, no simulation)"
                        if live else
                        "real recorded CSI (train partition) via activity-v1 csi:count"),
                simulated=False),
            devices=dict(counts=dev_counts, inventory=inventory,
                         excluded_infra=(self.live_devices.excluded() if live else []),
                         zone_estimation=(
                             "UNAVAILABLE - no board reports third-party RSSI on the "
                             "deployed firmware (RX CSI path filters to the TX MAC; "
                             "verified in firmware source). Method implemented "
                             "(rssi-weighted-centroid); activates when a real "
                             "multi-receiver RSSI vector exists." if live else
                             "SIMULATED (weighted-centroid over ESP32 positions)"),
                         note=("real heartbeat-counted enrolled devices; infrastructure "
                               "hosts (ESP32s, collector) excluded unless explicitly "
                               "enrolled as test devices; localization UNAVAILABLE"
                               if live else "SIMULATED device layer")),
            boards=self._boards_state() if live else None,
            links=self._links_state() if live else None,
            room=dict(status=("OCCUPIED" if snap["state"] == "OCCUPIED"
                              else "VACANT" if snap["state"] in ("VACANT", "CONFIRMED_VACANT")
                              else "UNCERTAIN"),
                      vacancy_pending=snap["vacancy_pending"],
                      last_person_departed=snap["last_person_departed"]),
            events=snap["events"],
            map=dict(width_m=self.room.width_m, length_m=self.room.length_m,
                     receivers=[dict(id=s["sensor_id"], x=s["x"], y=s["y"]) for s in self.devsim.rx],
                     entrance=dict(x=0.0, y=round(self.room.length_m / 2, 2))),
        )


if __name__ == "__main__":
    svc = ClassroomService()
    print(json.dumps(svc.set_scenario("one-enters"), indent=1)[:800])
    for _ in range(6):
        st = svc.step()
    print("after 6 steps:", json.dumps({k: st[k] for k in ("human", "room")}, indent=1))
