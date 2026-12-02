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
import time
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

    def __init__(self, journal_path):
        self.journal = Path(journal_path)
        self._offset = 0
        self._t = np.empty(0, dtype=np.float64)
        self._z = np.empty((0, 56), dtype=np.complex64)
        self._next_emit = None
        self.skipped_bad = 0

    def _append_new(self):
        if not self.journal.is_file():
            return 0
        n = 0
        with open(self.journal) as fh:
            fh.seek(self._offset)
            for line in fh:
                if '"csi_packet"' not in line:
                    continue
                try:
                    p = json.loads(line)["payload"]
                except (json.JSONDecodeError, KeyError):
                    continue
                z, _rssi, ok = _decode_csi_z(p.get("raw_hex", ""))
                if not ok:
                    self.skipped_bad += 1
                    continue
                self._t = np.append(self._t, np.float64(p["host_ns"]))
                self._z = np.vstack([self._z, z])
                n += 1
            self._offset = fh.tell()
        return n

    def poll_window(self):
        """Next live window dict(t_ns, z, rate_hz, live=True) or None."""
        self._append_new()
        if len(self._t) < 24:
            return None
        grid, gz, mask = trial_grid(self._z, self._t)
        if grid is None:
            return None
        w = int(WIN_S * FS)
        n = len(grid)
        if n < w:
            return None
        if self._next_emit is None:
            self._next_emit = n - w          # first window as soon as full
        if self._next_emit + w > n:
            return None                      # wait for more samples
        s = self._next_emit
        self._next_emit = s + int(self.HOP_S * FS)
        m = mask[s:s + w]
        if m.mean() < 0.9:
            return dict(t_ns=int(grid[s + w // 2]), z=None, rate_hz=0.0,
                        live=True, coverage=float(m.mean()))
        rate = float(w / ((grid[s + w - 1] - grid[s]) / 1e9)) if grid[s + w - 1] > grid[s] else 0.0
        return dict(t_ns=int(grid[s + w // 2]), z=gz[s:s + w],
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

    def heartbeat(self, device_id, dtype=None, ip=None, now=None):
        now = now if now is not None else time.time()
        d = self._beats.setdefault(device_id, dict(
            id=device_id, type=dtype or "unknown", first=now, count=0))
        if dtype and d["type"] == "unknown":
            d["type"] = dtype
        d.update(ip=ip, last=now)
        d["count"] += 1
        return dict(recorded=True, id=device_id, at=now)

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
                            location=None,
                            localization="UNAVAILABLE (no real multi-receiver RSSI)",
                            simulated=False))
        return out

    def counts(self, now=None):
        inv = self.inventory(now)
        present = [d for d in inv if d["status"] == "PRESENT"]
        return dict(phones=sum(1 for d in present if d["type"] == "phone"),
                    laptops=sum(1 for d in present if d["type"] == "laptop"),
                    total=len(present), simulated=False)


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
        else:
            self.mode = "replay"
            self.live = None
            if self._pred_fh:
                self._log_prediction(dict(event="live_stop"))
                self._pred_fh.close()
                self._pred_fh = None
            self.set_scenario("empty")
        return self.state()

    def _log_prediction(self, rec):
        if self._pred_fh:
            rec = dict(rec)
            rec["wall_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            rec["epoch_s"] = round(time.time(), 3)
            self._pred_fh.write(json.dumps(rec) + "\n")
            self._pred_fh.flush()

    def heartbeat(self, device_id, dtype=None, ip=None):
        """Real enrolled-device heartbeat (PHANTOM-LOCAL)."""
        return self.live_devices.heartbeat(device_id, dtype=dtype, ip=ip)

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
        self._log_prediction(dict(
            kind="prediction", t_ns=w["t_ns"], quality=self.live_quality,
            count=self.last_est.get("count"), count_probs=self.last_est.get("count_probs"),
            count_conf=self.last_est.get("count_conf"), cls3=self.last_est.get("cls3"),
            tracker_state=(snap or self.tracker.snapshot())["state"]))
        return self.state()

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

    def state(self):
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
                       journal=str(self.live.journal) if self.live else None) if live else None),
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
                         note=("real heartbeat-counted enrolled devices; localization UNAVAILABLE"
                               if live else "SIMULATED device layer")),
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
