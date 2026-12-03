"""Single-resident care layer for the PHANTOM studio (controlled research prototype).

This module is a thin, additive layer on top of the existing adaptive fusion engine. It does
NOT replace, retrain or re-route any inference: it consumes the combined engine's per-tick
decisions (occupancy/activity labels, reliability, disagreement) and turns them into

- a care state machine (EMPTY / MONITORING / CHECKIN_REQUESTED / PRIVACY /
  CHECKOUT_PENDING / UNCERTAIN),
- a confirmed-transition resident activity timeline (events.jsonl),
- daily totals built from closed segments (segments.jsonl),
- a manual caregiver check-in/check-out protocol with an experimental CSI doorway
  check-in *request* detector (4 s persistence; never auto-confirms).

Hard rules encoded here (from the operating protocol):
- Single occupancy is an OPERATING ASSUMPTION for the demonstration, never a sensor
  measurement. Nothing in this module counts people.
- PRIVACY (caregiver visit) is entered only by an explicit caregiver confirm action and
  left only by an explicit checkout action. No timeout and no CSI disturbance can exit it.
- During PRIVACY, detailed individual activity inference is suppressed in the care-facing
  surfaces, the activity timeline is paused, and only occupancy-level and sensor-health
  information is recorded. Privacy intervals are never counted as resident inactivity.
- If conditions are uncertain or there is credible-heuristic evidence an additional person
  may be present (sustained dual-radar occupancy disagreement), individual tracking is
  suppressed and the timeline says so.
- This is a research prototype. It is not a validated medical monitoring or emergency
  response system.

Persistence (all under the care data folder):
- events.jsonl    append-only confirmed transitions and protocol events
- segments.jsonl  append-only closed time segments (WALKING/STATIONARY/VISIT/UNKNOWN/...)
- doorway.jsonl   append-only per-tick doorway detector features (research evidence)
- state.json      small atomic snapshot for restart recovery (state, open segment, config)
"""
from collections import deque
import json
import math
import os
from pathlib import Path
import threading
import time

NS = 1_000_000_000

STATES = ("EMPTY", "MONITORING", "CHECKIN_REQUESTED", "PRIVACY", "CHECKOUT_PENDING", "UNCERTAIN")

# What the deployed engine can actually support. Anything not listed here must be shown
# as unsupported in the UI, never inferred.
CAPABILITIES = dict(
    activities=dict(walking=True, stationary=True, standing="stationary (standing/resting not separable)",
                    sitting=False, lying=False),
    locations=dict(room_entry_exit=True, bed_area=False,
                   radar_zone="coarse stabilized radar zone when both radars are present"),
    counts=False,
)
UNSUPPORTED_TOTALS = ("bed_s", "standing_s", "resting_s")

DEFAULT_CONFIG = dict(
    enter_s=4.0,            # sustained OCCUPIED before EMPTY -> MONITORING
    exit_s=20.0,            # sustained VACANT before MONITORING -> EMPTY
    uncertain_s=8.0,        # sustained UNKNOWN/stale before -> UNCERTAIN
    recover_s=4.0,          # sustained known occupancy before UNCERTAIN -> recovered
    request_expiry_s=120.0,  # unconfirmed check-in request expires (request only, never privacy exit)
    checkout_resident_s=8.0,  # sustained radar-backed OCCUPIED auto-confirms resident after checkout
    checkout_empty_s=60.0,   # sustained VACANT after checkout -> room empty
    inactivity_s=1800.0,     # stationary this long while MONITORING -> extended inactivity note
    activity_debounce_s=2.0,  # activity must persist this long to open/close a timeline segment
    disagree_s=10.0,        # sustained dual-radar occupancy disagreement -> suppress individual tracking
    doorway=dict(
        enabled=True,
        persist_s=4.0,        # required stationary persistence near the doorway
        dev_threshold=2.5,    # amplitude deviation vs baseline, in robust-sigma units
        pass_max_s=2.0,       # deviation shorter than this with high motion -> walk-past
        motion_low=0.05,      # 1-corr motion index below this counts as stationary
        motion_high=0.15,     # motion above this counts as walking-scale movement
        cooldown_s=60.0,      # minimum time between automatic check-in requests
        baseline_auto=False,  # never auto-capture; operator must capture with the room/hallway known
    ),
)

CONFIG_LIMITS = dict(enter_s=(1, 60), exit_s=(5, 600), uncertain_s=(2, 120), recover_s=(1, 60),
                     request_expiry_s=(15, 3600), checkout_resident_s=(2, 120), checkout_empty_s=(10, 3600),
                     inactivity_s=(60, 86400), activity_debounce_s=(0.5, 10), disagree_s=(2, 120))

DISCLAIMER = ("Controlled research prototype: not a validated medical monitoring or emergency "
              "response system. Single occupancy is an operating assumption, not a sensor "
              "measurement; this system never counts people.")

STATE_LABELS = dict(
    EMPTY="Room empty",
    MONITORING="Resident monitoring active",
    CHECKIN_REQUESTED="Caregiver check-in requested",
    PRIVACY="Caregiver privacy mode",
    CHECKOUT_PENDING="Caregiver checkout, awaiting resident confirmation",
    UNCERTAIN="Monitoring uncertain or degraded",
)


def _day(t_ns):
    return time.strftime("%Y-%m-%d", time.localtime(t_ns / NS))


def _utc(t_ns):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_ns / NS))


class _Store:
    """Append-only JSONL journals plus an atomic state snapshot, under the care folder."""

    def __init__(self, folder):
        self.folder = Path(folder) if folder else None
        self.lock = threading.Lock()
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)

    def _append(self, name, rec):
        if not self.folder:
            return
        with (self.folder / name).open("a", buffering=1) as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def event(self, rec):
        with self.lock:
            self._append("events.jsonl", rec)

    def segment(self, rec):
        with self.lock:
            self._append("segments.jsonl", rec)

    def doorway(self, rec):
        with self.lock:
            self._append("doorway.jsonl", rec)

    def save_state(self, snap):
        if not self.folder:
            return
        tmp = self.folder / "state.json.tmp"
        tmp.write_text(json.dumps(snap, indent=1))
        os.replace(tmp, self.folder / "state.json")

    def load_state(self):
        if not self.folder:
            return None
        p = self.folder / "state.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def read_lines(self, name):
        p = self.folder / name if self.folder else None
        if not p or not p.is_file():
            return []
        out = []
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
        return out


class DoorwayMonitor:
    """EXPERIMENTAL: recognize a ~4 s stationary presence near the exterior doorway ESP32
    from CSI amplitude, and use it to *request* a caregiver check-in. It never confirms a
    check-in by itself and it never identifies a person (a resident, visitor or passer-by
    standing in the same spot looks identical).

    Per-tick features over the trailing second of CSI packets:
    - dev: mean per-subcarrier |amplitude - baseline| in robust-sigma (MAD) units.
    - motion: 1 - correlation between successive 1 s mean-amplitude vectors (walk-scale).
    - stability: correlation between successive deviation vectors (pattern persistence).

    Episode logic: a deviation episode starts when dev rises above the threshold. If dev
    stays high for persist_s while motion falls below motion_low (motion followed by
    stationary presence), it classifies STATIONARY_PRESENCE and requests a check-in
    (rate-limited by cooldown_s). Episodes ending sooner with high motion classify
    PASS_BY; sustained high motion classifies INTERIOR_MOTION. Every tick is logged to
    doorway.jsonl as research evidence for the doorway protocol experiment.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.baseline = None          # dict(median=[n], mad=[n], captured_ns, note)
        self.phase = "IDLE"           # IDLE | DISTURBED | PERSISTING
        self.episode_start_ns = None
        self.still_since_ns = None
        self.had_motion = False
        self.last_trigger_ns = None
        self.prev_amp = None
        self.prev_dev_vec = None
        self.prev_tick_ns = None
        self.last = dict(phase="IDLE", dev=None, motion=None, stability=None,
                         classification=None, baseline="MISSING")

    # -- baseline -----------------------------------------------------------
    def capture_baseline(self, packets, now_ns, note="operator capture"):
        """packets: recent CSI points with values.spectrum. Needs >= 1 s of data."""
        amps = [p["values"]["spectrum"] for p in packets
                if p.get("values") and p["values"].get("spectrum")]
        if len(amps) < 10:
            raise ValueError("Need at least 10 CSI packets to capture a doorway baseline")
        import numpy as np
        a = np.asarray(amps, dtype=float)
        med = np.median(a, axis=0)
        mad = np.median(np.abs(a - med), axis=0) * 1.4826
        mad = np.maximum(mad, 1e-3)
        self.baseline = dict(median=[float(v) for v in med], mad=[float(v) for v in mad],
                             captured_ns=now_ns, packets=len(amps), note=note)
        self.phase, self.episode_start_ns, self.still_since_ns = "IDLE", None, None
        self.prev_amp = self.prev_dev_vec = None
        return dict(captured_ns=now_ns, packets=len(amps), subcarriers=len(med), note=note)

    def baseline_dict(self):
        return None if not self.baseline else dict(self.baseline)

    def load_baseline(self, d):
        if d and d.get("median") and d.get("mad"):
            self.baseline = dict(d)

    # -- per-tick update ------------------------------------------------------
    def update(self, packets, now_ns):
        """packets: CSI points over roughly the trailing second (receipt order)."""
        import numpy as np
        out = dict(t_ns=now_ns, utc=_utc(now_ns), phase=self.phase,
                   dev=None, motion=None, stability=None, classification=None)
        amps = [p["values"]["spectrum"] for p in packets
                if p.get("values") and p["values"].get("spectrum")]
        if self.baseline is None:
            out["baseline"] = "MISSING"
            self.last = dict(out, baseline_age_s=None)
            return out
        if len(amps) < 5:
            out["baseline"] = "OK"
            self.last = dict(out, baseline_age_s=(now_ns - self.baseline["captured_ns"]) / NS)
            return out
        a = np.asarray(amps, dtype=float).mean(axis=0)
        med = np.asarray(self.baseline["median"])
        mad = np.asarray(self.baseline["mad"])
        dev_vec = np.abs(a - med) / mad
        dev = float(np.mean(dev_vec))
        motion = None
        if self.prev_amp is not None and self.prev_tick_ns is not None \
                and 0 < now_ns - self.prev_tick_ns <= 2 * NS:
            c = np.corrcoef(a, self.prev_amp)[0, 1]
            if math.isfinite(c):
                motion = float(1.0 - c)
        stability = None
        if self.prev_dev_vec is not None:
            c = np.corrcoef(dev_vec, self.prev_dev_vec)[0, 1]
            if math.isfinite(c):
                stability = float(c)
        self.prev_amp, self.prev_dev_vec, self.prev_tick_ns = a, dev_vec, now_ns

        cfg = self.cfg
        thr = cfg["dev_threshold"]
        motion = motion if motion is not None else 0.0
        still = motion < cfg["motion_low"]
        moving = motion > cfg["motion_high"]
        cls = None
        if self.phase == "IDLE":
            if dev >= thr:
                self.phase = "DISTURBED"
                self.episode_start_ns = now_ns
                self.still_since_ns = now_ns if still else None
                self.had_motion = moving
        else:
            episode_s = (now_ns - self.episode_start_ns) / NS
            self.had_motion = self.had_motion or moving
            if still:
                if self.still_since_ns is None:
                    self.still_since_ns = now_ns
            else:
                self.still_since_ns = None
            if dev >= thr:
                still_s = 0.0 if self.still_since_ns is None else (now_ns - self.still_since_ns) / NS
                if episode_s >= cfg["persist_s"] and still_s >= cfg["persist_s"] * 0.75 \
                        and self.had_motion:
                    self.phase = "PERSISTING"
                    if self.last_trigger_ns is None or \
                            (now_ns - self.last_trigger_ns) / NS >= cfg["cooldown_s"]:
                        cls = "STATIONARY_PRESENCE"
                        self.last_trigger_ns = now_ns
            else:
                # Episode ended below threshold: classify by duration and motion.
                if episode_s <= cfg["pass_max_s"] and self.had_motion:
                    cls = "PASS_BY"
                elif episode_s >= cfg["persist_s"] and self.had_motion and not still:
                    cls = "INTERIOR_MOTION"
                else:
                    cls = "DISTURBANCE_OTHER"
                self.phase, self.episode_start_ns, self.still_since_ns = "IDLE", None, None
                self.had_motion = False
            if self.phase == "PERSISTING" and not still:
                # Presence broke into motion again without a trigger-worthy still period.
                self.phase = "DISTURBED"
                self.still_since_ns = None

        out.update(phase=self.phase, dev=round(dev, 3), motion=round(motion, 4),
                   stability=None if stability is None else round(stability, 3),
                   classification=cls,
                   episode_s=None if self.episode_start_ns is None
                   else round((now_ns - self.episode_start_ns) / NS, 1),
                   baseline="OK")
        self.last = dict(out, baseline_age_s=(now_ns - self.baseline["captured_ns"]) / NS)
        return out


def redact_for_privacy(rec):
    """Session-journal redaction while caregiver PRIVACY mode is active: pauses detailed
    resident activity logging (labels, probabilities, spatial estimates) while keeping
    basic occupancy sensing and sensor-health fields. Applied to a copy of the record."""
    rec = dict(rec, privacy_redacted=True)
    p8 = rec.get("phase8")
    if p8:
        rec["phase8"] = dict(p8, label=None, probabilities=None,
                             basis=(p8.get("basis") or "") + " [privacy: activity detail redacted]")
    if rec.get("experts"):
        rec["experts"] = {s: dict(e, label=None) if e else e for s, e in rec["experts"].items()}
    if rec.get("tracker"):
        rec["tracker"] = dict(rec["tracker"], activity=None)
    rec["spatial"] = dict(raw=None, stabilized=None)
    if rec.get("cnn"):
        rec["cnn"] = dict(rec["cnn"], label=None, probabilities=None)
    cmp_ = rec.get("comparison")
    if cmp_ and cmp_.get("predictions"):
        rec["comparison"] = dict(cmp_, predictions={
            k: dict(v, label=None, probabilities=None) if v else v
            for k, v in cmp_["predictions"].items()})
    return rec


class CareMachine:
    """Care state machine + activity timeline + daily totals. Fed once per engine tick
    with the combined decision, stream health and (optional) radar zone. All times are
    host monotonic ns."""

    def __init__(self, folder=None, config=None, now_ns=None, wall_offset_ns=None):
        self.store = _Store(folder)
        # The app feeds host MONOTONIC ns (time.monotonic_ns); UTC and day fields need
        # the wall-clock offset, same pattern as phantom_live9's analytics.
        self.wall_offset_ns = (time.time_ns() - time.monotonic_ns()) \
            if wall_offset_ns is None else int(wall_offset_ns)
        self.config = json.loads(json.dumps(DEFAULT_CONFIG))
        if config:
            self.apply_config(config)
        # Re-entrant: update() holds the lock and calls protocol methods (e.g.
        # request_checkin from the doorway trigger) that take it again.
        self.lock = threading.RLock()
        self.state = "UNCERTAIN"
        self.state_since_ns = now_ns
        self.state_reason = "Starting; waiting for consistent decisions"
        self.pre_uncertain = None        # state to return to after recovery
        self.request_basis = None        # manual_button | manual_ui | doorway_csi_experimental
        self.visit_start_ns = None
        self.events = deque(maxlen=400)
        self.doorway = DoorwayMonitor(self.config["doorway"])
        self.door_open = None            # operator-reported door state (experiment annotation)
        self._occ_since = None           # (occupancy, since_ns) sustained-occupancy tracker
        self._unknown_since = None
        self._disagree_since = None
        self.suppressed = False
        self.suppress_reason = None
        self._activity = None            # open activity segment dict(kind, since_ns, conf, location)
        self._activity_pending = None    # (label, since_ns) debounce candidate
        self._inactive_since = None
        self._inactivity_noted = False
        self._sensor_ok = {}             # sensor -> bool
        self._segment = None             # open time segment dict(kind, start_ns)
        self._restore()

    # ------------------------------------------------------------------ config
    def apply_config(self, patch):
        for k, v in (patch or {}).items():
            if k == "doorway" and isinstance(v, dict):
                for dk, dv in v.items():
                    if dk in self.config["doorway"]:
                        self.config["doorway"][dk] = dv
            elif k in CONFIG_LIMITS:
                lo, hi = CONFIG_LIMITS[k]
                if not (lo <= float(v) <= hi):
                    raise ValueError(f"{k} must be within [{lo}, {hi}]")
                self.config[k] = float(v)
        if hasattr(self, "doorway"):
            self.doorway.cfg = self.config["doorway"]

    # -------------------------------------------------------------- persistence
    def _restore(self):
        snap = self.store.load_state()
        if not snap:
            return
        try:
            self.state = snap["state"] if snap["state"] in STATES else "UNCERTAIN"
            self.state_since_ns = snap.get("state_since_ns")
            self.state_reason = snap.get("state_reason", "Restored after restart")
            self.visit_start_ns = snap.get("visit_start_ns")
            self.request_basis = snap.get("request_basis")
            self.door_open = snap.get("door_open")
            if snap.get("doorway_baseline"):
                self.doorway.load_baseline(snap["doorway_baseline"])
            if snap.get("config"):
                self.apply_config(snap["config"])
            self._segment = snap.get("open_segment")
            if self._segment:
                self._segment["restored"] = True
        except Exception:
            self.state, self.state_since_ns = "UNCERTAIN", None
            self.state_reason = "Restart recovery failed; awaiting decisions"

    def _snapshot(self):
        self.store.save_state(dict(
            state=self.state, state_since_ns=self.state_since_ns,
            state_reason=self.state_reason, visit_start_ns=self.visit_start_ns,
            request_basis=self.request_basis, door_open=self.door_open,
            config=self.config, open_segment=self._segment,
            doorway_baseline=self.doorway.baseline_dict()))

    # ----------------------------------------------------------------- events
    def wall_ns(self, t_ns):
        """Host monotonic ns -> wall-clock ns (same offset the rest of the studio uses)."""
        return t_ns + self.wall_offset_ns

    def _event(self, t_ns, kind, **detail):
        wall = self.wall_ns(t_ns)
        e = dict(t_ns=t_ns, utc=_utc(wall), day=_day(wall), kind=kind, state=self.state, **detail)
        self.events.append(e)
        self.store.event(e)
        return e

    def _set_state(self, t_ns, new, reason, **detail):
        old = self.state
        if old == new:
            return
        self.state, self.state_since_ns, self.state_reason = new, t_ns, reason
        self._event(t_ns, "state", **{"from": old, "to": new, "reason": reason}, **detail)

    # --------------------------------------------------------------- segments
    def _open_segment(self, t_ns, kind):
        if self._segment and self._segment["kind"] == kind:
            return
        self._close_segment(t_ns)
        self._segment = dict(kind=kind, start_ns=t_ns, day=_day(self.wall_ns(t_ns)))

    def _close_segment(self, t_ns):
        seg = self._segment
        if not seg:
            return
        self._segment = None
        if t_ns <= seg["start_ns"]:
            return
        rec = dict(kind=seg["kind"], start_ns=seg["start_ns"], end_ns=t_ns,
                   duration_s=round((t_ns - seg["start_ns"]) / NS, 1), day=seg["day"])
        self.store.segment(rec)

    # ------------------------------------------------------------- timeline
    def _activity_tick(self, t_ns, label, confidence, location):
        """Confirmed-transition activity timeline. Active only while MONITORING and not
        suppressed. Labels are the engine's EMPTY/STATIONARY/WALKING; nothing richer is
        invented (no sitting/lying/bed detection)."""
        cand = label if label in ("STATIONARY", "WALKING") else None
        debounce = self.config["activity_debounce_s"] * NS
        if cand != (self._activity or {}).get("kind"):
            # Different from the open segment (or none open): debounce before switching.
            if self._activity_pending and self._activity_pending[0] == cand \
                    and t_ns - self._activity_pending[1] >= debounce:
                self._close_activity(t_ns)
                if cand:
                    self._activity = dict(kind=cand, since_ns=t_ns, confidence=confidence,
                                          location=location)
                    self._event(t_ns, "activity_started", activity=cand,
                                confidence=confidence, location=location)
                    self._activity_pending = None
            elif self._activity_pending is None or self._activity_pending[0] != cand:
                self._activity_pending = (cand, t_ns) if cand or self._activity else None
        else:
            self._activity_pending = None
        # Extended inactivity: one note per continuous stationary episode.
        if self._activity and self._activity["kind"] == "STATIONARY":
            if not self._inactivity_noted and \
                    t_ns - self._activity["since_ns"] >= self.config["inactivity_s"] * NS:
                self._inactivity_noted = True
                self._event(t_ns, "extended_inactivity",
                            stationary_for_s=round((t_ns - self._activity["since_ns"]) / NS),
                            note="Resident stationary beyond the configured threshold; "
                                 "check-in may be warranted. This is a prompt, not an alarm.")

    def _close_activity(self, t_ns):
        act = self._activity
        if not act:
            return
        self._activity = None
        self._activity_pending = None
        self._inactivity_noted = False
        self._event(t_ns, "activity_stopped", activity=act["kind"],
                    duration_s=round((t_ns - act["since_ns"]) / NS, 1))

    def _set_suppressed(self, t_ns, on, reason):
        if on == self.suppressed:
            return
        self.suppressed = on
        self.suppress_reason = reason if on else None
        if on:
            self._close_activity(t_ns)
            self._event(t_ns, "individual_tracking_suppressed", reason=reason)
        else:
            self._event(t_ns, "individual_tracking_resumed", reason=reason)

    # --------------------------------------------------------------- main tick
    def update(self, t_ns, decision, streams=None, location=None, doorway_packets=None,
               live=True):
        """decision: combined-engine decision dict (occupancy/label/reliability/mode/
        missing/disagreement). streams: sensor -> health dict(age_s). location: optional
        coarse radar zone string. live: False in REPLAY/SIMULATED modes (layer idles)."""
        with self.lock:
            if not live:
                self._open_segment(t_ns, "INACTIVE")
                return dict(active=False)
            cfg = self.config
            occ = (decision or {}).get("occupancy")
            label = (decision or {}).get("label")
            reliability = (decision or {}).get("reliability")
            mode = (decision or {}).get("mode")
            disagree = bool(((decision or {}).get("disagreement") or {}).get("radars"))

            # Sustained-occupancy / unknown trackers
            known = occ in ("OCCUPIED", "VACANT")
            if self._occ_since is None or self._occ_since[0] != occ:
                self._occ_since = (occ, t_ns)
            occ_held_s = (t_ns - self._occ_since[1]) / NS
            self._unknown_since = None if known else (self._unknown_since or t_ns)
            unknown_s = 0.0 if self._unknown_since is None else (t_ns - self._unknown_since) / NS
            self._disagree_since = None if not disagree else (self._disagree_since or t_ns)
            disagree_s = 0.0 if self._disagree_since is None else (t_ns - self._disagree_since) / NS

            # Sensor health events (LIVE only): loss/recovery of any expected stream.
            for sid, h in (streams or {}).items():
                age = (h or {}).get("age_s")
                ok = age is not None and age <= 5.0
                was = self._sensor_ok.get(sid)
                if was is None:
                    self._sensor_ok[sid] = ok
                elif ok != was:
                    self._sensor_ok[sid] = ok
                    self._event(t_ns, "sensor_recovered" if ok else "sensor_lost", sensor=sid,
                                age_s=None if age is None else round(age, 1))

            # UNCERTAIN entry/recovery
            degraded = unknown_s >= cfg["uncertain_s"] or mode == "UNAVAILABLE"
            if self.state != "UNCERTAIN" and degraded and self.state != "PRIVACY":
                self.pre_uncertain = self.state
                self._close_activity(t_ns)
                self._open_segment(t_ns, "UNKNOWN")
                self._set_state(t_ns, "UNCERTAIN",
                                "Decisions unknown or sensors unavailable for "
                                f"{unknown_s:.0f} s" if unknown_s else "Decision engine unavailable")
            elif self.state == "UNCERTAIN" and known and occ_held_s >= cfg["recover_s"]:
                back = self.pre_uncertain if self.pre_uncertain in ("EMPTY", "MONITORING") else None
                if back is None:
                    back = "MONITORING" if occ == "OCCUPIED" else "EMPTY"
                self._set_state(t_ns, back, f"Consistent {occ} decisions for {occ_held_s:.0f} s; "
                                "monitoring recovered")
                self._event(t_ns, "monitoring_recovered", occupancy=occ)
                self.pre_uncertain = None

            # Individual-tracking suppression: heuristic only, EXPERIMENTAL. Sustained
            # dual-radar occupancy disagreement can mean an additional person near the
            # coverage edge; the engine cannot count people, so tracking is suppressed.
            if self.state != "PRIVACY":
                if not self.suppressed and self.state == "UNCERTAIN":
                    self._set_suppressed(t_ns, True, "Monitoring uncertain or degraded")
                elif not self.suppressed and disagree_s >= cfg["disagree_s"]:
                    self._set_suppressed(t_ns, True,
                                         "Sustained radar disagreement (EXPERIMENTAL heuristic: an "
                                         "additional person may be present; the system cannot count people)")
                elif self.suppressed and self.state != "UNCERTAIN" and disagree_s == 0:
                    self._set_suppressed(t_ns, False, "Conditions clear")

            # State-specific transitions
            if self.state == "EMPTY":
                self._open_segment(t_ns, "EMPTY")
                if occ == "OCCUPIED" and occ_held_s >= cfg["enter_s"]:
                    self._set_state(t_ns, "MONITORING",
                                    f"Occupied for {occ_held_s:.0f} s; assuming the resident "
                                    "returned (single-resident operating assumption)")
                    self._event(t_ns, "resident_entered", confidence=decision.get("confidence"))
            elif self.state == "MONITORING":
                if occ == "VACANT" and occ_held_s >= cfg["exit_s"]:
                    self._close_activity(t_ns)
                    self._set_state(t_ns, "EMPTY",
                                    f"Vacant for {occ_held_s:.0f} s; resident left the room")
                    self._event(t_ns, "resident_left")
                    self._open_segment(t_ns, "EMPTY")
                elif self.suppressed:
                    self._open_segment(t_ns, "UNKNOWN")
                else:
                    self._activity_tick(t_ns, label,
                                        decision.get("confidence"), location)
                    if self._activity and self._activity["kind"] == "WALKING":
                        self._open_segment(t_ns, "WALKING")
                    elif self._activity and self._activity["kind"] == "STATIONARY":
                        self._open_segment(t_ns, "STATIONARY")
                    else:
                        self._open_segment(t_ns, "OCCUPIED_OTHER")
            elif self.state == "CHECKIN_REQUESTED":
                self._open_segment(t_ns, "OCCUPIED_OTHER" if occ == "OCCUPIED" else "UNKNOWN")
                if t_ns - self.state_since_ns >= cfg["request_expiry_s"] * NS:
                    self._set_state(t_ns, "MONITORING" if occ == "OCCUPIED" else "EMPTY",
                                    "Check-in request expired without confirmation")
                    self._event(t_ns, "checkin_request_expired", basis=self.request_basis)
                    self.request_basis = None
            elif self.state == "PRIVACY":
                # Explicit checkout is the ONLY way out (see checkout()). No timeout,
                # no CSI disturbance, no occupancy change can leave this state here.
                self._open_segment(t_ns, "VISIT")
            elif self.state == "CHECKOUT_PENDING":
                radar_backed = reliability in ("MEDIUM", "HIGH")
                if occ == "OCCUPIED" and radar_backed and occ_held_s >= cfg["checkout_resident_s"]:
                    self._set_state(t_ns, "MONITORING",
                                    "Resident presence re-confirmed by sustained radar occupancy")
                    self._event(t_ns, "resident_confirmed", basis="radar_occupancy",
                                held_s=round(occ_held_s, 1))
                elif occ == "VACANT" and occ_held_s >= cfg["checkout_empty_s"]:
                    self._set_state(t_ns, "EMPTY",
                                    "Room vacant after caregiver checkout")
                    self._event(t_ns, "room_vacant_after_checkout",
                                note="Resident not detected after checkout; not an alarm, "
                                     "confirm with the resident")
                    self._open_segment(t_ns, "EMPTY")
                else:
                    self._open_segment(t_ns, "UNKNOWN")

            # Experimental doorway detector: requests only, never confirms.
            door = None
            if doorway_packets is not None:
                door = self.doorway.update(doorway_packets, self.wall_ns(t_ns))
                self.store.doorway(door)
                if door.get("classification"):
                    self._event(t_ns, "doorway_classification",
                                classification=door["classification"],
                                dev=door.get("dev"), motion=door.get("motion"),
                                episode_s=door.get("episode_s"), experimental=True,
                                door_open=self.door_open)
                if door.get("classification") == "STATIONARY_PRESENCE" \
                        and self.config["doorway"].get("enabled") \
                        and self.state in ("EMPTY", "MONITORING"):
                    self.request_checkin(t_ns, basis="doorway_csi_experimental")
            self._snapshot()
            return dict(active=True, doorway=door)

    # --------------------------------------------------------------- protocol
    def request_checkin(self, t_ns, basis="manual_ui"):
        """Caregiver check-in request. Manual (button/UI) or experimental doorway CSI."""
        with self.lock:
            if self.state in ("PRIVACY", "CHECKOUT_PENDING"):
                raise ValueError("A caregiver visit is already active")
            if self.state == "CHECKIN_REQUESTED":
                return dict(state=self.state, duplicate=True)
            if self.state == "UNCERTAIN":
                raise ValueError("Monitoring is uncertain; resolve sensor issues first")
            self.request_basis = basis
            self._set_state(t_ns, "CHECKIN_REQUESTED",
                            "Check-in requested via " +
                            {"manual_ui": "manual control", "manual_button": "physical button",
                             "doorway_csi_experimental": "EXPERIMENTAL doorway CSI detection "
                             "(unverified research signal)"}.get(basis, basis))
            self._event(t_ns, "caregiver_checkin_requested", basis=basis,
                        experimental=basis == "doorway_csi_experimental",
                        note="A request is not an identification: the person near the doorway "
                             "is not assumed to be a caregiver.")
            self._snapshot()
            return dict(state=self.state, basis=basis)

    def confirm(self, t_ns):
        """Caregiver explicitly confirms the visit: the ONLY way into PRIVACY."""
        with self.lock:
            if self.state != "CHECKIN_REQUESTED":
                raise ValueError("No pending check-in request to confirm")
            self.visit_start_ns = t_ns
            self._close_activity(t_ns)
            self._set_state(t_ns, "PRIVACY",
                            "Caregiver confirmed the check-in; caregiver privacy mode active")
            self._event(t_ns, "caregiver_confirmed", basis=self.request_basis,
                        note="Detailed individual activity inference suppressed; occupancy "
                             "and sensor-health sensing continue.")
            self.request_basis = None
            self._open_segment(t_ns, "VISIT")
            self._snapshot()
            return dict(state=self.state)

    def cancel_request(self, t_ns):
        with self.lock:
            if self.state != "CHECKIN_REQUESTED":
                raise ValueError("No pending check-in request")
            self._set_state(t_ns, "MONITORING", "Check-in request cancelled")
            self._event(t_ns, "checkin_cancelled", basis=self.request_basis)
            self.request_basis = None
            self._snapshot()
            return dict(state=self.state)

    def checkout(self, t_ns):
        """Caregiver explicitly checks out: the ONLY way out of PRIVACY."""
        with self.lock:
            if self.state != "PRIVACY":
                raise ValueError("No active caregiver visit")
            visit_s = None if self.visit_start_ns is None else (t_ns - self.visit_start_ns) / NS
            self._set_state(t_ns, "CHECKOUT_PENDING",
                            "Caregiver checked out; awaiting resident confirmation")
            self._event(t_ns, "caregiver_checkout",
                        visit_duration_s=None if visit_s is None else round(visit_s, 1))
            self.visit_start_ns = None
            self._snapshot()
            return dict(state=self.state)

    def resident_confirm(self, t_ns, basis="operator"):
        """Explicit resident confirmation after checkout (button/UI)."""
        with self.lock:
            if self.state != "CHECKOUT_PENDING":
                raise ValueError("Not awaiting resident confirmation")
            self._set_state(t_ns, "MONITORING", "Resident confirmed by " + basis)
            self._event(t_ns, "resident_confirmed", basis=basis)
            self._snapshot()
            return dict(state=self.state)

    # ----------------------------------------------------------------- extras
    def set_door(self, t_ns, open_):
        """Operator-reported door state; recorded as experiment annotation only."""
        with self.lock:
            self.door_open = bool(open_)
            self._event(t_ns, "door_state", open=self.door_open,
                        note="Operator-reported, not sensed")
            self._snapshot()
            return dict(door_open=self.door_open)

    def mark_truth(self, t_ns, label, note=""):
        """Experiment ground-truth marker for the doorway protocol sessions. Free-text
        step label, stored as an event; never fed to any model."""
        label = str(label or "").strip()[:80]
        if not label:
            raise ValueError("Truth marker label is required")
        note = str(note or "")[:300]
        with self.lock:
            self._event(t_ns, "experiment_truth", label=label, note=note,
                        door_open=self.door_open,
                        note2="Operator-recorded ground truth for the consenting research "
                              "session; never a model input.")
            return dict(marked=label)

    def capture_doorway_baseline(self, t_ns, packets, note="operator capture"):
        with self.lock:
            out = self.doorway.capture_baseline(packets, self.wall_ns(t_ns), note=note)
            self._event(t_ns, "doorway_baseline_captured", packets=out["packets"],
                        subcarriers=out["subcarriers"], note=note)
            self._snapshot()
            return out

    # ----------------------------------------------------------------- totals
    def totals(self, day, now_ns):
        """Daily totals from closed segments plus the still-open segment. Privacy (VISIT)
        time is reported as caregiver time and never counted as resident inactivity.
        Totals the engine cannot support (bed/standing/resting split) stay None."""
        acc = dict(WALKING=0.0, STATIONARY=0.0, VISIT=0.0, UNKNOWN=0.0, EMPTY=0.0,
                   OCCUPIED_OTHER=0.0, INACTIVE=0.0)
        visits = 0
        for rec in self.store.read_lines("segments.jsonl"):
            if rec.get("day") != day or rec.get("kind") not in acc:
                continue
            acc[rec["kind"]] += rec.get("duration_s", 0.0)
            if rec["kind"] == "VISIT":
                visits += 1
        seg = self._segment
        if seg and seg["day"] == day and seg["kind"] in acc:
            acc[seg["kind"]] += (now_ns - seg["start_ns"]) / NS
            if seg["kind"] == "VISIT":
                visits += 1
        out = dict(day=day,
                   walking_s=round(acc["WALKING"]),
                   stationary_s=round(acc["STATIONARY"]),
                   caregiver_visits=visits,
                   caregiver_visit_s=round(acc["VISIT"]),
                   unknown_unmonitored_s=round(acc["UNKNOWN"] + acc["INACTIVE"]),
                   empty_s=round(acc["EMPTY"]),
                   occupied_other_s=round(acc["OCCUPIED_OTHER"]),
                   bed_s=None, standing_s=None, resting_s=None,
                   unsupported=dict(
                       bed_s="No bed-area sensing in this configuration",
                       standing_s="Standing and resting are not separable: the engine only "
                                  "distinguishes STATIONARY from WALKING",
                       resting_s="Standing and resting are not separable: the engine only "
                                 "distinguishes STATIONARY from WALKING"),
                   note="Privacy-mode intervals are caregiver visit time, never resident "
                        "inactivity. Totals derive from confirmed transitions only.")
        return out

    # ---------------------------------------------------------------- snapshot
    def snapshot(self, now_ns, events_limit=60):
        with self.lock:
            day = _day(self.wall_ns(now_ns))
            dw = dict(self.doorway.last)
            dw["enabled"] = bool(self.config["doorway"].get("enabled"))
            dw["experimental"] = True
            dw["note"] = ("EXPERIMENTAL research detector. A stationary presence near the "
                          "doorway ESP32 requests a check-in; it never confirms one and "
                          "never identifies the person.")
            return dict(
                active=True, state=self.state, state_label=STATE_LABELS[self.state],
                state_since_utc=_utc(self.wall_ns(self.state_since_ns)) if self.state_since_ns else None,
                state_since_s=None if self.state_since_ns is None
                else round((now_ns - self.state_since_ns) / NS, 1),
                reason=self.state_reason,
                privacy=self.state == "PRIVACY",
                suppressed=self.suppressed, suppress_reason=self.suppress_reason,
                visit_started_utc=None if self.visit_start_ns is None
                else _utc(self.wall_ns(self.visit_start_ns)),
                request_basis=self.request_basis, door_open=self.door_open,
                assumption="Single-resident operating assumption for this demonstration; "
                           "occupancy is never counted or verified as exactly one person.",
                disclaimer=DISCLAIMER, capabilities=CAPABILITIES,
                activity_open=None if not self._activity else dict(
                    kind=self._activity["kind"],
                    since_s=round((now_ns - self._activity["since_ns"]) / NS, 1),
                    location=self._activity.get("location")),
                events=list(self.events)[-events_limit:],
                totals=self.totals(day, now_ns),
                doorway=dw, config=self.config)
