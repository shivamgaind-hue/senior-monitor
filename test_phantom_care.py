"""Care layer tests: state machine rules, privacy guarantees, timeline discipline,
daily totals, doorway detector (synthetic CSI), persistence and session redaction."""
import json

import numpy as np
import pytest

import phantom_care as C

NS = C.NS
T0 = 1_700_000_000_000_000_000  # fixed host-monotonic-like base (2023-11-14)


def dec(occ, label=None, rel="HIGH", mode="FULL", dis=False, conf=0.8):
    return dict(occupancy=occ, label=label, reliability=rel, mode=mode, confidence=conf,
                disagreement=dict(radars=dis))


def run(m, t, seconds, fn, step=0.5):
    for i in range(int(seconds / step)):
        m.update(t, fn(i * step), streams={}, live=True)
        t += int(step * NS)
    return t


def const(d):
    return lambda s: d


@pytest.fixture
def machine(tmp_path):
    # wall_offset_ns=0 keeps the synthetic epoch-based T0 deterministic in tests.
    return C.CareMachine(tmp_path / "care", wall_offset_ns=0)


# ---------------------------------------------------------------- state machine
def test_startup_uncertain_then_monitoring(machine):
    assert machine.state == "UNCERTAIN"
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"
    kinds = [e["kind"] for e in machine.events]
    assert "monitoring_recovered" in kinds


def test_startup_to_empty(machine):
    t = run(machine, T0, 5, const(dec("VACANT", "EMPTY")))
    assert machine.state == "EMPTY"


def test_empty_to_monitoring_needs_sustained_occupancy(machine):
    t = run(machine, T0, 5, const(dec("VACANT", "EMPTY")))
    assert machine.state == "EMPTY"
    t = run(machine, t, 2, const(dec("OCCUPIED", "STATIONARY")))  # < enter_s
    assert machine.state == "EMPTY"
    t = run(machine, t, 3, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"
    assert any(e["kind"] == "resident_entered" for e in machine.events)


def test_monitoring_to_empty_needs_sustained_vacancy(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    t = run(machine, t, 10, const(dec("VACANT", "EMPTY")))  # < exit_s
    assert machine.state == "MONITORING"
    t = run(machine, t, 12, const(dec("VACANT", "EMPTY")))
    assert machine.state == "EMPTY"
    assert any(e["kind"] == "resident_left" for e in machine.events)


def test_uncertain_on_unknown_and_recovery(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"
    unknown = dict(occupancy="UNKNOWN", label=None, reliability="NONE",
                   mode="UNAVAILABLE", disagreement={})
    t = run(machine, t, 9, const(unknown))
    assert machine.state == "UNCERTAIN"
    t = run(machine, t, 5, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"


def test_privacy_only_enters_via_confirm(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    with pytest.raises(ValueError):
        machine.confirm(t)
    machine.request_checkin(t, basis="manual_ui")
    assert machine.state == "CHECKIN_REQUESTED"
    machine.confirm(t)
    assert machine.state == "PRIVACY"
    assert machine.visit_start_ns is not None


def test_privacy_never_exits_on_timeout_vacancy_or_disturbance(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    machine.request_checkin(t, basis="manual_button")
    machine.confirm(t)
    # Long vacancy, unknown decisions, and simulated CSI disturbance must not exit.
    t = run(machine, t, 300, const(dec("VACANT", "EMPTY")))
    assert machine.state == "PRIVACY"
    t = run(machine, t, 30, const(dict(occupancy="UNKNOWN", label=None,
                                       reliability="NONE", mode="UNAVAILABLE",
                                       disagreement={})))
    assert machine.state == "PRIVACY"
    t = run(machine, t, 30, const(dec("OCCUPIED", "WALKING", dis=True)))
    assert machine.state == "PRIVACY"
    # Only explicit checkout exits.
    machine.checkout(t)
    assert machine.state == "CHECKOUT_PENDING"


def test_request_expiry_only_cancels_request(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    machine.request_checkin(t, basis="manual_ui")
    t = run(machine, t, 130, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"
    assert any(e["kind"] == "checkin_request_expired" for e in machine.events)


def test_request_rejected_in_privacy_and_uncertain(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    machine.request_checkin(t, basis="manual_ui")
    machine.confirm(t)
    with pytest.raises(ValueError):
        machine.request_checkin(t, basis="manual_ui")
    machine.checkout(t)
    with pytest.raises(ValueError):
        machine.request_checkin(t, basis="manual_ui")


def test_checkout_pending_auto_confirm_and_vacant_exit(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    machine.request_checkin(t, basis="manual_ui")
    machine.confirm(t)
    machine.checkout(t + NS)
    t = run(machine, t + 2 * NS, 9, const(dec("OCCUPIED", "STATIONARY")))
    assert machine.state == "MONITORING"
    assert any(e["kind"] == "resident_confirmed" and e.get("basis") == "radar_occupancy"
               for e in machine.events)
    # Second visit: room found vacant after checkout.
    machine.request_checkin(t, basis="manual_button")
    machine.confirm(t)
    machine.checkout(t + NS)
    t = run(machine, t + 2 * NS, 65, const(dec("VACANT", "EMPTY")))
    assert machine.state == "EMPTY"
    assert any(e["kind"] == "room_vacant_after_checkout" for e in machine.events)


# -------------------------------------------------------------------- timeline
def test_activity_segments_are_confirmed_transitions(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    t = run(machine, t, 4, const(dec("OCCUPIED", "WALKING")))   # opens after debounce
    t = run(machine, t, 6, const(dec("OCCUPIED", "STATIONARY")))
    started = [e for e in machine.events if e["kind"] == "activity_started"]
    stopped = [e for e in machine.events if e["kind"] == "activity_stopped"]
    acts = [e["activity"] for e in started]
    assert acts.count("WALKING") == 1 and acts.count("STATIONARY") >= 1
    assert any(e["activity"] == "WALKING" and e["duration_s"] > 0 for e in stopped)
    # No duplicate entries per inference window: one event per confirmed transition.
    assert len(started) == len({e["t_ns"] for e in started})


def test_suppression_on_sustained_radar_disagreement(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    t = run(machine, t, 12, const(dec("OCCUPIED", "WALKING", dis=True)))
    assert machine.suppressed
    assert any(e["kind"] == "individual_tracking_suppressed" for e in machine.events)
    # While suppressed, no new activity segments open.
    n = len([e for e in machine.events if e["kind"] == "activity_started"])
    t = run(machine, t, 6, const(dec("OCCUPIED", "STATIONARY", dis=True)))
    assert len([e for e in machine.events if e["kind"] == "activity_started"]) == n
    t = run(machine, t, 6, const(dec("OCCUPIED", "STATIONARY")))
    assert not machine.suppressed


def test_privacy_pauses_activity_timeline(machine):
    t = run(machine, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    machine.request_checkin(t, basis="manual_ui")
    machine.confirm(t)
    n = len([e for e in machine.events if e["kind"] == "activity_started"])
    t = run(machine, t, 10, const(dec("OCCUPIED", "WALKING")))
    assert len([e for e in machine.events if e["kind"] == "activity_started"]) == n
    snap = machine.snapshot(t)
    assert snap["privacy"] and snap["state"] == "PRIVACY"


# ---------------------------------------------------------------------- totals
def test_totals_visit_not_counted_as_inactivity(tmp_path):
    m = C.CareMachine(tmp_path / "care", wall_offset_ns=0)
    t = run(m, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    t = run(m, t, 6, const(dec("OCCUPIED", "WALKING")))
    m.request_checkin(t, basis="manual_ui")
    m.confirm(t)
    t = run(m, t + NS, 60, const(dec("OCCUPIED", "STATIONARY")))
    m.checkout(t)
    t = run(m, t + NS, 9, const(dec("OCCUPIED", "STATIONARY")))
    day = C._day(t)
    totals = m.totals(day, t)
    assert totals["caregiver_visits"] == 1
    assert totals["caregiver_visit_s"] >= 55
    assert totals["walking_s"] >= 2
    # Privacy time is visit time; it must not appear as stationary/unknown resident time.
    assert totals["stationary_s"] < totals["caregiver_visit_s"]
    assert totals["bed_s"] is None and totals["standing_s"] is None


# --------------------------------------------------------------------- doorway
def _pkts(rng, t, amp, n=20):
    return [dict(host_ns=t - int((1 - i / n) * NS), values=dict(spectrum=list(amp)))
            for i in range(n)]


@pytest.fixture
def doorway():
    rng = np.random.default_rng(7)
    base = rng.normal(30, 2, 56)
    m = C.CareMachine(None, wall_offset_ns=0)
    cal = []
    for i in range(10):
        cal += _pkts(rng, T0 + i * NS, base + rng.normal(0, 0.3, 56))
    m.doorway.capture_baseline(cal, T0)
    return m, rng, base


def test_doorway_requires_baseline():
    m = C.CareMachine(None, wall_offset_ns=0)
    out = m.doorway.update([], T0)
    assert out["baseline"] == "MISSING"
    assert out["classification"] is None


def test_doorway_presence_vs_pass_by(doorway):
    m, rng, base = doorway
    d = m.doorway
    t = T0 + 20 * NS
    for i in range(4):
        out = d.update(_pkts(rng, t, base + rng.normal(0, 0.3, 56)), t)
        t += int(0.5 * NS)
    assert out["classification"] is None
    # Walk-past: brief deviation with motion.
    cls = []
    for i in range(3):
        out = d.update(_pkts(rng, t, base + rng.normal(6, 3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    for i in range(4):
        out = d.update(_pkts(rng, t, base + rng.normal(0, 0.3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    assert "PASS_BY" in cls and "STATIONARY_PRESENCE" not in cls
    # Stationary presence: movement, then still deviation held past persist_s.
    shift = base.copy()
    shift[10:30] += 8
    cls = []
    for i in range(2):
        out = d.update(_pkts(rng, t, base + rng.normal(6, 3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    for i in range(12):
        out = d.update(_pkts(rng, t, shift + rng.normal(0, 0.3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    assert "STATIONARY_PRESENCE" in cls
    # Cooldown: an immediate second episode must not retrigger.
    for i in range(4):
        d.update(_pkts(rng, t, base + rng.normal(0, 0.3, 56)), t)
        t += int(0.5 * NS)
    cls = []
    for i in range(2):
        out = d.update(_pkts(rng, t, base + rng.normal(6, 3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    for i in range(12):
        out = d.update(_pkts(rng, t, shift + rng.normal(0, 0.3, 56)), t)
        cls.append(out["classification"])
        t += int(0.5 * NS)
    assert "STATIONARY_PRESENCE" not in cls


def test_doorway_trigger_only_requests_and_only_when_monitoring(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.normal(30, 2, 56)
    m = C.CareMachine(tmp_path / "care", wall_offset_ns=0)
    cal = []
    for i in range(10):
        cal += _pkts(rng, T0 + i * NS, base + rng.normal(0, 0.3, 56))
    t = run(m, T0 + 20 * NS, 5, const(dec("OCCUPIED", "STATIONARY")))
    m.capture_doorway_baseline(t, cal)
    # Feed the machine a doorway presence episode; it must REQUEST, never confirm.
    shift = base.copy()
    shift[10:30] += 8
    seq = ([(2, lambda t: _pkts(rng, t, base + rng.normal(6, 3, 56)))] +
           [(14, lambda t: _pkts(rng, t, shift + rng.normal(0, 0.3, 56)))])
    t += 2 * NS
    for steps, gen in seq:
        for i in range(steps):
            m.update(t, dec("OCCUPIED", "STATIONARY"), streams={},
                     doorway_packets=gen(t), live=True)
            t += int(0.5 * NS)
    assert m.state == "CHECKIN_REQUESTED"
    assert m.request_basis == "doorway_csi_experimental"
    req = [e for e in m.events if e["kind"] == "caregiver_checkin_requested"]
    assert req and req[0]["experimental"] is True


# --------------------------------------------------------------- persistence
def test_persistence_roundtrip(tmp_path):
    folder = tmp_path / "care"
    m = C.CareMachine(folder, wall_offset_ns=0)
    t = run(m, T0, 5, const(dec("OCCUPIED", "STATIONARY")))
    rng = np.random.default_rng(11)
    cal = []
    for i in range(10):
        cal += _pkts(rng, t + i * NS, rng.normal(30, 2, 56))
    m.capture_doorway_baseline(t + 10 * NS, cal)
    m.request_checkin(t + 11 * NS, basis="manual_button")
    assert (folder / "events.jsonl").is_file()
    m2 = C.CareMachine(folder, wall_offset_ns=0)
    assert m2.state == "CHECKIN_REQUESTED"
    assert m2.request_basis == "manual_button"
    assert m2.doorway.baseline is not None


# --------------------------------------------------------------- redaction
def test_redact_for_privacy_keeps_occupancy_drops_activity():
    rec = dict(kind="decision",
               phase8=dict(occupancy="OCCUPIED", label="WALKING", probabilities={"EMPTY": .1},
                           basis="radar occupancy", mode="FULL", reliability="HIGH"),
               experts={"radar2": dict(label="WALKING", p_occupied=.9)},
               tracker=dict(state="OCCUPIED", activity="WALKING"),
               spatial=dict(raw={"x": 1}, stabilized={"zone": "bed"}),
               cnn=dict(occupancy="OCCUPIED", label="WALKING", probabilities={}),
               comparison=dict(predictions={"wifi": dict(occupancy="OCCUPIED", label="WALKING",
                                                         probabilities={})}))
    out = C.redact_for_privacy(rec)
    assert out["privacy_redacted"] is True
    assert out["phase8"]["occupancy"] == "OCCUPIED"
    assert out["phase8"]["label"] is None and out["phase8"]["probabilities"] is None
    assert out["experts"]["radar2"]["p_occupied"] == .9
    assert out["experts"]["radar2"]["label"] is None
    assert out["spatial"]["stabilized"] is None
    assert out["comparison"]["predictions"]["wifi"]["occupancy"] == "OCCUPIED"
    assert out["comparison"]["predictions"]["wifi"]["label"] is None


def test_state_privacy_redaction():
    """The /api/state payload during PRIVACY keeps occupancy + health but drops
    activity labels, probabilities, spatial estimates and activity histories."""
    from phantom_app import UnifiedApp
    base = dict(
        decision=dict(occupancy="OCCUPIED", label="WALKING", probabilities={"EMPTY": .05},
                      reliability="HIGH", mode="FULL",
                      experts={"radar2": dict(label="WALKING", probabilities={},
                                              p_occupied=.9, reason=None)},
                      explanation=["Decision: WALKING"]),
        comparison=dict(predictions={"wifi": dict(occupancy="OCCUPIED", label="WALKING",
                                                  probabilities={}, p_occupied=.7)}),
        selected_decision=dict(occupancy="OCCUPIED", label="WALKING", probabilities={}),
        decision_history=[dict(t=1, wifi=dict(occupancy="OCCUPIED", label="WALKING"),
                               combined=dict(occupancy="OCCUPIED", label="WALKING"))],
        history=[dict(t=0, occupancy="OCCUPIED", label="WALKING")],
        track=dict(state="OCCUPIED", activity="WALKING"),
        spatial=dict(estimate={"zone": "bed"}, stabilized={"zone": "bed"}, range_debug=[1]),
        activity=dict(available=True), anomalies=[{"kind": "x"}],
    )
    out = UnifiedApp._privacy_redact_state(base)
    assert out["privacy_redacted"] is True
    assert out["decision"]["occupancy"] == "OCCUPIED"
    assert out["decision"]["label"] is None
    assert out["decision"]["experts"]["radar2"]["p_occupied"] == .9
    assert out["decision"]["experts"]["radar2"]["label"] is None
    assert out["comparison"]["predictions"]["wifi"]["occupancy"] == "OCCUPIED"
    assert out["comparison"]["predictions"]["wifi"]["label"] is None
    assert out["decision_history"][0]["wifi"]["label"] is None
    assert out["decision_history"][0]["wifi"]["occupancy"] == "OCCUPIED"
    assert out["history"][0]["label"] is None
    assert out["track"]["state"] == "OCCUPIED" and out["track"]["activity"] is None
    assert out["spatial"]["stabilized"] is None
    assert out["activity"]["available"] is False
    assert out["anomalies"] is None


def test_wall_clock_offset_applied():
    """The app feeds host monotonic ns; events, days and totals must use wall time."""
    import time as _t
    m = C.CareMachine(None)  # default: real wall offset, like the running studio
    t = _t.monotonic_ns()
    for i in range(10):
        m.update(t + i * int(0.5 * NS), dec("OCCUPIED", "STATIONARY"), streams={}, live=True)
    e = m.events[-1]
    assert e["utc"][:4] == _t.strftime("%Y", _t.gmtime())
    assert e["day"] == _t.strftime("%Y-%m-%d")
    snap = m.snapshot(t + 10 * NS)
    assert snap["totals"]["day"] == e["day"]
    assert snap["state_since_utc"][:4] == e["utc"][:4]


def test_config_validation():
    m = C.CareMachine(None, wall_offset_ns=0)
    with pytest.raises(ValueError):
        m.apply_config({"exit_s": 1})  # below limit
    m.apply_config({"exit_s": 30, "doorway": {"enabled": False}})
    assert m.config["exit_s"] == 30.0
    assert m.config["doorway"]["enabled"] is False
    snap = m.snapshot(T0)
    assert snap["capabilities"]["counts"] is False
    assert "operating assumption" in snap["assumption"]
