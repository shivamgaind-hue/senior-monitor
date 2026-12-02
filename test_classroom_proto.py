"""Classroom prototype: tracker rules, device-sim separation, scenario discipline."""
import json
import time
from pathlib import Path

import pytest

import classroom_proto as CP

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "experiments/overnight-20261201/dataset/dataset-meta.json").read_text())
TRAIN_IDS = {t["trial_id"] for t in META["trials"] if t.get("split") == "train"}


def est(count, conf=0.95, occ=None):
    return dict(count=count, count_conf=conf,
                count_probs={str(count): conf}, cls3="STATIONARY",
                occ=occ or ("EMPTY" if count == 0 else "OCCUPIED"), occ_conf=conf)


# ------------------------------------------------------------- tracker rules

def test_vacancy_requires_sustained_confident_empty():
    tr = CP.ClassroomTracker(vacant_k=4)
    for _ in range(3):
        tr.update(est(1))
    assert tr.state == tr.OCCUPIED
    for i in range(3):                      # fewer than vacant_k empties
        tr.update(est(0))
    assert tr.state == tr.VACANCY_PENDING   # not yet confirmed
    tr.update(est(0))                       # 4th consecutive confident empty
    assert tr.state == tr.CONFIRMED_VACANT
    kinds = [e["event"] for e in tr.events]
    assert "LAST_PERSON_LEAVING" in kinds and "VACANCY_CONFIRMED" in kinds
    assert tr.last_departed is not None


def test_stationary_person_is_never_absent():
    """count>=1 predictions (even perfectly STATIONARY) block vacancy forever."""
    tr = CP.ClassroomTracker(vacant_k=3)
    for _ in range(50):
        tr.update(est(1))                   # stationary, count 1
    assert tr.state == tr.OCCUPIED
    assert tr.last_departed is None


def test_missing_data_is_not_vacancy_evidence():
    tr = CP.ClassroomTracker(vacant_k=3)
    for _ in range(3):
        tr.update(est(1))
    for _ in range(20):
        assert tr.update(None) is None      # no windows: freeze, no drift
    assert tr.state == tr.OCCUPIED


def test_low_confidence_empty_does_not_confirm():
    tr = CP.ClassroomTracker(vacant_k=3, empty_conf=0.6)
    for _ in range(3):
        tr.update(est(1))
    for _ in range(10):
        tr.update(est(0, conf=0.4))         # ambiguous empties
    assert tr.state != tr.CONFIRMED_VACANT
    assert tr.last_departed is None


def test_count_hysteresis_and_reentry():
    tr = CP.ClassroomTracker(enter_k=2, vacant_k=2, count_k=2)
    tr.update(est(1)); tr.update(est(1))
    assert tr.count == 1
    tr.update(est(2))                       # single window: not enough
    assert tr.count == 1
    tr.update(est(2))                       # second agreeing window
    assert tr.count == 2
    for _ in range(3):
        tr.update(est(0))
    assert tr.state == tr.CONFIRMED_VACANT
    tr.update(est(1)); tr.update(est(1))
    assert tr.state == tr.OCCUPIED
    assert any(e["event"] == "REENTERED" for e in tr.events)


# ------------------------------------------------------------- device sim

def test_device_inventory_is_marked_simulated_and_never_blocks_vacancy():
    svc = CP.ClassroomService()
    svc.set_scenario("empty")
    svc.devsim.set_present("phone_1", True)     # device stays in the room
    svc.devsim.tick()
    inv = svc.devsim.inventory()
    d = next(x for x in inv if x["id"] == "phone_1")
    assert d["simulated"] is True and d["status"] == "PRESENT"
    assert d["location"]["simulated"] is True
    # humans empty + device present: vacancy must still confirm
    for _ in range(8):
        st = svc.step()
    assert st["room"]["status"] == "VACANT"
    assert st["devices"]["counts"]["simulated"] is True


def test_device_control_changes_truth_not_predictions():
    svc = CP.ClassroomService()
    svc.set_scenario("empty")
    svc.device_control("laptop_2", "present", value=True)
    svc.devsim.tick()
    counts = svc.devsim.counts()
    assert counts["laptops"] == 1 and counts["phones"] == 0
    st = svc.state()
    assert st["human"]["count"] in (None, 0)   # human side untouched


# ------------------------------------------------------------- scenario discipline

def test_scenarios_use_train_trials_only_and_mark_stitching():
    svc = CP.ClassroomService()
    svc._ensure()
    for name, spec in CP.SCENARIOS.items():
        svc.set_scenario(name)
        for seg in svc.segments:
            assert seg["trial_id"] in TRAIN_IDS, (name, seg)
        assert svc.state()["scenario"]["stitched"] == bool(spec.get("stitched"))


def test_empty_scenario_reaches_vacant_on_real_csi():
    svc = CP.ClassroomService()
    svc.set_scenario("empty")
    st = None
    for _ in range(30):
        st = svc.step()
        if st["room"]["status"] == "VACANT":
            break
    assert st["room"]["status"] == "VACANT"
    assert st["human"]["simulated"] is False


def test_unknown_scenario_rejected():
    svc = CP.ClassroomService()
    with pytest.raises(KeyError):
        svc.set_scenario("nope")


# ------------------------------------------------------------- live mode


def _write_journal(path, packets):
    """Synthetic collector journal: csi_packet lines from a recorded trial,
    using the exact 256-byte payload layout + carrier offsets the decoder expects."""
    import base64
    import zlib

    import numpy as np
    from csi_metrics import CARRIERS
    ds = CP.load_dataset()
    t = ds["T004__csi_t"].astype("float64")[:packets]
    z = ds["T004__csi_z"][:packets]
    lines = []
    for i in range(len(t)):
        buf = bytearray(256)
        for ci, k in enumerate(CARRIERS):
            off = 2 * (64 + k % 64)
            buf[off] = int(np.real(z[i, ci])) & 0xFF
            buf[off + 1] = int(np.imag(z[i, ci])) & 0xFF
        payload = bytes(buf)
        head = f"CSI_B64,1,-50,0,0,0,0,0,0,0,0,0,{len(payload)},0,"
        crc = zlib.crc32(payload, zlib.crc32(head.encode()))
        raw = (head + f"{crc:08x}," + base64.b64encode(payload).decode()).encode().hex()
        lines.append(json.dumps({"kind": "csi_packet",
                                 "payload": {"host_ns": int(t[i]), "raw_hex": raw}}))
    path.write_text("\n".join(lines) + "\n")


def test_live_source_windows_and_crc_gate(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 120)                      # ~6 s of 20 Hz CSI
    src = CP.LiveCsiSource(j)
    w = src.poll_window()
    assert w is not None and w["z"] is not None
    assert w["z"].shape == (80, 56) and w["coverage"] >= 0.9
    # corrupt every line's payload -> CRC fails -> skipped, never inferred
    bad = tmp_path / "bad.jsonl"
    corrupted = []
    for line in j.read_text().splitlines():
        e = json.loads(line)
        raw = e["payload"]["raw_hex"]
        e["payload"]["raw_hex"] = ("00" if raw[:2] != "00" else "ff") + raw[2:]
        corrupted.append(json.dumps(e))
    bad.write_text("\n".join(corrupted) + "\n")
    src2 = CP.LiveCsiSource(bad)
    assert src2.poll_window() is None and src2.skipped_bad > 0


def test_live_mode_disables_replay_and_sim(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 120)
    svc = CP.ClassroomService()
    svc.set_mode("live", journal_path=str(j))
    st = svc.state()
    assert st["mode"] == "live" and st["devices"]["counts"]["simulated"] is False
    assert "LIVE" in st["human"]["source"]
    with pytest.raises(RuntimeError):
        svc.set_scenario("two-enter")
    with pytest.raises(RuntimeError):
        svc.device_control("phone_1", "present", value=True)
    svc.set_mode("replay")
    assert svc.state()["mode"] == "replay"
    svc.set_scenario("two-enter")             # works again in replay


def test_live_predictions_are_journaled(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 200)
    svc = CP.ClassroomService()
    svc.set_mode("live", journal_path=str(j))
    svc._pred_fh.close()
    svc._pred_fh = open(svc.pred_log_path, "a")   # keep same path after test close
    try:
        for _ in range(3):
            svc.step()
    finally:
        svc.set_mode("replay")
    recs = [json.loads(l) for l in open(svc.pred_log_path)]
    preds = [r for r in recs if r.get("kind") == "prediction"]
    assert preds and all("wall_utc" in r and "t_ns" in r for r in preds)
    assert all("count" in r and "count_conf" in r for r in preds)


def test_live_devices_heartbeat_lifecycle():
    eng = CP.LiveDeviceEngine()
    eng.heartbeat("shivam_iphone", dtype="phone", ip="192.168.4.20", now=1000.0)
    inv = eng.inventory(now=1010.0)
    assert inv[0]["status"] == "PRESENT" and inv[0]["simulated"] is False
    assert inv[0]["location"] is None and "UNAVAILABLE" in inv[0]["localization"]
    assert eng.counts(now=1010.0)["phones"] == 1
    assert eng.inventory(now=1000.0 + 100)[0]["status"] == "STALE"
    assert eng.counts(now=1000.0 + 100)["phones"] == 0   # stale != present
    assert eng.inventory(now=1000.0 + 400)[0]["status"] == "UNOBSERVED"


def test_infra_excluded_unless_explicitly_enrolled():
    eng = CP.LiveDeviceEngine()
    # ESP32 boards and the collector computer are infrastructure, never devices
    for ip in ("192.168.4.1", "192.168.4.2", "192.168.4.7", "192.168.4.10"):
        r = eng.heartbeat("sneaky", dtype="phone", ip=ip, now=1000.0)
        assert r["recorded"] is False and r["excluded"] == "infrastructure"
    assert eng.counts(now=1001.0)["total"] == 0
    excl = eng.excluded(now=1001.0)
    assert len(excl) == 4 and all(e["attempts"] == 1 for e in excl)
    # explicit owner enrollment overrides, flagged as an infra test device
    r = eng.heartbeat("collector_mac", dtype="laptop", ip="192.168.4.10",
                      now=1002.0, enroll=True)
    assert r["recorded"] is True and r["enrolled_test_device"] is True
    inv = eng.inventory(now=1003.0)
    assert inv[0]["enrolled_test_device"] is True
    assert eng.counts(now=1003.0)["laptops"] == 1


def test_zone_estimator_method_and_unavailable_input():
    import hdi_room
    ze = CP.ZoneEstimator(hdi_room.classroom_default())
    # no real multi-receiver RSSI on deployed firmware -> honest None
    assert ze.estimate(None) is None
    assert ze.estimate({}) is None
    assert ze.estimate({"N2": -55}) is None            # one node can't centroid
    # SIMULATED verification vector (method check only, not a measurement):
    # strong near N2 (7.7, 0.3), weak elsewhere -> point near N2's corner
    est = ze.estimate({"N2": -45, "N3": -80, "N4": -85, "N1": -88})
    assert est is not None and est["n_nodes"] == 4
    assert est["x"] > 4.0 and est["y"] < 5.0           # pulled toward N2


def test_board3_listener_hmac_journal_and_rejection(tmp_path):
    import phantom_wireless as W
    key = bytes.fromhex("00" * 32)
    lst = CP.Board3Listener(tmp_path / "b3.jsonl", bind="127.0.0.1", port=0,
                            key=key).start()
    try:
        port = lst.bound_port
        send = W.sender(key, ("127.0.0.1", port), "00:11:22:33:44:55")
        for i in range(5):
            send(1_000_000 + i * 500_000,
                     [f"PHANTOM_LINKS_V1,0,{100 + i},0.31,{200 + 2 * i},0.27"])
            time.sleep(0.03)
        # wrong key -> HMAC tag mismatch -> counted bad, never delivered
        bad_send = W.sender(b"\x01" * 32, ("127.0.0.1", port), "00:11:22:33:44:55")
        bad_send(2_000_000, ["PHANTOM_LINKS_V1,0,999,0.5,999,0.5"])
        deadline = time.time() + 3
        while time.time() < deadline and (lst.received < 5 or lst.bad < 1):
            time.sleep(0.05)
        snap = lst.snapshot()
        assert lst.received == 5 and lst.bad == 1 and lst.gaps == 0
        assert snap["rate_hz"] > 0 and snap["last_record_fields"][0] == "0"
        assert snap["last_addr"] == "127.0.0.1"
        assert "UNVERIFIED" in snap["schema_note"]
        lines = (tmp_path / "b3.jsonl").read_text().splitlines()
        assert len(lines) == 5 and all("PHANTOM_LINKS_V1" in l for l in lines)
    finally:
        lst.stop()


def test_live_source_atomic_append_and_self_heal(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 120)
    # a malformed csi_packet (no host_ns, truncated payload) must be skipped,
    # never half-appended (2026-12-02 wedge: t/z divergence -> np.interp error)
    with open(j, "a") as fh:
        fh.write(json.dumps({"kind": "csi_packet",
                             "payload": {"raw_hex": "abcd"}}) + "\n")
    src = CP.LiveCsiSource(j)
    w = src.poll_window()
    assert w is not None and w["z"] is not None
    assert len(src._t) == len(src._z) and src.skipped_bad >= 1
    # forced divergence self-heals instead of raising "fp and xp" forever
    import numpy as np
    src._t = np.append(src._t, src._t[-1] + 5e7)
    w2 = src.poll_window()
    assert len(src._t) == len(src._z)
    assert getattr(src, "resyncs", 0) >= 1


def test_live_state_exposes_inference_counter_series_and_truth(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 200)
    svc = CP.ClassroomService()
    svc.set_mode("live", journal_path=str(j))
    try:
        for _ in range(3):
            svc.step()
        st = svc.state()
        assert st["live"]["infer_count"] >= 1
        lp = st["live"]["last_prediction"]
        assert lp and lp["n"] == st["live"]["infer_count"] and "wall_utc" in lp
        ser = st["live"]["csi_series"]
        assert ser and len(ser["amp"]) == 90 and len(ser["motion"]) == 90
        assert any(v is not None for v in ser["amp"])
        r = svc.mark_truth("experiment: empty_room start")
        assert r["recorded"] is True
        kinds = [json.loads(l).get("kind") for l in open(svc.pred_log_path)]
        assert "truth" in kinds and "prediction" in kinds
    finally:
        svc.set_mode("replay")


def test_live_state_reports_boards_and_links(tmp_path):
    j = tmp_path / "events.jsonl"
    _write_journal(j, 120)
    svc = CP.ClassroomService()
    svc.set_mode("live", journal_path=str(j))
    try:
        st = svc.state()
        boards = {b["node"]: b for b in st["boards"]}
        assert set(boards) == {"N1", "N2", "B3"}
        assert boards["N1"]["role"] == "tx" and boards["N2"]["role"] == "rx"
        assert "UNKNOWN" in boards["B3"]["firmware"]
        links = {l["id"]: l for l in st["links"]}
        assert links["N1->N2"]["used_for_inference"] is True
        assert links["N1->B3"]["used_for_inference"] is False
        assert "UNAVAILABLE" in st["devices"]["zone_estimation"]
        assert st["devices"]["excluded_infra"] == []
    finally:
        svc.set_mode("replay")
    assert svc.state()["boards"] is None
