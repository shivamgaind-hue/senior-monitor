"""Classroom prototype: tracker rules, device-sim separation, scenario discipline."""
import json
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
