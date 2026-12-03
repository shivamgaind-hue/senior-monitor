# PHANTOM Care — Single-Resident Monitoring and Caregiver Protocol

**Controlled research prototype. Not a validated medical monitoring or emergency
response system. Single occupancy is an operating assumption for the controlled
demonstration, not a verified sensor measurement; the system never counts people.**

This document describes the care layer added to the original PHANTOM adaptive-fusion
studio (tag `baseline-pre-spatial-fusion`). The inference architecture is unchanged:
the Wi-Fi-only, radar-only and combined predictions, the radar maps, and every
existing dashboard surface run exactly as before. The care layer consumes the
combined engine's decisions and never feeds anything back into inference.

## What was added

| Piece | Location |
|---|---|
| Care state machine, timeline, totals, doorway detector | `phantom_care.py` |
| App wiring (tick hook, `/api/care_*` actions, privacy redaction) | `phantom_app.py` |
| Homepage Care panel (Command Center tab) | `phantom_app.html` |
| Tests (21) | `test_phantom_care.py` |
| Persistent journals | `<data>/care/{events,segments,doorway}.jsonl`, `state.json` |

## Hardware placement

Target single-resident installation:

- **One ESP32 transmitter outside the room, near the doorway.**
- **One ESP32 receiver inside the room, preferably opposite the doorway.**
- **One mmWave radar inside the room.**
- **The existing acquisition computer.**

The acquisition chain is unchanged: the existing USB-serial collector and the
wireless (UDP) acquisition both keep working; the studio tails the collector
journals read-only as before. No firmware changes are required for the care layer
itself.

**Open investigation: does the outside-to-inside CSI link carry enough information
to recognize activity inside the room?** The link now crosses the wall/doorway, so
the CSI expert's training placement (both devices inside the original room) no
longer matches. The doorway detector and the physical test below are the evidence
path: they record deviation/motion features for every protocol step so indoor
activity recognition with an exterior TX can be measured rather than assumed.

**Recalibrate after any hardware move.** Order matters:

1. Re-run the existing empty-room CSI reference: Wi-Fi Intelligence page →
   "Optional empty-room reference" (requires leaving the room empty ~25 s).
2. Capture the doorway baseline with the doorway area empty: Care panel →
   "Recapture doorway baseline" (~10 s of CSI is used).
3. Only then enable/use the doorway detector's check-in requests.

## Caregiver check-in protocol

States: **Room empty → Resident monitoring active ⇄ Caregiver check-in requested →
Caregiver privacy mode → Caregiver checkout / resident confirmation**, plus
**Monitoring uncertain or degraded** from any non-privacy state.

- A check-in **request** can come from the manual button (homepage or a future
  physical button) or from the EXPERIMENTAL doorway detector. A request is never an
  identification: a person near the ESP32 is not assumed to be a caregiver.
- Privacy mode starts **only** when the caregiver explicitly confirms ("Confirm
  arrival · start privacy").
- Privacy mode ends **only** when the caregiver explicitly checks out. No timeout,
  no vacancy, no CSI disturbance, no sensor dropout can exit it (enforced in
  `phantom_care.CareMachine` and covered by tests).
- During privacy mode the homepage hides detailed activity predictions and resident
  maps, the resident activity timeline pauses, the live session journal records
  occupancy and sensor health only (activity detail redacted), and the visit's start
  and end times are logged. `/api/state` carries `privacy_redacted: true`.
- After checkout the system waits for **resident confirmation**: either sustained
  radar-backed occupancy (auto, ~8 s) or the explicit "Resident confirmed" control.
  If the room reads vacant for ~60 s after checkout, it transitions to empty with a
  note to confirm with the resident. These thresholds are configurable
  (`/api/care_config`).

If conditions are uncertain (state UNCERTAIN) or the dual radars disagree on
occupancy for a sustained period (EXPERIMENTAL heuristic: an additional person may
be present; the system cannot count people), **individual tracking is suppressed**
and the timeline says so instead of producing per-person narratives.

## Doorway check-in detector (EXPERIMENTAL)

Heuristic, per ~0.4 s tick over the trailing ~1 s of CSI packets:

- **Amplitude deviation** from the captured doorway baseline, in robust-sigma
  (median/MAD) units per subcarrier, averaged.
- **Motion index**: 1 − correlation of successive 1 s mean-amplitude vectors
  (walking-scale movement).
- **Temporal stability**: correlation of successive deviation vectors.

Episode logic: a deviation episode opens above `dev_threshold` (2.5σ). Motion
followed by a stationary deviation held for **4 s** (`persist_s`) classifies
**STATIONARY_PRESENCE** and fires one check-in *request* (60 s cooldown). Episodes
under 2 s with high motion classify **PASS_BY**; sustained high motion classifies
**INTERIOR_MOTION** (resident moving inside, not a doorway event). Everything is
logged per-tick to `doorway.jsonl` for offline analysis.

Deliberate limitations: it cannot distinguish a caregiver from anyone else standing
near the ESP32; open-vs-closed door changes the channel and is recorded as an
operator annotation (Door: open/closed buttons), not sensed; the detector requests,
never confirms. **More reliable alternatives to investigate:** an authenticated BLE
caregiver badge, or a dedicated physical check-in button wired as a digital input —
both would replace the CSI heuristic as the trigger while keeping the same
protocol states.

Tuning: `/api/care_doorway` accepts `enabled`, `persist_s`, `dev_threshold`,
`pass_max_s`, `motion_low`, `motion_high`, `cooldown_s`.

## Physical test protocol

Consenting research sessions only. Record ground truth with the Care panel "Mark"
box (labels below) and, when useful, the existing occupancy/activity truth buttons.
Suggested ~45 s per step unless noted. Analyze `events.jsonl`, `doorway.jsonl` and
the session journal afterwards.

| # | Step | Mark label | Watch / measure |
|---|---|---|---|
| 1 | Empty room (60 s) | `step 1: empty room` | No check-in request; care state → Room empty |
| 2 | Resident standing inside | `step 2: resident standing` | Monitoring active; stationary segment opens; no request |
| 3 | Resident walking inside | `step 3: resident walking` | Walking segment; doorway classifies INTERIOR_MOTION, no request |
| 4 | Resident resting inside (seated/lying, ~2 min) | `step 4: resident resting` | Stationary; no request; (bed/lying unsupported — expected) |
| 5 | Second person walks past the doorway outside | `step 5: walk past doorway` | Doorway PASS_BY; **no request** (false-activation check) |
| 6 | Second person stands near the exterior ESP32 for 4 s | `step 6: stand at exterior tx 4s` | Request fires; **latency** = mark→request time (missed-check-in check) |
| 7 | Second person stands elsewhere in the hallway (away from ESP32) | `step 7: stand elsewhere hallway` | No request, or much weaker deviation (fingerprint specificity) |
| 8 | Caregiver check-in (manual or step-6 trigger), confirm, enter, ~60 s visit | `step 8: caregiver visit` | Request → confirm → privacy; activity hidden, timeline paused, occupancy continues |
| 9 | Caregiver checkout; resident confirmation | `step 9: checkout + resident confirm` | Privacy exits **only** on checkout; auto radar confirm (~8 s) or manual |
| 10 | Door opens and closes, nobody visits | `step 10: door open close` | Mark Door open/closed buttons; no request expected (door-motion check) |
| 11 | Resident moves inside while hallway movement happens | `step 11: simultaneous inside + hallway` | Interior activity continues; no spurious request |

Repeat steps 2–4 with the transmitter inside the room (original placement) as a
control to measure the **effect of exterior TX placement on indoor activity
recognition** (compare the Wi-Fi-only card and the CSI expert's P(occupied)).

**Metrics to report:** false activations (requests in steps 1–5, 7, 10, 11), missed
check-ins (step 6 without a request), detection latency (mark → request timestamp),
and indoor recognition degradation vs the control placement. Do not claim detection
performance without these held-out, labeled sessions.

## API summary

```
POST /api/care_checkin          {"basis": "manual_ui"|"manual_button", "confirmed": bool}
POST /api/care_confirm          {}            # request -> privacy (only way in)
POST /api/care_cancel           {}
POST /api/care_checkout         {}            # privacy -> checkout (only way out)
POST /api/care_resident_confirm {}
POST /api/care_door             {"open": bool}
POST /api/care_mark             {"label": "...", "note": "...", "occupancy"/"activity": optional passthrough}
POST /api/care_doorway          {"enabled": bool, ...thresholds}
POST /api/care_doorway_baseline {}            # recapture with doorway empty
POST /api/care_config           {"exit_s": 30, ...}   # validated ranges
GET  /api/state → .care                       # state, events, totals, doorway, capabilities
```
