# Decisions

Each entry: the decision, why, what was rejected, and known limitations.
Status is `accepted` or `provisional` (to be confirmed by an experiment in a milestone).

---

## D1. Camera position: directly behind the player (rear view) — accepted

**Decision.** v1 accepts only videos filmed from directly behind the player, camera on a
tripod behind the baseline, roughly at chest height.

**Why.**
- Professional practice footage on the web is mostly filmed from behind the baseline, so the
  reference data and the visitor's data come from the same viewpoint.
- The rear view measures the two quantities v1 cares about: lateral distance from the body
  (too close / too far) and contact height.
- Near contact, the wrist moves mostly *forward* (toward the net, i.e. along the camera axis).
  Lateral and vertical positions change slowly, so a one-frame error in the contact frame
  changes the rear-view metrics far less than it would change a side-view "early/late" metric.
  This matters because pro footage is often only 25–30 fps.
  **Corrected by M3 data (2026-12-20):** "slowly" was too optimistic. At contact the wrist
  still moves ~10 torso lengths per second in the image (up and across), so one frame at
  30 fps shifts the wrist metric by a median 0.29–0.36 torso lengths, 2–3x the spread of the
  test player's own contacts. At 120/240 fps one frame is 0.05–0.09. The argument still holds
  relative to a side view (where the forward motion itself would be measured), but frame
  timing matters for the rear-view metrics too; see D6.

**Rejected.** Side view: measures early/late and height, but pro side-view footage is rarer
and the early/late metric is very sensitive to contact-frame error at low frame rates.

**Limitations.**
- Cannot measure early/late (contact in front of or behind the body) — the most common
  amateur problem. Future options: a second, side-view phone synchronized by audio, or an
  experimental proxy from shoulder rotation at contact.
- Perspective: the contact point is in front of the hips (farther from the camera), so its
  image offset is slightly shrunk. Similar camera distances for visitors and pros reduce, but
  do not remove, this bias.

## D2. Scope of v1 — accepted

- Forehand only, right-handed only (left-handed later via horizontal mirroring).
  Left-handed pro contacts in the compilation are excluded from the reference in v1, not
  deleted: `pro_video1.mp4` frames 245/246 (Shelton) keep their contact label, get no ball
  click, and M4 must leave them out (2026-12-20). Mirroring them is
  for later.
- Open, semi-open and closed stances are all accepted.
- One hitter in frame. Pro reference clips: baseline rally forehands, not running or
  defensive shots, because shot context (incoming ball height, being stretched wide) changes
  the contact point legitimately.

**Development data vs. target use (added 2026-12-19).** The videos of the test player so far are
self-fed drop hits (the hitter tosses the ball and hits it after the bounce), chosen because
they are easy to record alone. The target use is a forehand against an incoming ball (fed
from the other side or in a rally). Consequences:
- Fine for developing and evaluating pose (M1) and contact-frame detection (M2), which only
  need correct frames and timing.
- Not a fair input for the comparison with pros (M4/M5): a drop feed is slow, bounces at a
  height and distance the hitter chose, so its contact point is expected to differ from a
  rally forehand for reasons that are not technique. Percentiles on drop-hit data are used
  only to check that the pipeline runs and gives plausible numbers, not as feedback on the
  player's technique.
- Before the feedback is judged (M5), record at least one session against fed or rally
  balls with the same camera setup.

## D3. Pose model and repository license — accepted (confirmed in M1)

**Decision.** Use RTMPose through `rtmlib` (ONNX Runtime, Apache-2.0) as the pose model, and
release this repository under the MIT license.

**Why.**
- License: Ultralytics YOLO-pose is AGPL-3.0. Importing it would put the whole project under AGPL and keep others from using the code in a closed
  product without a paid license. Apache-2.0 models keep the project MIT.
- `rtmlib` runs RTMPose without installing `mmcv`/`mmpose`, which are hard to install on
  Apple Silicon. Runs on CPU of an M2 MacBook Pro (8 GB RAM).
- RTMPose is a two-stage top-down model (person detector + pose on the crop), which handles
  multiple people in pro footage (opponent, coach) better than single-person models.
- Whole-body variants include hand keypoints, which may give a better contact proxy than the
  wrist.

**Rejected.**
- Ultralytics YOLO-pose: used in the first prototype, easy to use, but AGPL-3.0 (see above).
  Kept as the fallback if RTMPose is too slow or does not install.
- MediaPipe Pose (Apache-2.0): fast, but designed for single-person, close-range use; tracking
  can lock onto the wrong person in pro footage.

**Confirmed in M1 (M2 MacBook Pro, 8 GB).**
- Models: YOLOX-m person detector + RTMPose-x (384x288, body7 training data), 17 COCO
  keypoints.
- Speed per 1080p frame: detector 243 ms on CPU (fails under CoreML: output shape
  mismatch); RTMPose-x 131 ms on CPU, 20 ms with CoreML; RTMPose-m 18 ms CPU / 7 ms CoreML.
- RTMPose-x vs -m on the same contact frame: wrist position within 2 px, but confidence 0.92
  vs 0.56, so we use -x with CoreML.
- With the detector every 10 frames, the full pipeline runs at 50–56 ms per frame:
  about 2.5–3 min for a 100 s, 30 fps video. A 120 fps video will take 4x as long; if that is
  too slow, run pose only in a window around each contact.
- On all 66 labeled contact frames of the test player the right wrist was on the wrist (visual check),
  with confidence 0.79–0.98.

**Update (2026-12-22).** With nobody in the picture the detector ran on every frame (240 ms). After 3
misses in a row it now runs only every `detect_every` frames, as it does when a player is tracked.

**Update (2026-12-22): RTMPose-x stays, the page searches for the person every 30 pose frames.** Tested against our
labels (R14). RTMPose-m is 3x faster on a CPU, but the wrist is less steady after the hit: 4 of 141 forehands
lost, 3 of them because a frame 5–10 frames late was taken, which gives a wrong contact point without
any warning. Searching every 30 instead of 10 frames changes nothing in the results and saves a third of
the time on the Mac. `run_pose.py` keeps 10: the pro videos have cuts. Open, for a server without a GPU:
the small model on the whole video to find the swings, then RTMPose-x only around them.

**Update (2026-12-26): two-stage pose on the page (`two_stage.py`, R15).** RTMPose-m follows the player
through the whole video; RTMPose-x runs only from 0.7 s before to 0.5 s after each wrist peak that may
be a forehand, 14–25% of the frames. Only these frames can become a contact, and the keypoints used for
the contact point come from RTMPose-x.
- *Why it works where the small model alone failed:* the small model sees every swing, it only times some of
  them wrongly (up to 0.35 s late). So its job is reduced to "look here", and the sound is searched farther
  back (0.4 s instead of 0.15 s) than in the final detection. With 0.15 s one forehand is lost.
- *Window size from the rules, not fitted:* late peak (0.35 s) + forehand-side rule (0.25 s) before, crossing
  rule (0.3 s) after, plus a margin. In the simulation smaller windows (0.5 s before, 0.35 s after) also
  found all 141, so the choice is not on an edge.
- *Boxes from the small model's track:* no second person search, and both models follow the same person.
- *One code path:* also used with CoreML on the Mac, so that what we test locally is what the server runs.
- *Rejected:* searching for loud hits in the sound first (no answer for videos without sound, and the
  opponent's hits add candidates); more candidates per second (gap 0.5 or 0.3 s: same forehands found, up
  to 8 extras); a second person search in every window (0.25 s each, no gain).
- *Not changed:* `run_pose.py` and the pro reference keep RTMPose-x on every frame.
- *Result with the real models:* 141 of 141, 5 extras, contact points within 0.02 (middle 90%), 37–53% of the CPU time.

## D4. No model training; compare against a pro reference distribution — accepted

**Decision.** Use a pretrained pose model and compare the player's metrics with the
statistical distribution of the same metrics over 20–50 pro forehands (percentiles).
No classifier is trained.

**Why.** 20–50 samples are far too few to train a model, and there are only positive examples
(pros), no labeled "bad" forehands. A reference distribution is the honest one-class approach
and is fully explainable. With more data: 2-D Mahalanobis distance on (lateral, height), and
nearest-neighbor retrieval ("your contact is closest to pro clip #12").

**Update (2026-12-29).** There are 468 labeled contacts now; a small trained model that finds the contact *frame* is planned. The
comparison with the pros stays a distribution.

## D5. Feedback text: rules first, LLM rephrasing later — accepted

**Decision.** v1 generates feedback from rule templates based on percentiles. In M5 an
optional LLM layer rewrites the computed result into coaching language.

**Constraint.** The LLM receives the computed numbers and verdicts and only rephrases them; it
never produces or changes numbers. The rule-based text remains the fallback.

## D6. Contact-point definition and normalization — accepted (the ball)

**Decision.**
- Contact point ≈ right wrist keypoint at the contact frame (the racket face center is hard to
  detect). Possible upgrade: detect the ball near the racket at the contact frame. (Superseded
  by the update below: the ball is the target.)
- Reference point: midpoint of the hips (stable and visible from behind; feet are often
  occluded or blurred).
- Unit: torso length = distance from shoulder midpoint to hip midpoint (less affected by
  trunk rotation than shoulder width, which shrinks in the image as the shoulders turn).
- Metrics (image x to the right = player's right, y down):
  - `lateral = (wrist_x - hip_x) / torso_len` — small: too close; large: too far.
  - `height = (hip_y - wrist_y) / torso_len` — 0 at hip level, about 1 at shoulder level.

**Error sources.** The ball is about one racket length beyond the wrist, and the offset
depends on racket angle and grip; pose jitter; perspective (D1); contact-frame error (D7).
Using the same proxy for pros and visitors cancels part of the systematic bias.

**Update (2026-12-20): the ball is the target, the wrist a proxy.**
"Contact point" means where the ball meets the strings, and that is what a coach judges.
The wrist is one racket length (~68 cm, ~1.4 torso lengths) away from the ball, and the
offset turns with the racket angle: a 20° change moves the ball by roughly 0.4 torso
lengths (rough estimate), which may be as large as the "too close / too far" differences we
want to detect. A cramped player often bends the elbow and tips the racket up, so the wrist
can look fine while the ball is close. Plan:
1. M3 computes the metrics from the wrist first (fully automatic today, same for visitors and
   pros).
2. The ball position is clicked by hand on the labeled contact frames (97 of the test player, 67 pro),
   stored in `data/annotations/ball_points.csv`, and the same metrics are computed from the
   ball.
3. Compare wrist-based and ball-based metrics. The final judgement uses the ball. The
   comparison decides how the ball position is obtained for new videos: if the wrist
   predicts it well, from the wrist; otherwise automatic ball localization (Slo-mo first,
   where the ball is visible through the strings at every labeled contact) or a click by the
   visitor in the web UI (later: a frame-by-frame viewer).

**First M3 results (wrist, labeled contacts, 2026-12-20).** `metrics.py`,
`scripts/analyze.py`. Body points smoothed with a 30 ms Gaussian, the wrist with 10 ms (none
at 30 fps, where it moves ~0.3 torso lengths per frame); torso length = median over ±0.5 s.
Per video, wrist lateral medians 0.75–1.07 and heights 0.95–1.10 torso lengths, spread
(SD) 0.10–0.2.
- Height ≈ 1 (shoulder level) looks high for a contact at about waist height. Likely
  perspective (D1): the contact is in front of the body, farther from a chest-high camera,
  and points below the camera move up in the image with distance. It affects pros filmed
  from behind the same way, so it matters for comparison only if camera height/distance
  differ a lot; to check in M4.
  The test player says their contact *is* high: they feel they hit high, while pros
  usually hit around the waist. So the high values are probably part real, part
  perspective; the pro comparison (M4) separates the two.
- Frame-timing sensitivity: at 30 fps one frame changes the wrist point by ~0.35 torso
  lengths (median), more than the spread between contacts. Even a perfect label is only the
  nearest frame, up to ±17 ms from the true impact. Proposed fix: evaluate the keypoints at
  the exact impact time, interpolated between the two neighboring frames, with the time
  from the audio (known to ~3 ms, D7). Implemented in M3b, see below.
- `self_feed6` is tilted by a few degrees; not corrected (image axes are used).

**M3b: sub-frame interpolation at the audio impact time — accepted.** All keypoints are
linearly interpolated to the impact time (audio hit minus 13 ms sound delay). For automatic
contacts the time comes from M2; for manual labels from the loudest transient within
[-50, +80] ms of the label, trusted only if it is within one frame of the label (otherwise
the frame itself is used: in `self_feed1` frame 629 the sound was 67 ms away).

*Evidence* (`scripts/eval_subframe.py`): 30 fps simulated from the Slo-mo videos by keeping
every 4th (120 fps) or 8th (240 fps) frame, with every starting offset; reference = the
contact point at the impact time on the full frame rate. Error of the wrist point over 184
cases, in torso lengths:

| method | median | 90th percentile | max |
|---|---|---|---|
| nearest frame (= a perfect manual label) | 0.095 | 0.180 | 0.228 |
| interpolated at the audio impact time | 0.015 | 0.029 | 0.045 |

On the real 30 fps videos all 66 contacts but one got an audio time; the spread of the
height metric between contacts dropped by 20–30% in three of four videos (lateral: mixed),
consistent with removing timing noise and leaving real variation.

*Limits.* Frames picked from Slo-mo have less motion blur than real 30 fps footage, so the
simulation measures only the timing part. The ball is still measured at its clicked frame
(one click, no interpolation). Pro footage needs a usable hit sound near each label; to
check in M4.

*Rejected.* Nearest frame only (the error above); fitting a smooth curve through several
frames (more parameters, and with an exact time, two-point interpolation already brings the
timing error below the pose noise).

**Pro comparison (2026-12-20).** 53 independent pro contacts (8 players, duplicates
of the compilation removed) vs 16 contacts of the test player, ball and wrist at the same frame:
- Lateral: mean ball − wrist offset +0.92 (pros) vs +0.94 (test player), difference −0.02 ± 0.04;
  r 0.94; offset SD 0.11 against a pro ball spread of 0.27. The wrist works as a proxy,
  with a per-player bias up to 0.2 torso lengths (Fritz +0.73, others +0.87 to +0.99).
- Height: the wrist compresses height differences (pro ball SD 0.36 vs wrist 0.20; test player
  1.9x) and the offset depends on the player (−0.45 to +0.02). The wrist is not good
  enough for the height judgement.

**Camera height: a rough estimate (2026-12-20).** A point at hip height but a distance d in
front of the hips (farther from the camera) appears higher in the image when the camera is
above the hips. With camera height h_c, camera-to-hip distance D and torso ≈ 0.5 m:
height_error ≈ (h_c − h_hip) / 0.5 m · d / (D + d). With D ≈ 4 m, d ≈ 0.7 m, h_hip ≈ 0.95 m:
chest-high camera (1.3 m) +0.10, head-high (1.7 m) +0.22, a stand (~3.5 m) +0.75 torso
lengths. So chest vs head height explains ~0.1, far less than the 0.5–0.65 gap between the
test player's and the pros' ball height (and the test player's lower camera, if anything, makes them
look lower). Elevated cameras do matter: the Rune/Zverev clips are +0.33 above the five
reference players, in line with the estimate. D and d are assumptions; a zoomed camera
farther away (larger D) shrinks the effect. Consequence: visitors need not match the pros'
camera exactly; the recording instructions ask for a tripod at 1–2 m behind the baseline
(error ~0.1–0.15, about a third of the pro height IQR), and the reference excludes stand
cameras. Perspective correction from the court lines is possible later, not in v1.
Proposed check: one session filmed by two phones at chest and head height at once.

**Decided (2026-12-20):** the final metrics use the ball. Lateral may fall
back to the wrist when no ball position is available; height may not. For new videos
v1 gets the ball from one click per forehand at the detected contact frame (web UI,
later: a frame viewer). A fully automatic ball detector is risky
across lighting, courts and sound conditions, and the visitor's own click is more
reliable for v1.

*Automatic ball localization: later, and only as a suggestion.* After the manual path works
end to end (M5), try it on Slo-mo, where the ball is visible at every labeled contact.
The ball clicks already made (16 of the test player + 61 pro) are its test set. Proposed bar: within
0.1 torso lengths of the click on at least 90% of contacts. If it passes, the UI pre-fills
the ball and the visitor only confirms or moves it; if not, it stays manual. The success
rate is unknown until tried; no number is promised.
Rejected: wrist only (fully automatic, but the height feedback, the test player's main issue,
would be half as sensitive and biased per player).

## D7. Contact-frame detection: wrist speed finds the swing, audio finds the hit — accepted (criteria confirmed 2026-12-20; re-test on new recordings)

- M2a: the contact frame is given manually, using the frame-stepping labeling tool (M0).
- Pro reference clips are always labeled manually.
- M2b: automatic detection for new videos, evaluated against manual labels (error in
  frames and ms).

**Finding from the first recordings (M0).** Audio is weaker evidence than expected. In
a first test recording the loudest transients were hits by players on other courts and ball bounces, while the
test player's own swing around frame 1243–1278 produced almost no transient. In the pro
compilation, strong peaks also come from ball bouncing before serves. So audio peaks are
*candidates* only. More fundamentally, people record on public courts where other
players are hitting at the same time, so loud hit sounds that are not the player's are the
normal case, not an exception. Plan for M2b: wrist-speed peak from the pose track as the main signal,
audio as a tie-breaker where it exists. The labeling tool shows the audio strip to speed up
manual labeling.

**Result of M2 (2026-12-20): audio is the precise signal after all, once it is searched in
the right place.** Two stages, in `contact.py`:
1. *Swing* from the pose track: peaks of the right wrist's image speed (torso lengths per
   second, real timestamps), counted only while the wrist moves **up**; at least 5 torso/s,
   one per second.
2. *Hit* from audio: the loudest transient (absolute first difference of the waveform,
   48 kHz) in [-150 ms, +100 ms] (now +150 ms, see the update below) around the wrist peak, minus a 13 ms sound delay. If that
   transient is less than 15x the window's median, the swing did not hit a ball and is
   dropped. Without an audio track the wrist peak is used, marked as such.

Evaluated with `scripts/eval_contact.py` on 97 labeled forehands (adjacent labels merged,
D14):

| frame rate | labels | missed | extra | within 1 frame | median error |
|---|---|---|---|---|---|
| 30 fps (self_feed1–4) | 66 | 1 | 5 | 63/65 | 0 ms |
| 120 fps (self_feed5) | 16 | 1 | 1 | 14/15 | 0 ms |
| 240 fps (self_feed6) | 15 | 0 | 2 | 15/15 | 0 ms |

The wrist-speed peak alone is off by a median of 33 ms (30 fps) and 83–92 ms (Slo-mo).

**Why the wrist peak alone fails.** Near contact the wrist moves mostly toward the net, along
the camera axis (D1), so its *image* speed peaks only in the follow-through, 50–90 ms after
contact, with a spread of tens of ms. Good enough to find the swing, not the contact.

**Why audio works here although M0 said it would not.** The M0 conclusion came from
that recording, which turned out to be a shadow swing without a ball, and from searching the
whole recording for the loudest sounds, which are often other courts. In a 250 ms window
around the player's own swing, the player's hit is by far the loudest sound (median 50x the
window median; all 95 found hits ≥ 19x). On Slo-mo the hit sound comes 13 ms after the
labeled frame with a spread of only 2–3 ms; 13 ms is the travel time of sound over ~4.5 m,
the camera distance of the recording protocol.

**Why "upward only".** Lowering the racket after the finish moves the wrist down, often
faster in the image than the swing itself, ~0.5 s after contact. Without the direction
condition it was the highest peak in the window and hid 11 of 16 forehands in `self_feed5`.

**Rejected.**
- Wrist-speed peak with a fixed offset: the offset depends on the frame rate (0–33 ms at
  30 fps, 70–90 ms at 120/240 fps) and the spread is 3–10x larger than with audio.
- Audio alone over the whole video: other courts and bounces (M0).
- A learned model: 97 labels, and the rule-based version is already at the labeling
  precision.

**Limitations and honest caveats.**
- The parameters (13 ms delay, window, 15x threshold, 5 torso/s) were chosen on the same 97
  labels they are evaluated on. They are few and physically motivated, but the numbers
  above are optimistic; they must be re-checked on new recordings, especially rally balls.
- All evaluation videos are self-fed drop hits (D2). In a rally the bounce of the incoming
  ball happens closer in time to the hit and may fall into the window; to verify.
- The sound delay depends on the camera distance (3 ms per metre).
- Right-handed forehand only. "Upward" holds for any forehand; it also holds for a
  backhand, so backhands would be detected as contacts (out of v1 scope).
- Pro footage: contacts stay manual (edited compilations, commentary, other courts).

**Update (2026-12-22): audio window [-150, +150] ms.** With pose on every 4th or 7th frame (web page),
the wrist peak sometimes falls 90–120 ms *before* the hit: the speed curve is flat around contact
and which sample is highest depends on the sampled frames. The hit was then outside the window and
a quieter sound was taken, up to 81 ms early. Over all sampling starts, 151 of 169 cases were
within one frame; with the wider window all 169 (RESULTS R8). Cost: one more extra detection on
the 30 fps videos. +200 ms gains nothing and adds more extras. The window was again chosen on our
own drop-hit labels; the rally video is the first independent test.

**Update (2026-12-22): rules for real practice.** Five videos with a hitting partner (`real_practice1`–`5`)
broke the detection in new ways. On `real_practice2` the old version found 18 of 20 forehands and
added 12 false ones. Rules added, each for one observed cause:
- *Forehand side:* the wrist must have been at least 0.6 torso lengths right of the hips in the 0.25 s
  before the wrist peak. Removes backhands and split steps (loud sound: the opponent's hit).
- *In view:* shoulders and hips with a score of at least 0.5 and a torso of at least 0.4 times the usual
  length around the swing. Removes moments when the hitter has left the picture and the tracker
  holds on to the opponent or to somebody near the camera.
- *Swings across:* the wrist moves at least 0.4 torso lengths to the left within 0.3 s after the peak.
  Removes the racket being taken back on the run while the opponent hits. Measured: real forehands
  at least 0.62, most false ones at most 0.11.
- *Sound threshold 10 instead of 15:* soft drop feeds have ratios of 11–14.
- *Cinematic mode:* iPhone files exported from it (tag `cinematic-video-intent=1`) have their sound 44 ms
  late against the picture, so contacts came 1–2 frames late. `load_audio` cuts 2112 samples off. The
  value is the start silence of an AAC encoder; that it was left in once during the export is our
  explanation, not a documented fact. Checked by eye on 14 hits in the two files of this kind.

Rejected: a stricter crossing limit (0.7) removes one more false detection but also a real
forehand. Known limits: two similarly loud sounds near a soft hit can give the wrong one (2 of 13 in
`real_practice3`, 3 frames early); speed and size are relative to the median torso of the whole video,
which is wrong when a long break far from the camera is in it. Numbers: RESULTS R12.

**Update (2026-12-28): the picture checks the sound (`strike.py`).** In edited and re-uploaded videos the sound is 0.05–0.18 s
late, and the page then showed frames long after the hit (seen in `pro_video4`). Now a few shots are compared with the picture: is
the ball on the racket at that time? If the sound is late, its delay is estimated from neighboring shots together and removed.
- *Why several shots together:* one shot is ambiguous, a ball flying past the racket looks like a hit. Only the right delay fits all.
- *Why the sound stays the main signal:* on phone recordings it is exact to the millisecond, the picture only to a frame and
  only when the ball is seen. So a correction needs strong evidence (8 times better than no delay); in doubt nothing changes.
- *No sound, or noise that hides the hits* (`audio.is_usable`): the best picture near the wrist peak gives the contact, instead of the
  wrist peak alone. Before, noise made the page drop nearly all forehands.
- *Rejected:* one fixed delay per file (it changes between the scenes of a compilation); the picture instead of the sound for
  everybody (less exact, fails in the dark); the time between wrist peak and sound as the sign of a delay (differs too much between our own videos).
- *Limits:* fewer than 3 shots are not checked; small delays (about 40 ms) mostly stay; in the dark the check rarely finds
  anything. Numbers: RESULTS R17.

**Update (2026-12-28): swings without a ball.** The page showed the follow-through of a practice swing as a forehand
(`self_feed4` 0:17): the arm moves like a forehand, and a quiet sound during it passed the threshold. Now a contact is dropped if no
ball is found in any of its pictures.
- *Why this is safe:* in our daylight videos the ball was found for all 97 real contacts, in the night rallies for 89 of 90. All
  practice swings found there had none.
- *Exception:* if the ball is missing in more than half of the contacts, the video is too dark or blurred to tell and all are kept.
- *Tried first and rejected:* also asking that the wrist is already in front of the body. In a compressed copy of the same video the quiet
  sound was found 0.05 s earlier, the wrist was still out, and the swing came back.
- *Limit:* practice swings with some ball beside the racket stay and must be skipped (3 in 6 videos). Numbers: RESULTS R18.

**Update (2026-12-29): a ball on the left of the wrist counts too, if it is seen twice.** The rule above dropped 2 of the 90 real hits at night, not
1. The ball was seen there, but left of the wrist, before and after the hit, and the rule used the search for the ball *at contact*, which only
looks to the right (D19). Now a contact stays if a ball is right of the wrist in one picture, or near it on any side in two.
- *Why two pictures:* one alone may be a mistake of the detector. With one, a practice swing in daylight came back.
- *Rejected:* keeping every contact with a loud sound. Same result on our videos, but it needs a limit between 23 and 53 chosen from
  four cases, and a loud hit on the next court would count.
- *Limits:* only four contacts tell the rules apart. Of the two hits found again, one was made outside the picture and cannot be measured, for the
  other the visitor has to mark the ball. At 120 fps and more, two pictures are weak evidence. Numbers: RESULTS R18.

## D8. Real-world units (cm) — open

A single 2-D camera cannot measure absolute distance. Metrics are kept in body units
(torso lengths). Option for later: the visitor enters their height, and torso length is
estimated as a fixed fraction of height to show an approximate cm value, clearly marked as
an estimate (expected error at least ±10–15%). Not decided yet.

## D10. All video decoding goes through ffmpeg — accepted

**Decision.** Frames are decoded by an ffmpeg subprocess (raw BGR frames on a pipe, or a
JPEG cache for random access), not by OpenCV's `VideoCapture`.

**Why.** Frame index must mean the same frame in every step (labeling, pose, metrics).
iPhone files carry a rotation flag (ours: -180 degrees) and may have variable frame rate;
ffmpeg applies the rotation and, with `-fps_mode passthrough`, never drops or duplicates
frames. OpenCV seeking by frame number is known to be approximate for some codecs (HEVC with
B-frames), which would silently shift labels. Frame timestamps are read from packet PTS.

**Rejected.** `cv2.VideoCapture` with `CAP_PROP_POS_FRAMES` seeking.

**Update (2026-12-26): hidden frames are not counted.** A video trimmed without re-encoding keeps frames before its start
that ffmpeg does not output. `frame_times` skips them (packet flag "discard"); otherwise every seek lands too early.

## D11. Labels: contact frames are reliable, self-assessment tags are not — accepted

Each labeled contact carries a tag: `good`, `close`, `far` or `unsure`, the player's visual
judgement from the video.

**Update after labeling 66 forehands.** The test player reports that the tags are
not trustworthy as ground truth: the distance was mostly acceptable but imperfect, and in the
set where they deliberately tried to hit far from the body, misjudging the ball often made
the contact land at a good distance instead. So:
- The **frame indices** are reliable and are used to evaluate pose accuracy at contact (M1)
  and contact-frame detection error (M2).
- The **tags** are weak labels only; they are not used to tune or validate thresholds.
- Correctness of the feedback is judged against the pro reference distribution (M4), and
  later against footage of stronger, more consistent players.

## D12. Picking the hitter among detected people — accepted

**Decision.** At each detection, only boxes at least half the area of the largest box are
candidates; among them, follow the one overlapping the previous hitter box most, else take the
largest. Between detections (every 10 frames), the box comes from the previous frame's
keypoints plus a 25% margin.

**Why.** The first version followed the previous box by overlap alone. In `self_feed1` the
hitter was not yet in frame at the start, so it locked onto a player on the far court and
kept following them for ~700 frames. From a camera behind the hitter, the hitter is always
the largest person, so a size gate fixes this while keeping identity when two people are
similar in size.

## D13. Use the original 120 fps Slo-mo files, not the rendered slow-motion export — accepted

**Decision.** Slo-mo recordings enter the pipeline as the unmodified originals
(120 fps frame timestamps, real-time duration), transferred with AirDrop > Options >
"All Photos Data" or Photos on the Mac > Export Unmodified Original.

**Why.** The first two Slo-mo files arrived as Apple's rendered slow-motion version: 30 fps timestamps, 4x stretched. The pose and contact analysis only needs
the frames, which are the same in both, so the difference is in time:
- Every time in ms (contact-detection error in M2, sensitivity checks in M3) would be 4x too
  large unless corrected by a slowdown factor that the file does not state explicitly.
- Apple's Slo-mo keeps a short stretch at normal speed at the start and end (adjustable in
  the Photos editor). In a rendered file those stretches keep only 1 of every 4 frames, and
  the frame-to-time mapping is no longer uniform. With the original, nothing is lost and the
  mapping is the timestamps themselves.
- The audio of the original stays in sync at real speed; in the rendered file it is
  stretched.
- With originals, frame rate is read from the file like for every other video, so no special
  case (`--slowdown`) is needed in the code.

**Rejected.** Keep the rendered files and pass a slowdown factor of 4: works for the middle
of the clip, but adds a manual parameter that is easy to get wrong and does not fix the
start/end stretches.

**Confirmed.** The rendered copies of the first two sessions had lost 23% and 54% of the
captured frames (10063 of 13052, 10083 of 22123), not only stretched time.

**Cost.** One re-transfer per recording session; `inspect_video.py` must report ~120 fps.

## D14. One contact frame per shot: the earliest frame with the ball on the strings — accepted

**Decision.** When the ball is on the strings in two (or more) consecutive frames, the
contact frame is the earliest of them. Labels of the same video within 0.1 s of each other
are treated as one contact and the earliest is kept; the CSV keeps what was labeled and the
merge happens when labels are loaded for evaluation (M2) and the reference (M4).

**Why.** Ball-string contact lasts about 4–5 ms, but motion blur and a 30 fps frame step
(33 ms) make the ball look "on the strings" in two frames for some pro shots, and at
120/240 fps it can truly be on the strings in 1–2 frames. Without a rule, the same shot
would be counted twice in the reference distribution and the label would be ambiguous by a
frame. "Earliest" is easy to apply consistently by eye: step forward until the ball first
touches the strings.

**Rejected.** The middle frame of the pair (not defined for two frames); deleting
duplicates by hand in the CSV (error-prone and loses what the labeler saw).

## D15. Pro reference set: five players with the same camera setup — accepted

**Decision (2026-12-20).** The v1 pro reference uses the unique contacts of
Djokovic, Alcaraz, Sinner, Fritz and Medvedev in `pro_video1.mp4` (36 contacts with a ball).
Excluded, labels kept: de Minaur, Rune, Zverev (17), the left-handed Shelton contact (D2),
and every repeated shot of the compilation (7 clusters, R6). Contacts the
labeler was unsure about were deleted during ball clicking.

**Why.**
- Same camera setup: the five are filmed from behind the baseline at about head height.
  Rune and Zverev are filmed from high up; their ball heights are higher (median 0.39 vs
  0.06), which may be perspective rather than technique, and height is the main
  feedback item.
- By eye the earlier clips are sharper and the strokes cleaner. (The numbers do not
  show worse clicks on the later clips: offset SD 0.11 in both groups for lateral.)
- Repeated shots would count one forehand two or three times in the percentiles.

**Rejected.** All 53 unique contacts (more players, but mixed camera heights); the five plus
de Minaur (44, same camera type, but his clips are mostly high balls).

**Limitations.** Five players: the reference reflects their styles (Djokovic alone is 11 of
36). More sharp rear-view practice footage is needed. M4
confirms it: resampling players, the 90% interval of the height p90 is 0.28–0.96.

**Implementation.** Players, camera type and use per frame range live in
`data/annotations/pro_clips.csv`; repeated shots are found automatically by thumbnail
difference (`reference.find_duplicates`, earliest kept). Rejected: a hand-kept list of
duplicates (not reproducible, and every new compilation would need a manual search).

**Update (2026-12-20, evening).** The set is no longer fixed at five: new players are added
when their footage meets the same camera rule (rear view, not elevated, right-handed, full
body in frame). First addition: Fonseca (`pro_video2.mp4`, practice, 25 contacts from one
fixed camera behind-left of the hitter). Two of his contacts come from a much closer camera
on another court (`rear_close`) and are excluded: a closer camera changes perspective (the
ball, in front of the body, is farther from the camera than the hip). The de Minaur,
Rune and Zverev exclusions stand for their original reasons (clip quality, high camera).
Open: Fonseca is 25 of 61 contacts, so shot-weighted percentiles lean on him (solved in D16).

**Update (2026-12-22).** The "full body, not a close camera" rule is applied per contact, not only
per clip: 48574 (Auger-Aliassime, torso 33% of the image height, feet cut off) is excluded like
the two close Fonseca contacts (33% and 38%). Every other used contact is at 26% or less.

**Update (2026-12-22): camera height measured, limit about 2 m.** "Elevated" was judged by eye until
now. In `pro_video5.mp4` it was estimated from the court: lines at known distances (baseline,
service line, net) give the horizon and the distance, the known service-line width gives the focal
length. Clips used so far that were measured: 1.3–1.7 m; excluded ones: 2.5–4.2 m. The limit is the
upper end of what visitors are asked to do (1–2 m), so pros and visitors are seen from alike heights.
Limits of the estimate: lines read by hand, camera pitch ignored, one frame per clip; the clips
of videos 1–3 were not measured.

**Update (2026-12-22): repeat threshold 3.0 → 2.35.** Two pairs of different Sinner shots (difference
2.84 and 2.88, fixed camera) were removed as repeats. Over five videos real repeats are at most
2.23, different shots at least 2.45. The margin is thin: check the `repeat` rows by eye. A local
measure (largest 10x10 block) was tried and does not separate them, because name captions and
logos appear on one copy only.

## D16. Reference percentiles weight every player the same — accepted

**Decision (2026-12-21).** In the pro reference, each shot of a player with
n shots gets weight 1/n, so every player counts the same in the percentiles, in the visitor's
percentile rank and in the player bootstrap (`reference.player_weights`,
`weighted_percentile`). Each sorted value sits at the middle of its share of the weight and
percentiles are interpolated between those positions; with equal weights this differs
from numpy's default only slightly (checked: under 0.03 torso on every percentile).

**Why.** The number of shots per player depends on the footage, not on how much that
player should count. After adding Fonseca (25 of 61 contacts) the pooled height p90 fell
from 0.61 to 0.48 because of his many hip-high shots; weighted, it is 0.72. The reference
is meant to describe "a typical pro", not "the pro with the longest video".

**Rejected.** Pooled shots (one player dominates); a cap of k shots per player (simple, but
throws data away and k is arbitrary); weighting players by how "textbook" their technique
is (Djokovic is a cleaner model than some others) — a judgement we cannot
yet make objectively; kept as an idea for later per-player references.

**Addition (2026-12-21).** A player needs at least 3 used shots to enter the reference
(`MIN_SHOTS_PER_PLAYER`). With 1/n weights a single shot would count as much as 25 shots of
another player, so one click or pose error would become a whole player's style (found
with Tsitsipas, 1 shot so far in `pro_video3.mp4`). Excluded rows say why and come back
automatically once enough shots are labeled.

**Reviewed (2026-12-22): 1/n stays.** The objections: some balls have to be
hit high, and some players are better models than others. Compared on 24 players (RESULTS R10):
the weighting no longer changes the result (height percentile of the test player 93–95 whichever way), and
with equal shots three players would hold 35% of the weight. The objections are answered
directly instead:
- the result shows how many contacts were above the waist (0.45), the visitor's and the pros';
- the visitor can compare with one pro (at least 15 used shots, `Reference.of_player`), so who is a
  good model is the visitor's choice, not a weight we would have to justify.
Rejected: hand-set weights per player (no objective basis); a reference of player medians (its
middle half is about 7 cm wide, too strict). Limits: one pro's 18–38 shots come from a few practice
clips, so the numbers describe those sessions; the LLM note is only written for "all pros".

## D17. Feedback rules (M5a) — accepted

**Decision (2026-12-21; feedback covers only the contact point, the one thing we measure, no wider advice).**
- The visitor's value per axis is the median of their forehands with a ball click (single
  shots are noisy; the spread is reported as an IQR next to it).
- Verdict from the visitor's pro percentile (players weighted the same, D16): below 10 "low",
  10-25 "slightly low", 25-75 "typical", 75-90 "slightly high", above 90 "high".
- Hedging: a "low"/"high" verdict is stated firmly only when the visitor's value is beyond
  the whole 90% bootstrap interval of the pro p10/p90 (M4: the edges are uncertain);
  otherwise the sentence says "probably". "Slightly" bands always say "a little".
- One sentence, about the axis whose percentile is furthest from 50; if both are typical,
  say so. Height is put into body words (thigh / hip / waist / chest / shoulder height:
  cut-offs −0.2, 0.2, 0.45, 0.8 torso lengths above the hip joint). One generic tip per
  verdict (e.g. too high → let the ball drop a little more).
- The image shows the visitor's most typical forehand (ball closest to their medians) with
  the pro middle 50% and 80% drawn as boxes scaled to the visitor's own hip and torso.
- Text in English for now (code and docs language; a Chinese version is a template swap).

**Why.** Percentiles need no assumption about the shape of the distribution (the height
distribution is skewed: long upper tail); bands at 25/75 match the "middle half" picture in
the image; the hedge keeps the feedback honest while the reference has few players.

**Rejected.** Absolute thresholds in torso lengths (arbitrary, not tied to pros); z-scores
(assume a symmetric distribution); feedback per shot (one click error flips it); an LLM
sentence now (D5: later, rephrasing only); several sentences (the spec asks for one; the
CLI prints the details).

**Limitations.** The tips are generic coaching advice, not derived from data; contact
height also depends on the incoming ball (D2: drop hits are not a fair comparison).

**Addition (2026-12-21).** With fewer than 8 forehands (`MIN_SHOTS`) a "low"/"high" verdict is
never firm, whatever the value (found in the web page: two clicks gave a firm "higher").

**Update (2026-12-28): a tip only when the difference is clear.** Until now every verdict outside the middle half
came with a tip. Now only a firm one does: the median lies beyond the whole 90% interval of the pro p10 or p90 (now lateral below
1.72 or above 2.46, height below −0.29 or above 0.72) and there are at least 8 forehands.
- "A little" closer or higher is described as "still within their usual range" (between p10 and p90). "Probably" gets no tip.
- No tip in the comparison with a single pro: being different from one player is a matter of style.
- A firm verdict on one axis goes before a larger but uncertain one on the other.
- The LLM is told not to advise without a tip, and text with advice words is then rejected in code (`coach.ADVICE`).
- The result says that the view from behind does not show how far in front of the body the ball is met.
- *Why:* Tsitsipas himself is closer than most pros (percentile 13), so a small difference is no mistake; and the rear view sees
  only two of three directions (D1). A more complete judgement needs a side view, planned for later.
- *Known limit:* the word check can reject a harmless text; then the rule sentence stays.

## D18. Web page: Gradio, automatic contacts, one ball click, LLM on top — accepted

**Decision (2026-12-21).** `python app.py` starts a Gradio page: upload →
forehands found automatically (M2b) → per forehand the visitor checks the frame (steps ±) and
clicks the ball → feedback. The goal is a public URL others can use; local first.
- *Gradio, not Streamlit:* clicks on an image are built in, long jobs have a queue and a
  progress bar, and it is a common host-and-share format for ML demos.
- *No UI code in the logic:* `session.py` (video → forehands → contact points) and
  `feedback.assess` know nothing about Gradio, so another front end (phone app) can reuse
  them. `webapp.py` is layout and events only.
- *Pose at about 30 fps:* on Slo-mo only every k-th frame gets pose, the keypoints are
  interpolated to all frames. Contact detection is as good as at full rate (R8), 4–7x faster.
- *LLM (D5):* `coach.py` sends the verdicts in words (no video, no personal data, no
  numbers) to Claude (`claude-opus-5-6`, low effort) and asks for a 2–3 sentence note
  about the contact point only. Text containing any digit is rejected, so every number on
  the page comes from our code. No credentials, network error, refusal or rejected text:
  the rule sentence stays. The rule sentence is shown first and replaced when the note arrives.
- *Limits:* 5 minutes per video (2 until 2026-12-22; four of the five practice videos were longer); one analysis at a time; uploads are removed from the
  server's cache after about an hour; Gradio usage analytics are off.

**Rejected.** Streamlit (image clicks need a third-party component); a custom front end (more
work, no gain for a demo); asking the visitor to find the contact frames (automatic is right
in 92 of 97 cases); sending frames to the LLM (cost, privacy, and it could invent technique
advice we did not measure).

**Update (2026-12-22): DeepSeek instead of Claude.** `coach.py` now calls `deepseek-flash` through DeepSeek's Anthropic-format endpoint, so the SDK
and the checks stay the same. Why: the task is a short rewrite, and it costs well under $1 per 1000 notes. Thinking is switched off (not needed,
slower). Every failure ends in the rule sentence. The verdict text goes to DeepSeek: no video, no numbers, no personal data. The quality of the
two has not been compared.

**Update (2026-12-22): low frame rates and drop hits.** The page recommends Slo-mo
or 60 fps. At 30 fps the visitor skips a forehand when no nearby frame shows the ball on the
strings. Rejected for now: clicking the ball in the closest frame, or interpolating it at the
impact time; both could add an error we have not measured. The page does not
mention drop hits against rally balls. Whether they differ was open at this point; the rally videos answered it (see below).

**Update (2026-12-22): bounded follow-up questions.** `coach.answer_question` (not on the page yet)
answers questions about a result. Limits in the prompt: only what was measured, general advice
only from a short list we wrote, no comparison with a named pro, pain → doctor, nothing
off-topic, no change advised where the result is typical. Limits in code, which do not depend on
the model: 5 questions per result, 300 characters per question, 700 per answer, no code blocks,
and every number in the answer must be in the result, in the question, or 100; a rejected
answer is retried once. Why: with a loose prompt the model wrote Python code, long lessons, and
"you hit too early", which we do not measure (RESULTS R9). Known limits: the checks catch wrong
numbers, not wrong words; the general background is coaching knowledge, not derived from our data.

**Update (2026-12-22): the rally videos answer the question about drop hits.** The test player's contact is
lower in rallies (median 0.44) than on drop hits (0.72), so the high contact was partly the drop hit
(R12). The same videos show that the *lateral* verdict cannot be trusted when the player stands away
from where the camera points: it falls by 0.13 torso lengths per 10% of the picture width.

**Update (2026-12-22): a lateral distance only from the middle-left of the picture.**
Forehands with the hips outside 25–55% of the picture width count for the height only; the page says so
on the forehand and in the result (`session.LATERAL_RANGE`).
- *Why:* the ball is met in front of the body, and seen at an angle that forward distance moves it
  sideways. The pros' data shows the same (−0.09 per 10% within a player), height does not change there.
- *Why this range:* centered on where the reference pros stand (median 37%, middle 80% from 21% to 58%), so
  visitor and pros are seen at a similar angle; at its edges the shift is at most about 0.2 torso lengths.
- *Why not skip these forehands completely:* their height is fine, and about 4 of 10 rally forehands would be
  lost. Rejected: correcting the value by position. The correction needs the direction of the camera
  (from the court lines) and the player's own forward distance, neither of which we measure.
- *Limits:* the range assumes a camera pointing about straight down the court (the page now asks for
  it). The command-line `feedback.py` does not apply it. The pro reference is not filtered: inside the
  range its percentiles are nearly the same (R13).
- It does not remove the "closer to the body" verdict on the rallies; that is probably real (R13).

**Update (2026-12-28): the example during an analysis.** The visitor can look at the example while
their own video is analyzed. The finished analysis no longer takes over the page: a button at the top says "still being
analyzed", "ready" or "could not be analyzed" and leads back. Without the example the forehands open by themselves as before.
- *Why:* waiting one or two minutes is when the example is most useful, and being moved away while reading is confusing.
- *How:* the own forehands are kept apart from the ones on the screen (`own`, `showing` and `own_status` in `webapp.py`).
- *Rejected:* locking the example button during the analysis (simplest, but the visitor waits with nothing to do); a question
  "example or your video?" when the analysis ends (interrupts as well, one more click).

**Update (2026-12-28): two minutes at a time, chosen by the visitor.** From a video longer than two minutes the
visitor chooses the part with a bar that is as long as two minutes of the video; dragging it moves the video to that place.
Before, the whole video was analyzed (up to 5 minutes) and longer ones were refused.
- *Why two minutes:* about four minutes of waiting on the server, and one analysis runs at a time, so long videos would block
  everybody else. Two minutes hold enough forehands (8 in the part tested, 16 and more in drop-hit practice).
- *No new file:* the analysis reads only the chosen frames of the original (`session.clip_span`). Rejected: cutting with ffmpeg
  first. Without re-encoding, picture and sound can be a frame apart; with it, it is slow and loses quality.
- *Bar:* the browser's own range slider with a thumb as wide as two minutes, so no extra component is needed.
  The video jumps once, when the bar has rested for a quarter of a second, not at every step of the way.
- *Limits:* the whole video is still uploaded; at most 30 minutes long and 1 GB. The start is not suggested; the loudest
  two minutes could be found from the sound later.

**Open.** Hosting: with the two-stage pose (D3) a 1 min video takes about 1.5–2.6 min on the M2's CPU; a
cloud CPU has not been measured. Host: D20. The pro
reference (`output/reference/`) is a generated output, ignored by git; a deployed page
needs a copy of it.

## D19. Automatic ball position: YOLOX-s trained on COCO, no training of our own — accepted

**Decision (2026-12-22).** `ball.py` finds the ball with the official YOLOX-s COCO model (class
"sports ball", Apache-2.0, 36 MB, downloaded on first use). It looks at a square of 5 torso lengths
around the right wrist, scaled to 640 px. The answer is the most confident ball within 1.5
torso lengths of the wrist and to the right of it. The bar of D6 (90% within 0.1 torso lengths)
is passed with 99.5% of 384 clicks (RESULTS R11), so the page marks the ball and the visitor confirms
or moves it.

**Why.**
- *Crop around the wrist:* at contact the ball is always one racket length away (0.66–1.25 torso
  lengths on our labels), so the crop holds it, and the ball is larger in the model's input.
- *Smallest model:* s, m and x differ by less than the wrong answers of one video; s needs 10 ms per
  image with CoreML and 93 ms on the CPU (x: 880 ms), which matters for a cheap host.
- *Right of the wrist:* true for a right-hander seen from behind. The detector's mistakes were
  never other objects but other real balls on the court and a ball printed on a shirt.
- *One confirmation per forehand:* the detector says where the ball is, not whether it is on the
  strings, and contact detection finds an extra "forehand" now and then. Only confirmed
  forehands count. Rejected: counting every marked forehand unless the visitor removes it.

**Rejected.** Fine-tuning on our clicks (nothing left to gain); Ultralytics YOLO (AGPL, D3); a
tennis-specific tracker (not needed); taking the click of the visitor only (slowest step of the page).

**Limitations.** The side rule and the crop size were chosen on the same clicks; without the rule the
result is 99.2%. 368 of the 384 clicks are pro footage. A second ball right beside the racket can
be taken instead of the one being hit (1 case). A wrong skeleton gives a wrong search area (1 case).

## D20. Hosting: Hugging Face Docker Space, no accounts, uploads deleted — accepted

**Decision (2026-12-27).** The page goes to a Hugging Face Space with 8 vCPU ($0.03 per hour) that sleeps when unused.
- *Why not AWS:* 8 vCPU cost about $164 (Lightsail) to $260 (EC2) per month against $31 at most, and system, address
  and security would be ours to maintain. The credit for new accounts ($200 at most) lasts about 23 days on 8 vCPU.
- *Why not a private Mac with a temporary link:* only works while the Mac runs, and the link expires.
- *Docker, not the Gradio SDK:* the models are downloaded into the image. The disk of a Space is empty after every
  sleep, so otherwise the first visitor would wait for 390 MB of models.
- *No accounts:* they would mean passwords, stored videos of people and deletion requests, before we know whether
  anybody comes back. Uploads are deleted after 60–90 minutes (tested with shortened times); the page says "two hours".
  If accounts come later: store contact points, not videos.
- *Limits (`limits.py`), only on the public page:* analyses and notes are limited per visitor and per day, and for everybody together. The counts
  are kept in memory and never written down.
- *Example:* one click shows the result of 8 forehands of the test player, analyzed in advance. Most
  visitors have no suitable video and will not wait two minutes. Only pictures around the contacts, no video, and
  the face is blurred in every one. Slo-mo footage (`self_feed5`, 120 fps), so that the ball is on
  the strings in the picture; at 30 fps all forehands are found too, but the hit often falls between two frames. Stored
  with pickle: safe only because we write the file ourselves.
- *Speed (R16):* about 2 s per second of video, after setting the number of threads to the CPUs we rent (`cpu.py`).
- *Licences:* free, non-commercial demo. Part of the training data of the models is for non-commercial use only.

**Update (2026-12-28): the example shows our own footage.** Eight Slo-mo forehands of `self_feed5`, analyzed in advance, with the face blurred in
all 56 pictures.
- *Why not a professional player:* that footage belongs to somebody else. We only measure it; a picture cut out of it would be no different from
  the footage itself, so it is neither on the page nor in this repository.
- *Visibility "protected":* anybody can open the page, the files of the Space are not public.

## D21. README and demo — accepted

**Decision (2026-12-29).** The README is written for somebody who has one minute: link, a forehand in slow motion, how it works, results,
limits. `scripts/build_demo.py` makes the pictures and a short video, `scripts/capture_page.py` takes the pictures of the page.
- *Only our own footage*, with the face blurred in every frame. No pro footage.
- *The numbers are those of the current version*, next to what they do not show: they come from the videos the rules were developed
  on, and from one player. An honest limit is easier to defend than a perfect score.
- *It says that the models are pretrained.* A reader who finds that out alone would trust the rest less.
