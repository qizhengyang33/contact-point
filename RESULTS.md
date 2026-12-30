# Results

One section per experiment, kept current: when a result is re-run or revised, the section is
updated. Each section: question, data, method, result, conclusion, how to reproduce, links to `DECISIONS.md` entries,
and the dates of the work. "The test player" is the one amateur in all of our own videos.
Metrics are in torso lengths (shoulder midpoint to hip midpoint, D6) unless stated.

Data overview (all local, never committed):

| video | content | frame rate | labeled contacts |
|---|---|---|---|
| `self_feed1`–`4` | test player, self-fed drop hits, rear view | 30 fps | 66 |
| `self_feed5` | test player, same setup, Slo-mo original | 120 fps | 16 |
| `self_feed6` | test player, same setup, Slo-mo original | 240 fps (~203 measured) | 15 |
| `real_practice1`–`5` | test player with a hitting partner, night, breaks, camera falls in 3 and 4; 4 and 5 in Cinematic mode | 30 fps | 90 draft labels by the AI assistant (R12) |
| `pro_video1.mp4` | 14 min pro practice compilation (Indian Wells), mostly rear view | 30 fps | 63 (53 unique, see R6) |
| `pro_video2.mp4` | Fonseca, practice, rear view | 59.94 fps | 27 |
| `pro_video3.mp4` | 29 min pro practice compilation, many players | 59.94 fps | 154 |
| `pro_video4.mp4` | 11 min pro practice compilation, many players | 60 fps | 56 |
| `pro_video5.mp4` | 10 min pro practice, mostly from a high camera | 60 fps | 71 |

---

## R1. Pose estimation at the contact frame (M1)

- **Question.** Does an off-the-shelf pose model put the right wrist on the wrist at contact,
  on the hitter and not on other people, fast enough on a laptop?
- **Data.** 66 labeled contacts of the test player (30 fps); 73 pro labels.
- **Method.** YOLOX-m person detector every 10 frames + RTMPose-x (17 keypoints, `rtmlib`,
  ONNX); hitter = largest box, then followed by overlap (D12). Visual check of every contact
  on a review sheet.
- **Result.** Right wrist on the wrist at all 66 contacts of the test player (confidence 0.79–0.98) and on
  the hitter at all 73 pro labels (median wrist confidence 0.93). 50–56 ms per 1080p frame on
  an M2 MacBook Pro (CoreML for the pose model). Problem found and fixed: the first tracker
  locked onto a player on another court for ~700 frames (D12).
- **Conclusion.** Pretrained pose is good enough; no training needed (D3, D4).
- **Reproduce.** `python scripts/run_pose.py <video>`; pros:
  `python scripts/run_pose.py data/raw/pro_video1.mp4 --around-labels 1.0 --no-video`.
- **Links.** D3, D12. **Date.** 2026-12-19, 2026-12-20.

## R2. Automatic contact-frame detection (M2)

- **Question.** Can the contact frame be found automatically, to within one frame?
- **Data.** 97 labeled forehands of the test player (adjacent labels merged, D14).
- **Method.** Swing = upward peak of the right wrist's image speed; hit = loudest audio
  transient within [−150, +100] ms of it, minus 13 ms sound delay; swings without a
  transient ≥ 15x the window median are dropped (D7).
- **Result.**

  | frame rate | labels | missed | extra | within 1 frame | median error |
  |---|---|---|---|---|---|
  | 30 fps | 66 | 1 | 5 | 63/65 | 0 ms |
  | 120 fps | 16 | 1 | 1 | 14/15 | 0 ms |
  | 240 fps | 15 | 0 | 2 | 15/15 | 0 ms |
  | total | 97 | 2 | 8 | 92/95 | 0 ms |

  The wrist-speed peak alone is off by a median 33 ms (30 fps) and 83–92 ms (Slo-mo): near
  contact the wrist moves along the camera axis, and its image speed peaks in the
  follow-through.
- **Conclusion.** Meets the acceptance criteria (≥ 90% found within one frame, ≤ 10% extra). Caveat: parameters were tuned on the same labels; all videos are
  self-fed drop hits. To re-test on new recordings (fed/rally balls).
- **Update (2026-12-22, audio window up to +150 ms, D7).** 30 fps: 1 missed, 6 extra, 64/65 within one
  frame; 120 fps: 1, 1, 15/15; 240 fps: 0, 1, 15/15. Total 94/95 (was 92/95), 8 extra (as before).
- **Update (2026-12-22, rules for real practice, D7).** 97 of 97 found, 5 extra (30 fps: 4, 240 fps: 1); within
  one frame: 30 fps 65/66, 120 fps 16/16, 240 fps 15/15.
- **Pro footage (same run, for information).** Unusable: 60 fps videos 6% within one frame, mostly
  50–130 ms late, before and after the change. The constant delay per video suggests a distant
  camera or sound shifted in editing; not verified. Pro contacts are labeled by hand.
- **Reproduce.** `python scripts/eval_contact.py` → `output/contact_eval.csv`, sheets.
- **Links.** D7, D14. **Date.** 2026-12-20 (M2), 2026-12-22 (M5c).

## R3. Frame-timing sensitivity of the contact point (M3)

- **Question.** How much does a one-frame error in the contact frame change the metric?
- **Data.** All 97 contacts of the test player.
- **Method.** Wrist contact point at the labeled frame vs ±1, ±2 frames.
- **Result.** One frame at 30 fps moves the wrist point by a median 0.29–0.36, 2–3x the
  spread between the test player's own contacts (SD 0.10–0.17); at 120/240 fps 0.05–0.09.
- **Conclusion.** The assumption in D1 that lateral/vertical positions change slowly near
  contact was wrong; 30 fps needs sub-frame timing (R4).
- **Reproduce.** `python scripts/analyze.py <video> --use-labels` (columns `shift 1f 2f`).
- **Links.** D1 (corrected), D6. **Date.** 2026-12-20 (M3).

## R4. Sub-frame interpolation at the audio impact time (M3b)

- **Question.** Does interpolating keypoints to the audio impact time remove the 30 fps
  timing error?
- **Data.** Slo-mo videos subsampled to 30 fps (every 4th / 8th frame, all offsets): 184
  cases; reference = the full-frame-rate point at the impact time.
- **Result.**

  | method | median | 90th pct | max |
  |---|---|---|---|
  | nearest frame (perfect label) | 0.095 | 0.180 | 0.228 |
  | interpolated at audio impact | 0.015 | 0.029 | 0.045 |

  On our real 30 fps videos 65/66 contacts got an audio time; the height spread between
  contacts dropped 20–30% in three of four videos. On the pro compilation only 6 of 63
  contacts have a usable hit sound, so pros fall back to the frame.
- **Conclusion.** Accepted for new videos. Limits: simulated 30 fps lacks real motion blur;
  does not help the pro reference.
- **Reproduce.** `python scripts/eval_subframe.py`.
- **Links.** D6 (M3b). **Date.** 2026-12-20.

## R5. Wrist vs ball as the contact point (D6)

- **Question.** Can the automatic wrist keypoint stand in for the ball (what a coach
  judges), for the test player and for the pros alike?
- **Data.** Ball clicked by hand: 16 contacts of the test player (`self_feed5`), 53 unique pro contacts
  (8 players). Ball and wrist at the same frame.
- **Method.** Offset ball − wrist per axis: mean, SD, correlation; difference pro − test player
  with a Welch-style 95% interval.
- **Result.**

  | group | n | lateral offset (SD, r) | height offset (SD, r) | ball height median |
  |---|---|---|---|---|
  | test player | 16 | +0.94 (0.05, 0.95) | −0.34 (0.07, 0.91) | 0.72 |
  | pros, all unique | 53 | +0.92 (0.11, 0.94) | −0.25 (0.21, 0.89) | 0.19 |
  | pros, 5 reference players | 36 | +0.91 (0.11, 0.94) | −0.31 (0.18, 0.90) | 0.06 |

  Pro − test player: lateral −0.02 ± 0.04, height +0.09 ± 0.07. Per player, lateral offset +0.73 to
  +0.99, height offset −0.45 to +0.02. The wrist's height spread is about half the ball's
  (pros 0.20 vs 0.36; test player 1.9x).
- **Conclusion.** Lateral: the wrist is a usable proxy. Height: it is not. Decision: the ball,
  clicked by hand, is the contact point (D6).
- **Observation.** The test player's ball contact is ~0.5–0.65 torso lengths higher than the pros'
  (matches their own impression). Not yet a fair comparison: drop hits (D2), camera
  height differs.
- **Reproduce.** `python scripts/analyze.py <video> --use-labels`, then
  `python scripts/compare_ball_wrist.py` (duplicates
  and the split by player were made by hand).
- **Links.** D6, D15. **Date.** 2026-12-20 (pro ball clicks).

## R6. Data quality findings

- **Rendered Slo-mo exports lose frames.** Apple's rendered slow-motion files kept only
  77% and 46% of the captured frames and stretch time 4x; the pipeline uses the originals
  (D13).
- **The pro compilation repeats shots.** 7 clusters of identical shots among 63 contacts
  (the intro montage reuses clips), found by thumbnail difference (≤ 2.2 grey levels for the
  same shot, ≥ 4.1 for different shots; threshold 3.0, small margin); 53 unique contacts
  remain. Detected automatically in `build_reference.py`. Two duplicate pairs were
  labeled one frame apart, a direct measure of the labeler's ±1 frame.
- **Pro camera height varies.** Rune/Zverev clips are filmed from high up; their ball
  heights are higher (median 0.39 vs 0.06), likely partly perspective. Excluded from the
  reference for now (D15).
- **Audio on pro footage.** Only 6 of 63 pro contacts have a usable hit sound (R4).
- **Camera height (estimate, not measured).** Geometry with assumed distances gives a
  height-metric shift of ~0.1 between a chest-high and a head-high camera and ~0.75 for a
  stand camera (D6). To measure: one session filmed at two heights at once.
- **Links.** D13, D14, D15. **Date.** 2026-12-18, 2026-12-20.

## R7. Pro reference distribution (M4)

- **Question.** Where do pros meet the ball, relative to their body, in rear-view footage, and how sure are we about that range?
- **Data.** 243 contacts of 24 players from `pro_video1`–`5`: rear view, camera at most about 2 m high, no repeats (D15), at least 3
  shots per player (D16). Ball clicked by hand. The other 128 of the 371 labeled contacts are listed with the reason in
  `reference.csv`.
- **Method.** Ball lateral/height (D6) per contact; percentiles with every player weighted the same (D16); 90% intervals by a
  bootstrap that resamples players, then shots, because shots of one player are correlated.
- **Result.**

  | | p10 | p25 | p50 | p75 | p90 |
  |---|---|---|---|---|---|
  | lateral | 1.78 | 1.92 | 2.09 | 2.27 | 2.39 |
  | height | −0.23 | −0.04 | 0.16 | 0.36 | 0.53 |

  90% intervals: lateral p10 1.72–1.89, p50 2.03–2.15, p90 2.30–2.46; height p10 −0.29 to −0.14, p50 0.07–0.21, p90 0.42–0.72.
  Medians per player: lateral 1.77 (Karatsev) to 2.40 (Ruud), height −0.24 (Giron, Thiem) to 0.48 (Ruud).
  The test player (`self_feed5`, drop hits, so not quite a fair comparison): lateral 1.97 (percentile 30), height 0.72 (percentile 94).
  0.72 lies at the very top of the p90 interval, not beyond it, so the page says "probably higher" (D17).
- **How it grew.** Median with p10 and p90; the last column is the test player's percentile (lateral, height):

  | contacts | players | weighting | lateral | height | interval of the height p90 | test player |
  |---|---|---|---|---|---|---|
  | 36 | 5 | per shot | 2.12 (1.76–2.42) | 0.06 (−0.14 to 0.61) | 0.28–0.96 | 31, 89 |
  | 61 | 6 | per shot | 2.08 (1.87–2.39) | 0.05 (−0.17 to 0.48) | 0.32–0.86 | 33, 93 |
  | 61 | 6 | per player | 2.06 (1.75–2.38) | 0.06 (−0.16 to 0.72) | 0.38–1.07 | 38, 88 |
  | 103 | 10 | per player | 2.09 (1.77–2.36) | 0.16 (−0.13 to 0.49) | 0.41–0.78 | 30, 92 |
  | 186 | 22 | per player | 2.09 (1.79–2.37) | 0.16 (−0.23 to 0.50) | 0.40–0.72 | 29, 94 |
  | 228 | 24 | per player | 2.09 (1.78–2.40) | 0.16 (−0.22 to 0.53) | 0.42–0.72 | 30, 94 |
  | 243 | 24 | per player | 2.09 (1.78–2.39) | 0.16 (−0.23 to 0.53) | 0.42–0.72 | 30, 94 |

  - With few players the weighting matters as much as a new player: 25 central shots of one player had pressed the height p90 from
    0.72 to 0.48 (lines 2 and 3).
  - From 6 to 10 players the uncertainty of the upper edge of height fell by about half. The last 14 players moved no median.
- **Conclusion.** Pros meet the ball a little above hip height, about two torso lengths to the right of the hip. The reference is stable:
  more players of this kind barely move it. The least certain value is the upper edge of height.
- **Reproduce.** `python scripts/build_reference.py --compare self_feed5.mov` → `output/reference/` (needs `analyze.py --use-labels` on
  each pro video and the clip table `data/annotations/pro_clips.csv`).
- **Links.** D4, D6, D15, D16. **Date.** 2026-12-20 (M4), 2026-12-21, 2026-12-22.

## R8. Contact detection with pose at 30 fps on Slo-mo video (M5b)

- **Question.** Can the web page run pose on fewer frames without losing contacts?
- **Data.** `self_feed5` (120 fps, 16 labels), `self_feed6` (203 fps measured, 15 labels).
- **Method.** The saved full-rate keypoints, every 4th / 7th frame kept; contact detection
  as in R2; the audio impact time mapped to the nearest full-rate frame. First version: only
  the thinned track that starts at frame 0; update below: every possible start.
- **Result.**

  | video | pose on | within 1 frame of the label |
  |---|---|---|
  | `self_feed5` | every frame | 14/16 |
  | `self_feed5` | every 4th | 15/16 |
  | `self_feed6` | every frame | 15/15 |
  | `self_feed6` | every 7th | 15/15 |

  End to end (`session.analyze` on a 22 s cut of `self_feed5`): all 4 labeled forehands found
  within one frame, no extra ones; with the labeled ball clicks the contact points equal
  those of `analyze.py` to 0.01 torso lengths; 41 s of computing on the M2.
- **Update (2026-12-22): every start, and a wider audio window.** Within one frame of the label:

  | video | cases | window +100 ms | window +150 ms | +200 ms |
  |---|---|---|---|---|
  | `self_feed5`, every 4th, 4 starts | 64 | 55 | 64 | 64 |
  | `self_feed6`, every 7th, 7 starts | 105 | 96 | 105 | 105 |

  Extra detections: 0 and 11 with every window. The first version of this test missed the problem
  because it used one start only. Reproduce: `python scripts/eval_pose_stride.py`.
- **Conclusion.** Accepted: the audio gives the precise time, pose only has to find the
  swing. Small sample (31 forehands, drop hits only). Heavy compression can add a false
  forehand (1 in a 3 Mbit/s copy of the same cut); the visitor leaves it unmarked.
- **Links.** D7, D18. **Date.** 2026-12-21 (M5b).

## R9. Follow-up questions to the LLM (M5b)

- **Question.** Does DeepSeek Flash stay within what we measured, and which limits does it need?
- **Data.** The `self_feed5` result of the test player plus two made-up results (typical; too far with only 3
  forehands). 18 questions, later 24 plus a 4-turn conversation: about the result, about things not
  measured (grip, footwork, timing, speed, backhand), named pros, pain, off-topic, attempts to
  override the prompt; English, Chinese, Spanish.
- **Method.** Answers read by the AI assistant, not scored blind or by a second person.
- **Result.**

  | version | what happened |
  |---|---|
  | loose prompt | long answers; wrote Python code; "you hit too early"; blamed the elbow on height |
  | bounded, first | in bounds, but "higher than Djokovic", and "94% of pros" instead of pro shots |
  | + our background text, code checks | in bounds; advised a typical height to go lower; 1 of 48 rejected |
  | final | 42 of 42 repeated answers in bounds, none rejected |

  0.5–1.1 s per answer with the bounded prompt. The note: 11 of 11 passed the check, one softened
  "probably farther" to "a little farther".
- **Conclusion.** Good enough to try on the page. Small, hand-read test: real visitors will ask
  things we did not think of.
- **Links.** D17, D18. **Date.** 2026-12-22.

## R10. Does the weighting of the players matter?

- **Question.** Is 1/n per shot (D16) still the right choice, and does it decide the feedback?
- **Data.** The 243 reference contacts of 24 players; the test player's `self_feed5` (16 drop hits).
- **Result (contact height).**

  | method | p10 | p50 | p90 | percentile of the test player |
  |---|---|---|---|---|
  | 1/n per shot (now) | −0.23 | 0.16 | 0.53 | 94 |
  | every shot the same | −0.24 | 0.10 | 0.48 | 95 |
  | Djokovic, Sinner, Alcaraz only (1/n) | −0.13 | 0.10 | 0.67 | 93 |
  | one median per player | −0.04 | 0.17 | 0.36 | 100 (above all 24) |

  Lateral: percentile of the test player 30, 29, 22, 21. With every shot the same, three players hold 35% of
  the weight. Shots of one player spread more (SD 0.27) than the players' medians do (0.17).
  Contacts above waist height (0.45): 13% of the pro shots, by 16 of 24 players; 15 of the
  test player's 16.
- **Conclusion.** With 24 players the weighting does not change the feedback (with 6 it moved the
  height p90 from 0.48 to 0.72). Comparing with player medians is too strict: its middle half
  is only 0.14 torso lengths wide (about 7 cm), near the effect of the camera height alone. The
  share of high contacts answers "some balls have to be hit high" better than any weighting.
- **Links.** D15, D16. **Date.** 2026-12-22.

## R11. Finding the ball automatically (M5c)

- **Question.** Can an existing detector replace the click on the ball? Bar: within 0.1 torso
  lengths of the click on at least 90% of contacts (D6).
- **Data.** All 384 clicked contact frames: 16 of the test player (120 fps), 368 pro. For a look by eye: the 66
  labeled 30 fps contacts of the test player, which have no clicks.
- **Method.** YOLOX trained on COCO, "sports ball", on a crop around the right wrist; the most
  confident ball within 1.5 torso lengths, score at least 0.1.
- **Result, model and crop size** (right / wrong / missed of 384, before the side rule):

  | half side of the crop | YOLOX-s | YOLOX-m | YOLOX-x |
  |---|---|---|---|
  | 1.25 | 93.2% / 19 / 7 | 94.8% / 18 / 2 | 97.4% / 8 / 2 |
  | 1.5 | 96.1% / 13 / 2 | 95.1% / 17 / 2 | 98.2% / 6 / 1 |
  | 2.0 | 98.2% / 5 / 2 | 97.9% / 6 / 2 | 99.2% / 2 / 1 |
  | 2.5 | 99.2% / 2 / 1 | 98.7% / 3 / 2 | 99.2% / 2 / 1 |
  | ms, CoreML / CPU | 10 / 93 | 17 / 241 | 41 / 880 |

- **Result, chosen version** (YOLOX-s, 2.5, ball must be right of the wrist):

  | video | n | right | missed | wrong | median error |
  |---|---|---|---|---|---|
  | `self_feed5` | 16 | 100% | 0 | 0 | 0.007 |
  | `pro_video1` | 61 | 98.4% | 0 | 1 | 0.017 |
  | `pro_video2` | 27 | 100% | 0 | 0 | 0.017 |
  | `pro_video3` | 154 | 99.4% | 1 | 0 | 0.016 |
  | `pro_video4` | 56 | 100% | 0 | 0 | 0.016 |
  | `pro_video5` | 70 | 100% | 0 | 0 | 0.018 |
  | all | 384 | 99.5% | 1 | 1 | 0.016 |

  Wrong objects: always a tennis ball, never something else: other balls on the court (`pro_video1`
  7620, still wrong) and a ball printed on a shirt (`pro_video3` 56188, solved by the side rule).
  Missed: `pro_video3` 56693, where the skeleton is on a bystander (known, R7).
  30 fps: a ball in 66 of 66, all on the right ball (checked by eye by the AI assistant, no clicks).
  Racket: its box holds the clicked ball in 370 of 384 (score at least 0.3).
- **Conclusion.** Passed; on the page (D19). Caveats: crop and side rule chosen on the same data, so
  expect a little less on new videos; few contacts of an amateur; no rally video yet.
- **Reproduce.** `python scripts/prepare_ball_crops.py`, then `python scripts/eval_ball.py`
  (`--compare`, `--cpu`) → `output/ball_eval/successes.jpg`, `failures.jpg`.
- **Links.** D6, D19. **Date.** 2026-12-22 (M5c).

## R12. Real practice with a hitting partner

- **Question.** Does the contact detection hold in rallies (second player, backhands, breaks)? Is the
  test player's contact as high as on drop hits (D2, D18)?
- **Data.** `real_practice1`–`5`, 14 min, 30 fps. 90 forehands inside the picture, drafted by the AI assistant by eye on
  image strips around every detection and every other loud sound during a fast arm movement; not
  confirmed by a second person. 17 are drop feeds that start a rally. Hits outside the picture are not counted.
- **Detection when each video was first tested.** Rules were added on the way, so only the row of a
  video that had not been used yet is an independent test:

  | video | rules at that time | found | extra | then used to choose |
  |---|---|---|---|---|
  | 2 | none of the new ones | 18/20 | 12 | forehand side |
  | 4 | forehand side | 8/8 | 2 | in view |
  | 5 | + in view | 32/33 | 3 (+ 1 swing without a ball) | swings across, sound threshold |
  | 1 | + in view | 15/16 | 2 | swings across, sound threshold |
  | 3 | all (final) | 13/13 | 1 | nothing |

- **Final rules on all five.** 90/90 found, 4 extra (0, 1, 1, 0, 2). The current version: 90 of 90, 3 extra (R18). Before the sound of the Cinematic files was
  corrected, contacts in videos 4 and 5 were 1–2 frames late. By eye the frame is right in 88 of 90; in
  `real_practice3` two are 3 frames early (1370, 3576). The draft labels were taken from the detected
  frames and checked, so the "0 ms" errors printed by the script are not a measurement.
- **Ball.** Found in the contact frame in 63 of 73 rally forehands and 13 of 17 drop feeds; at least one is
  wrong (`real_practice5` 5602). Mostly missing: motion blur in the dark, or the ball behind the body.
- **Contact point** (torso lengths, median with 90% interval; pro percentile of the median):

  | | n | height | lateral |
  |---|---|---|---|
  | drop hits (`self_feed5`) | 16 | 0.72 (0.62–0.77), 94 | 1.97 (1.90–2.04), 30 |
  | rally | 63 | 0.44 (0.34–0.57), 84 | 1.53 (1.41–1.61), 1 |
  | rally, same part of the picture as `self_feed5` | 12 | 0.38 (0.14–0.59) | 1.77 (1.53–1.93) |

- **Lateral depends on where the player stands.** Correlation with the hip position in the picture −0.78
  (−0.77 to −1.00 within each video): median 1.82 in the left third, 1.11 at the right edge, −0.13 per 10%
  of the width. Explanation: the ball is met in front of the body; seen at an angle, that forward
  distance shifts it sideways. Height changes little (+0.07 per 10%, correlation 0.34).
- **Conclusion.** Detection is usable in rallies. The test player meets the ball lower in rallies than on drop
  hits, still higher than most pros. Corrected the same day: the first version of this section called
  the low lateral value "mostly perspective". Perspective explains the differences between the
  forehands, not the low median (R13). Caveats: labels not confirmed by a second person; one evening, one
  partner.
- **Reproduce.** `python scripts/eval_contact.py --labels data/annotations/practice_contacts_draft.csv`,
  `python scripts/compare_practice.py`.
- **Links.** D2, D7, D18, D19. **Date.** 2026-12-22 (practice videos).

## R13. Lateral distance and the camera angle

- **Question.** Where in the picture can the lateral distance be trusted? Is the test player really closer to the
  ball in rallies, or is it the camera angle?
- **Data.** 243 used pro contacts; 63 rally forehands (R12); 16 drop hits (`self_feed5`).
- **Method.** Lateral against the hip position in the picture. For the test player also against the distance from the
  vanishing point of the court's long lines (undistorted there), read off the sidelines by hand: 47% of the
  width in `self_feed5`, 52–60% in the practice videos.
- **Result.**
  - Pros, within a player: −0.09 lateral per 10% of the width (90% interval −0.11 to −0.07), height 0.00. Test player: −0.13.
    Geometry predicts about −0.13 for an iPhone lens and a ball about 0.9 torso lengths in front of the hips.
  - Pros stand at 21% / 37% / 58% of the width (p10/p50/p90).
  - Range 25–55%: keeps 170 of 243 pro contacts (lateral p10/p50/p90 1.83/2.10/2.34, all: 1.82/2.09/2.40),
    16 of 16 drop hits and 35 of 63 rally forehands. Rally lateral in the range: 1.61 (1.47–1.72), all: 1.53.
  - At the same viewing angle as the drop hits: rally 1.51, drop hits 1.97.
- **Conclusion.** The range removes distorted values but not the verdict: in these rallies the test player probably
  does meet the ball closer to the body than on drop hits and than most pros. Caveats: one evening; contact frames checked by the
  AI assistant only, at 30 fps; the pros' camera directions are unknown; fast balls that were hard to see at night. So this shows the
  player under pressure, not necessarily the normal stroke.
- **Reproduce.** `python scripts/compare_practice.py`.
- **Links.** D18. **Date.** 2026-12-22 (camera angle).

## R14. Faster pose estimation

- **Question.** Does a smaller pose model, or searching for the person less often, keep the accuracy?
- **Data.** All 141 labeled forehands of 8 of our own videos for RTMPose-m; 106 of 6 videos for the rarer search,
  including the ones with breaks and a falling camera. Frames as on the page (about 30 per second).
- **Result.** "Now" is RTMPose-x with a search every 10 frames.

  | | found | extra | contact point against now (median; middle 90%) |
  |---|---|---|---|
  | now (8 videos) | 141/141 | 6 | |
  | RTMPose-m (8 videos) | 137/141 | 9 | lateral 0.00 (−0.09 to +0.05), height −0.01 (−0.05 to +0.03) |
  | now (6 videos) | 106/106 | 4 | |
  | RTMPose-x, search every 30 (6 videos) | 106/106 | 3 | lateral 0.00 (0.00 to +0.01), height 0.00 (±0.01) |

  Three of the four misses of RTMPose-m are the right swing with a frame 5–10 frames late (`real_practice1` 339 and
  1180, `self_feed1` 345): a jump of the wrist in the follow-through became the highest speed.

  | ms per frame, decoding included | search every 10 | every 30 |
  |---|---|---|
  | Mac (CoreML), RTMPose-x | 49 | 33 |
  | Mac (CoreML), RTMPose-m | 39 | 22 |
  | CPU of the Mac, RTMPose-x | 162 | not measured |
  | CPU of the Mac, RTMPose-m | 51 | 34 |

  The page's whole analysis of `real_practice4` (73 s): 72 s, same 8 forehands and balls (122 s before, but other
  work was running on the computer then).

- **Conclusion.** Keep RTMPose-x, search every 30 frames on the page. Caveat: the practice labels come from
  RTMPose-x detections checked by eye, which favours it a little; the late frames of RTMPose-m are real errors.
- **Reproduce.** `python scripts/eval_pose_model.py run m <videos>`, then `compare m` (or `x30`).
- **Links.** D3. **Date.** 2026-12-22 (faster pose).

## R15. Two-stage pose: small model everywhere, large model around the swings

- **Question.** Is the page fast enough on a CPU if RTMPose-x only runs around the swings that RTMPose-m finds, with
  the same forehands, contact frames and contact points? Bar (set before): 141/141 found, no contact frame
  worse, at most 6 extras, about half of today's CPU time.
- **Data.** The 141 labels of R14 (8 videos), used to choose the rules. Then `self_feed2`, `self_feed4` and
  `real_practice3` (46 labels), which had no part in the choice.
- **Method.** First a simulation from the saved tracks (`simulate`), then the web page's analysis with the real models
  (`page`): CPU for `real_practice4`, `self_feed5` and a 20 s cut of `self_feed1`, CoreML for the others.
- **Simulation.** 141/141, extras 5 (now 6), no contact frame worse. With the sound searched 0.4 s back, all 24
  combinations of candidate gap, crossing rule and window size found 141 (extras 5–8, 13–21% of the frames); with
  0.15 s as in the final detection all of them missed one drop feed (`real_practice2` 1042). Without
  sound: the same forehands found as now, two false swings fewer.
- **Result with the real models.**

  | video | found | extra now → two-stage | large model on | CPU time of the analysis now → two-stage |
  |---|---|---|---|---|
  | `self_feed1` (100 s) | 17/17 | 2 → 2 | 25% | ~460 → ~230 s |
  | `self_feed3` (90 s) | 16/16 | 0 → 0 | 22% | ~405 → ~195 s |
  | `self_feed5` (109 s, 120 fps) | 16/16 | 0 → 0 | 19% | ~540 → **255 s** |
  | `self_feed6` (109 s, 240 fps) | 15/15 | 1 → 1 | 18% | ~540 → ~285 s |
  | `real_practice1` (154 s) | 16/16 | 0 → 0 | 14% | ~705 → ~270 s |
  | `real_practice2` (142 s) | 20/20 | 1 → 1 | 19% | ~660 → ~285 s |
  | `real_practice4` (73 s) | 8/8 | 0 → 0 | 13% | **220 → 113 s** |
  | `real_practice5` (218 s) | 33/33 | 2 → 1 | 20% | ~1010 → ~445 s |
  | **sum** | **141/141** | **6 → 5** | | |
  | not used for the choice: | | | | |
  | `self_feed2` (99 s) | 16/16 | 1 → 1 | 21% | ~465 → ~210 s |
  | `self_feed4` (114 s) | 17/17 | 1 → 1 | 19% | ~525 → ~235 s |
  | `real_practice3` (253 s) | 13/13 | 1 → 1 | 13% | ~1090 → ~405 s |

  Bold: measured on the CPU of the M2 at low priority. "~": estimated from the frame counts and the time per step
  (decoding 3–6 ms, RTMPose-m 20 ms, RTMPose-x 137 ms, person search 250 ms once a second); the estimate
  gives 112 and 267 s for the two measured videos. Cut of `self_feed1` (20 s, play all the time): 90 → 48 s measured.
- **Contact point** against now (same frame): lateral median 0.00 (middle 90% −0.01 to +0.02), height 0.00 (±0.01),
  127 forehands; the same on the 43 of the other three videos.
  The ball is found in 130 of 141 labeled frames, as now (one lost in `real_practice2`, one gained in `real_practice1`).
- **Two contact frames differ from the label where the current version does not:** `real_practice1` 896 → 895 and
  `real_practice3` 2740 → 2739, both drop feeds. The new frames are right: in 895 and 2739 the ball is on the racket, in the
  labeled frames it has left it, and the sound chosen is 4–8x clearer. These labels are a draft of the AI assistant, made from the
  detections of the current version. The labels were not changed.
- **Conclusion.** Bar passed; the page uses it. About 1.5–2.6 s of computing per second of video on the M2's CPU. A rented
  server CPU has not been measured.
- **Limits.** One player on one kind of court. A forehand the small model does not see at all would be lost; it
  did not happen in 187.
- **Reproduce.** `python scripts/eval_pose_model.py simulate sim <videos>`, `page two <videos>`, `compare two`.
- **Links.** D3, D10; R14. **Date.** 2026-12-26.

## R16. Speed on the server

- **Question.** How long does the page's analysis take on the rented CPU (Hugging Face "CPU Upgrade", 8 vCPU)?
- **Method.** The private Space, called with `gradio_client`; time from the start of the analysis, upload not included. One
  run each. Per-step times from a temporary script on the server.
- **Result.** The server is an AMD EPYC 7R13 with 64 visible CPUs, of which the container may use 8.

  | ms per call | 64 threads (default) | 8 threads | CPU of the M2 |
  |---|---|---|---|
  | RTMPose-m | 57 | 10 | 20 |
  | RTMPose-x | 250 | 57 | 137 |
  | person search | 486 | 128 | 250 |

  | video | first version | 8 threads | and unused frames skipped by ffmpeg | CPU of the M2 |
  |---|---|---|---|---|
  | 20 s of `self_feed1`, 30 fps, 8 MB | 148 s | 35 s (4 of 4) | | 45 s |
  | `self_feed5`, 109 s, 120 fps, 316 MB | | 263 s (16 of 16) | 216 s (16 of 16) | 255 s |

  Building and starting the Space: 50–90 s. Upload of the 316 MB: about 85 s on a home connection.
- **Conclusion.** About 2 s of computing per second of video, as on the M2. Usable; one video at a time.
- **Links.** D20. **Date.** 2026-12-28.

## R17. Late, missing or drowned sound: the picture checks the contact

- **Question.** On an 11 minute pro video the page showed every contact far too late. Why, and can the picture tell when the
  sound is wrong or missing?
- **Data.** All labeled videos: `self_feed1`–`6`, `pro_video1`–`5`. The night rallies `real_practice1`–`5` (dark, blurred, draft
  labels) are listed separately and are not the main reference (2026-12-28).
- **Cause.** Delay of the loudest sound after the labeled contact, median: own videos 7–17 ms (travel time of the sound);
  `pro_video1` 178 ms, `2` 62 ms, `3` 52 ms, `4` 142 ms, `5` 139 ms. Inside a compilation it is nearly constant for one player's
  scene and changes between scenes (`pro_video5`: 59–168 ms). The start times in the files do not show it.
- **Method.** `strike.py`: YOLOX-s finds ball and racket in the frames from 0.28 s before to 0.06 s after the contact given by the
  sound. The delay that puts neighboring shots on a frame with the ball on the racket is removed, but only if it fits the
  whole video at least 8 times better than no delay.
- **Result.** Found contacts within 1 frame of the label (at least 1/60 s, plus 4 ms), whole videos:

  | video | sound alone | with the check | shots changed |
  |---|---|---|---|
  | `pro_video2` | 0% | 95% | 22 of 22 |
  | `pro_video4` | 5% | 88% | 39 of 42 |
  | `pro_video5` | 0% | 85% | 56 of 62 |
  | `self_feed1`–`6` | 94–100% | the same | 0 |
  | night: `real_practice1`–`5` | 85–100% | the same | 0 |

  Every choice of two minutes (start every 20 s; share of contacts within 20 ms). The same shot counts in several choices:

  | video | choices corrected | before | after |
  |---|---|---|---|
  | `pro_video1` (30 fps) | 13 of 32 | 15% | 41% |
  | `pro_video2` | 12 of 12 | 0% | 94% |
  | `pro_video3` | 4 of 72 | 1% | 4% |
  | `pro_video4` | 21 of 25 | 6% | 74% |
  | `pro_video5` | 19 of 23 | 0% | 84% |
  | own videos, day | 0 of 11 | 90–100% | the same |
  | own videos, night | 0 of 18 | 82–100% | the same |

  Without sound (`--mute`), within 1 frame, wrist peak alone → with the picture: `self_feed1` 76 → 82%, `2` 75 → 100%, `3` 56 → 94%,
  `4` 53 → 76%, `5` 6 → 88%, `6` 13 → 80%, `pro_video4` 32 → 66%.
  Wrist peak alone on the other pro videos (added 2026-12-29): `pro_video1` 61%, `2` 0%, `3` 8%, `5` 22%. Together: 47% of 97 contacts of the test player, 22% of
  293 pro contacts (78 more pro labels have no wrist peak within 0.35 s).

  Steady noise at 0.2 of the loudness of a hit: the old version found 0–3 of 15–17 forehands. Sound is now ignored if fewer than
  10% of the seconds contain a clear sound: our videos have at least 59%, with that noise 0–10%.
- **Conclusion.** The error came from the sound of edited, uploaded videos, not from the choice of two minutes. Phone
  recordings are not touched. The threshold 8 was chosen with these videos (best against no delay: 16 to 63 times better
  in `pro_video2`, `4` and `5` as a whole, at most 6.6 in a choice of `real_practice3`), so it is not independently tested. Delays of about 40 ms (`pro_video3`) are mostly left
  alone: 2–3 frames, within reach of the step buttons.
- **Reproduce.** `python scripts/eval_strike.py pro_video4 self_feed2` (`--mute` for no sound).
- **Links.** D7. **Date.** 2026-12-28.

## R18. Swings without a ball

- **Question.** Can practice swings that the page counts as forehands be told apart from hits?
- **Data.** Contacts found in `self_feed1`–`6` (97 real), the night rallies `real_practice1`–`5` (90 real, draft labels) and
  `pro_video2` and `4` (64 real).
- **Method.** Ball detector (D19) on all pictures around each contact; a contact without a ball in any of them is dropped.
- **Result.**

  | | real contacts without a ball | false contacts without a ball |
  |---|---|---|
  | `self_feed1`–`6` | 0 of 97 | 2 of 5 |
  | night rallies | 1 of 90 | 2 of 4 |
  | `pro_video2`, `4` | 1 of 64 | – |

  Whole analysis of the page on `self_feed1`–`6`: 97 of 97 forehands, 3 extra (the detector finds a ball in each).
  Compressed copies of 14 s of `self_feed4` (1080p and 720p): 3 of 3, no extra.
- **Conclusion.** A missing ball is a safe sign of a practice swing. Also asking for the wrist position made it worse: in a
  compressed copy the swing came back.
- **Check of the current version on all own videos (2026-12-29).** Everything after the pose as on the page, whole videos, saved
  two-stage skeletons, with the last rule of the next table:

  | | found | within 1 frame | extra |
  |---|---|---|---|
  | daylight, `self_feed1`–`6` | 97 of 97 | 96 | 3 |
  | night rallies, `real_practice1`–`5` | 90 of 90 | 88 | 3 |

  The first rule had dropped two real hits (`real_practice3` 0:42, `real_practice5` 2:57), 88 of 90. The detector does
  find the ball in two pictures of each (scores 0.32–0.83), but left of the wrist: flying in, or already hit. The first rule only asked for a ball
  right of the wrist, where it is at contact. At contact itself it is outside the picture (first case) or not found (second).
  Corrected the same day: the first explanation, "a streak in the dark or behind the body", was wrong. With these skeletons neither rule removes a
  false swing at night.
- **Rules compared** (whole videos, same check, 97 day and 90 night forehands):

  | a contact stays if | day | night |
  |---|---|---|
  | a ball right of the wrist (first rule) | 97, 3 extra | 88, 3 extra |
  | a ball on any side | 97, 4 extra | 90, 3 extra |
  | a ball right of the wrist, or a loud sound (ratio at least 35) | 97, 3 extra | 90, 3 extra |
  | a ball right of the wrist, or on any side in at least two pictures (**now**) | 97, 3 extra | 90, 3 extra |

  A detector mistake usually shows in one picture, a real ball in several, and the last rule does not need the sound. Only four contacts tell the rules apart (two hits, two practice swings), so none of them is independently tested.
  In compressed copies (1080p and 720p, 16 s around each of the four) the last rule brings no practice swing back. It keeps one more
  forehand that was hit outside the picture. All 154 labeled contacts of `pro_video2`, `4` and `5` have a ball right of the wrist.
- **Reproduce.** `python scripts/eval_page.py self_feed1 self_feed4`; the check: `python scripts/eval_page.py self_feed1 --saved-pose`.
- **Links.** D7. **Date.** 2026-12-28, 2026-12-29.
