# Contact Point

Where do you meet the ball on your forehand, and how does that compare with professional players? This
project answers the question from one phone video, filmed from behind.

**Try it: [qizhengyang3-contact-point.hf.space](https://qizhengyang3-contact-point.hf.space)** (click "See an example
first"; no video needed; the server sleeps when unused and may need a moment to wake up)

![A forehand in slow motion with the tracked skeleton; it stops at the contact frame and shows the ball and the zone where pros meet it](docs/images/swing.gif)

- Finds the forehands in the video, the frame of contact and the ball in it. The visitor can check and correct each one.
- Measures height and distance of the ball relative to the body, in torso lengths, so that players of different size and
  distance to the camera can be compared.
- Compares them with a reference of 243 practice forehands of 24 professional players, built for this project.
- Sums up the result in one or two sentences, and gives a tip only when the difference is clear.

## How it works

```mermaid
flowchart LR
    V[Phone video] --> P[Pose of the player<br/>RTMPose, two stages]
    V --> S[Sound]
    P --> C[Contact frame]
    S --> C
    C --> B[Ball at contact<br/>YOLOX]
    B -->|checks or replaces the sound| C
    B --> M[Contact point<br/>in torso lengths]
    P --> M
    M --> R[Comparison with<br/>24 pros]
    R --> F[Verdict from rules,<br/>worded by an LLM]
```

1. **Pose.** A small model follows the player through the whole video. A large one runs only around the swings, on 13–25% of
   the frames, and gives the final keypoints.
2. **Contact frame.** The speed of the racket wrist finds the swing, the sound of the hit finds the moment. Wrist speed alone
   is up to 90 ms late, because at contact the wrist moves along the camera axis.
3. **Ball.** A detector looks for the ball around the wrist. It also checks the sound: in edited videos the sound can be late,
   and the picture corrects it. If the video has no usable sound, the picture replaces it.
4. **Comparison.** Percentiles with every pro weighted the same, and bootstrap intervals that say how sure the reference is.
5. **Feedback.** Rules decide the verdict. The LLM only rephrases it; code rejects any text that contains a number, and the
   rule sentence stays if anything fails.

The models are pretrained and used through ONNX Runtime. The work of this project is everything around them: the detection logic,
the labeled data, the reference, the evaluation and the web app.

Built with Claude Code as the main programmer. I chose the problem, recorded the videos, labeled the main data, made the key decisions and
tested the result. Developed in a private repository from November to December 2026.

## Results

| question | data | result |
|---|---|---|
| Are the forehands found? | 97 forehands, 6 daylight videos (30, 120, 240 fps) | 97 found, 3 false ones |
| Is the contact frame right? | the same videos | 96 of 97 within one frame |
| And in rallies at night? | 90 forehands, 5 videos (30 fps), draft labels | 90 found, 3 false ones |
| Is the ball found? | 384 contacts marked by hand | 99.5% within 0.1 torso lengths |
| Is late sound corrected? | 5 edited videos of pros | in three, right frames go from 0–5% to 85–95%; in two, most stay late |
| Is two-stage pose faster? | 73 s video on a laptop CPU | 220 s → 113 s, same forehands |

**How to read these numbers.** The detection rules were developed on the same videos, and all of them show one player. Expect less on
new players, courts and cameras. The best independent check so far is one rally video, tested before it was used for any choice:
13 of 13 found, 1 false one. Every experiment, with its method and limits, is in [RESULTS.md](RESULTS.md).

<img src="docs/images/result.png" alt="Result page: one sentence of feedback, the contact frame with the pro zone, and two scales" width="420">

## The web app

- Python and Gradio in a Docker container on Hugging Face Spaces, 8 CPU cores, no GPU: about 2 s of computing per second of video.
- The first version on the server needed 148 s for a 20 s clip. ONNX Runtime had started 64 threads, one for each CPU of the machine, but
  the container may use 8. With 8 threads it takes 35 s.
- One analysis at a time with a waiting line, daily limits, and uploads that are deleted within two hours. No accounts, no
  stored videos.
- The analysis ([`session.py`](src/tennis_contact/session.py)) knows nothing about the web page, so another front end can use it.

## Limits

- Right-handed forehands only, filmed from behind. From there the camera sees height and sideways distance, not how far in front of
  the body the ball is met.
- At 30 fps the ball is often on the strings in no frame. Slo-mo or 60 fps is better.
- Practice swings next to a lying ball and underhand feeds can count as forehands; the visitor skips them.
- The pros were filmed in practice. A contact that differs from theirs is not automatically a mistake.

## Next steps

- A small trained model that finds the contact frame from the pose sequence, for videos without usable sound.
- Videos of other players in daylight at 60 fps, as an independent test.
- A second camera from the side, to see how far in front of the body the ball is met.

## Run it yourself

```bash
pip install -e ".[web,dev]"   # Python 3.11 or newer; also needs ffmpeg
pytest                        # 155 tests, no video needed
python app.py                 # http://localhost:7860
```

The page needs the pro reference in `output/reference/`. It is not in this repository: it was measured on practice videos that
belong to others. Only measurements are used, the videos are not redistributed;
[`scripts/build_reference.py`](scripts/build_reference.py) shows how it is built.

The LLM is optional: copy `.env.example` to `.env` and add a DeepSeek API key.

## In this repository

| | |
|---|---|
| [`src/tennis_contact/`](src/tennis_contact) | the package: video, pose, contact, ball, metrics, reference, feedback, web page |
| [`scripts/`](scripts) | command-line tools: labeling, evaluation, building the reference |
| [`DECISIONS.md`](DECISIONS.md) | every technical decision, with the alternatives that were rejected |
| [`RESULTS.md`](RESULTS.md) | every experiment: question, data, method, result, limits |
| [`LESSONS.md`](LESSONS.md) | eight problems: how they were noticed, the cause, the solution |

Code: MIT license. The models (RTMPose, YOLOX) are published under Apache-2.0, but part of their training data is for
non-commercial use only. This is a free demo.
