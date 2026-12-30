"""The web page (Gradio): upload a video, check each forehand, see the feedback (M5b, D18).

Only layout and event handling; the analysis is in ``session.py`` and ``feedback.py``.
"""

import copy
import logging
import platform
from functools import lru_cache
from html import escape
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from tennis_contact.ball import BallDetector
from tennis_contact.coach import coaching_note
from tennis_contact.feedback import Assessment, Reference, assess, pro_zone_px
from tennis_contact.limits import DailyLimit
from tennis_contact.session import (
    CLIP_S,
    DETECT_EVERY,
    MAX_DURATION_S,
    POSE_SHARE,
    Session,
    Shot,
    VideoError,
    analyze,
    view_box,
)
from tennis_contact.two_stage import TwoStagePose
from tennis_contact.video import duration, first_frame
from tennis_contact.visualize import draw_ball_ring, draw_pro_zones

INTRO = """
<header>
  <h1>Contact Point</h1>
  <p class="lede">The most important moment of every shot. See how yours compares with the pros.</p>
</header>
"""

FILMING = """
<ul class="tips">
  <li><b>Behind you</b>3–5 m back, at chest to head height, pointing straight down the court</li>
  <li><b>Whole body</b>Stand a little left of the middle, racket in the picture, sound on</li>
  <li><b>Right-handed</b>Ten forehands or more; from a long video you choose two minutes</li>
  <li><b>Slo-mo or 60 fps</b>At 30 fps the camera can miss the hit; skip those shots</li>
</ul>
"""

PRIVACY = """
<p id="privacy">Your video is used for this analysis only and is deleted from the server within
two hours. Please upload only videos of yourself, or of people who agreed. The text of the result
may be worded by an AI service (DeepSeek), which gets the verdict in words, never your video.</p>
"""

LEGEND = """
<p class="legend">
  <span><i class="key pro"></i>where {who} the ball (inner box half, outer box 80%)</span>
  <span><i class="key you"></i>{whose} ball</span>
  <span><i class="key hip"></i>{whose} hip</span>
</p>
"""

CSS = """
.gradio-container { max-width: 700px !important; margin: 0 auto !important;
  padding: 16px 20px 56px !important; }
.gradio-container > .main { padding-left: 0 !important; padding-right: 0 !important; }
header { text-align: center; margin-bottom: 20px; }
header h1 { font-size: clamp(30px, 6vw, 44px); line-height: 1.1; letter-spacing: -0.025em;
  font-weight: 650; margin: 0 0 12px; }
.lede { font-size: 17px; color: var(--body-text-color-subdued); margin: 0; }
.tips { list-style: none; display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px 28px;
  padding: 0; margin: 12px 0 0; }
.tips li { font-size: 14px; line-height: 1.45; color: var(--body-text-color-subdued); margin: 0; }
.tips b { display: block; color: var(--body-text-color); font-weight: 600; margin-bottom: 2px; }
.step { text-align: center; }
.step h2 { font-size: 24px; letter-spacing: -0.015em; font-weight: 650; margin: 0 0 4px; }
.step p { color: var(--body-text-color-subdued); margin: 0; font-size: 15px; 
  min-height: 24px; }
.timeline { position: relative; height: 4px; border-radius: 2px; margin: 14px 10px 10px;
  background: var(--border-color-primary); }
.timeline { cursor: pointer; }
.timeline::before { content: ""; position: absolute; inset: -18px -10px -16px; }  /* for fingers */
.timeline i { position: absolute; top: 50%; width: 10px; height: 10px; border-radius: 50%;
  box-sizing: border-box; transform: translate(-50%, -50%);
  background: var(--body-background-fill); border: 2px solid var(--body-text-color-subdued); }
.timeline .confirmed { background: #047857; border-color: #047857; }
.timeline .skipped { background: var(--body-text-color-subdued); opacity: .45; }
.timeline .current { width: 18px; height: 18px; opacity: 1; z-index: 1;
  box-shadow: 0 0 0 3px var(--body-background-fill), 0 0 0 5px #f47230; }
.position { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 16px;
  font-size: 14px; margin: 0 0 4px;
  font-variant-numeric: tabular-nums; }
.position span { color: var(--body-text-color-subdued); }
.position b { color: var(--body-text-color); }
.verdict { font-size: 21px; line-height: 1.45; letter-spacing: -0.01em; margin: 8px 0 0; }
.legend { font-size: 14px; color: var(--body-text-color-subdued); margin: 0; display: flex;
  flex-wrap: wrap; gap: 4px 20px; }
.key { display: inline-block; width: 12px; height: 12px; margin-right: 7px;
  vertical-align: -1px; box-sizing: border-box; }
.key.pro { border: 2px solid #257de0; background: rgba(37, 125, 224, .25); }
.key.you { border: 3px solid #f47230; border-radius: 50%; }
.key.hip { border: 2px solid #191919; background: #fff; border-radius: 50%; }
.scales { display: grid; gap: 26px; margin: 18px 0 4px; }
.scale-head { display: flex; justify-content: space-between; gap: 12px; font-size: 15px; }
.scale-head span:last-child { color: var(--body-text-color-subdued); text-align: right; }
.track { position: relative; height: 8px; border-radius: 4px; margin: 14px 0 8px;
  background: var(--border-color-primary); }
.track .middle { position: absolute; left: 25%; width: 50%; height: 100%; background: #257de0; }
.track .mark { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%;
  background: #f47230; border: 3px solid var(--body-background-fill);
  transform: translate(-50%, -50%); }
.ends { display: grid; grid-template-columns: 1fr auto 1fr; font-size: 13px;
  color: var(--body-text-color-subdued); }
.ends span:last-child { text-align: right; }
.problem { color: #b3261e; font-weight: 600; font-size: 15px; margin: 4px 0 16px; }
.dark .problem { color: #ff9d94; }
.high { font-size: 15px; line-height: 1.5; margin: 24px 0 0; }
.note { font-size: 14px; color: var(--body-text-color-subdued); margin: 20px 0 0; }
#privacy { font-size: 13px; line-height: 1.5; color: var(--body-text-color-subdued); margin: 0; }
.example { text-align: center; font-size: 14px; color: var(--body-text-color-subdued); margin: 0; }
.example b { color: var(--body-text-color); }
#clip { padding: 0; border: 0 !important; background: none; box-shadow: none; }
#clip .head, #clip .min_value, #clip .max_value { display: none; }
#clip input[type=range] { -webkit-appearance: none; appearance: none; width: 100%; height: 44px;
  margin: 0; border-radius: 10px; background: var(--border-color-primary); cursor: grab; }
#clip input[type=range]::-webkit-slider-runnable-track { height: 44px; background: none; }
#clip input[type=range]::-moz-range-track { height: 44px; background: none; }
#clip input[type=range]::-moz-range-progress { background: none; }
#clip input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; height: 44px; margin: 0;
  width: var(--clip-share); min-width: 28px; border-radius: 10px; border: 3px solid #047857;
  background: rgba(4, 120, 87, .35); box-shadow: none; box-sizing: border-box; }
#clip input[type=range]::-moz-range-thumb { height: 44px; width: var(--clip-share);
  min-width: 28px; border-radius: 10px; border: 3px solid #047857;
  background: rgba(4, 120, 87, .35); box-shadow: none; box-sizing: border-box; }
.clip { font-size: 15px; line-height: 1.5; margin: 0; }
.clip span { color: var(--body-text-color-subdued); }
#shot img { cursor: crosshair; }
#status { min-height: 88px; }
.line { font-size: 15px; line-height: 1.5; text-align: center; margin: 4px 0 0; }
#line:has(.line:empty) { display: none; }
.in-line #status .meta-text, .in-line #status .meta-text-center { visibility: hidden; }
@media (max-width: 560px) {
  .step p { min-height: 48px; }
  .tips { grid-template-columns: 1fr; gap: 12px; }
  .gradio-container { padding: 20px 0 40px !important; } }
"""

THEME = gr.themes.Base(
    primary_hue="emerald",
    neutral_hue="stone",
    radius_size="lg",
    font=["system-ui", "-apple-system", "Segoe UI", "sans-serif"],
).set(  # darker than the defaults, for readable contrast in light mode
    body_text_color_subdued="*neutral_600",
    body_text_color_subdued_dark="*neutral_400",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700",
    button_primary_background_fill_hover_dark="*primary_600",
)

ANALYZE_LABEL = "Find my forehands"
SERVER_SPEED = 2  # seconds of computing per second of video on our server (R16)
ALL_PROS = "All pros"
EXAMPLE_LABEL = "See an example first"
EXAMPLE_NOTE = '<p class="example"><b>Example{who}</b> · not your video</p>'
OWN_VIDEO_LABELS = {  # what the visitor's own video is doing while they look at the example
    "running": "Your video is not ready yet · see progress",
    "ready": "Your video is ready · check my forehands",
    "failed": "Your video could not be analyzed · see why",
}
BUSY = "You have reached today's limit of analyses. Please come back tomorrow, or see the example."
SCALE_ENDS = {"height": ("lower", "higher"), "lateral": ("closer to body", "farther")}
SCALE_NAMES = {"height": "Contact height", "lateral": "Distance from body"}


# Runs in the browser on the title of the review step: a click on the bar of forehands opens the
# nearest one, so that small dots can be hit with a finger.
PICK_DOT = """
element.addEventListener("click", (event) => {
  const line = event.target.closest(".timeline");
  if (!line) return;
  const away = [...line.querySelectorAll("i")].map((dot) => {
    const box = dot.getBoundingClientRect();
    return Math.abs(box.left + box.width / 2 - event.clientX);
  });
  trigger("select", { index: away.indexOf(Math.min(...away)) });
});
"""

# Runs in the browser while the visitor drags the bar: show the chosen part, the same text as in
# ``clip_text``, and that place in the video. The video jumps only when the bar rests: a jump for
# every step of the way made a large video stall.
DRAG_CLIP = """
(start) => {
  const clock = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
  clearTimeout(window.clipJump);
  window.clipJump = setTimeout(() => {
    const video = document.querySelector("#video video");
    if (video) video.currentTime = start;
  }, 250);
  const text = document.querySelector("#clip-text .clip");
  const share = document.querySelector("#clip-text style");
  if (!text || !share) return "";
  text.querySelector("b").textContent = clock(start) + " – " + clock(start + CLIP_S);
  return share.outerHTML + text.outerHTML;
}
""".replace("CLIP_S", f"{CLIP_S:.0f}")


# Runs in the browser all the time. One analysis runs at a time; Gradio tells the waiting visitor
# only "queue: 2/3". The first number is also how many are ahead (those waiting plus the one
# running). It appears for a moment even without a line, so it must last for a second before our
# text shows.
WATCH_LINE = """
() => {
  let seen = 0;
  setInterval(() => {
    const status = document.querySelector("#status"), line = document.querySelector("#line .line");
    const place = status && status.textContent.match(/queue: (\\d+)/);
    seen = place ? seen + 1 : 0;
    const waiting = seen > 2;
    document.body.classList.toggle("in-line", waiting);
    if (!line) return;
    const people = place && (place[1] === "1" ? "1 person is" : place[1] + " people are");
    const text = waiting ? people + " ahead of you. Each video takes up to about MINUTES " +
      "minutes. Yours starts by itself, please keep this page open." : "";
    if (line.textContent !== text) line.textContent = text;
  }, 400);
}
""".replace("MINUTES", f"{CLIP_S * SERVER_SPEED / 60:.0f}")


@lru_cache(maxsize=1)
def models() -> tuple[TwoStagePose, BallDetector]:
    """The pose and ball models, loaded once: CoreML on a Mac, CPU elsewhere."""
    device = "mps" if platform.system() == "Darwin" else "cpu"
    return TwoStagePose(device, DETECT_EVERY), BallDetector(device=device)


class PublicLimits:
    """What one visitor, and everybody together, may use per day on the public page."""

    def __init__(self) -> None:
        self.analyses = DailyLimit(per_visitor=10, total=200)
        self.notes = DailyLimit(per_visitor=30, total=500)  # about $0.05 (D18)


def visitor(request: gr.Request) -> str:
    """The visitor's address. Behind the proxy of the host it is in a header.

    The proxy adds the real address at the end; anything before it was sent by the visitor and can
    be made up (checked on the server).
    """
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return forwarded or (request.client.host if request.client else "")


def stage_name(done: float) -> str:
    """What the analysis is doing, shown with the progress."""
    return "Following your body" if done < POSE_SHARE else "Finding the hits"


def find_forehands(video: str | None, start_s: float, progress: gr.Progress) -> Session:
    """``analyze`` with a progress bar; every problem becomes a VideoError for the user."""
    if not video:
        raise VideoError("Choose a video first.")
    progress(0, desc="Loading the models")
    try:
        session = analyze(
            Path(video),
            *models(),
            lambda x: progress(x, desc=stage_name(x)),
            start_s,
        )
    except VideoError:
        raise
    except Exception as error:
        logging.exception("analysis failed")
        raise VideoError("Something went wrong with this video. Please try another one.") from error
    if not session.shots:
        raise VideoError(
            "No forehand was found. Film from behind, with your whole body in the picture "
            "and the sound on."
        )
    return session


def to_display(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def shot_image(session: Session, shot: Shot) -> np.ndarray:
    """The contact frame cropped around the player, with the marked ball circled."""
    image = shot.image
    body = session.body(shot)
    if shot.ball:
        image = draw_ball_ring(image, np.array(shot.ball), body.torso)
    return to_display(image, view_box(body, image.shape[1], image.shape[0]))


def result_image(session: Session, shot: Shot, reference: Reference) -> np.ndarray:
    image, body = shot.image, session.body(shot)
    hip = (float(body.hip[0]), float(body.hip[1]))
    bands = [] if session.at_an_angle(shot) else [(10, 90), (25, 75)]
    zones = [pro_zone_px(hip, body.torso, reference.summary, lo, hi) for lo, hi in bands]
    drawn = draw_pro_zones(image, zones, body.hip, np.array(shot.ball), body.torso)
    return to_display(drawn, view_box(body, image.shape[1], image.shape[0]))


def scales_html(assessment: Assessment, reference: Reference, subject: str | None = None) -> str:
    """One percentile scale per axis: pros' middle half in blue, the user in orange.

    ``subject`` is the pro of the example, None for the user.
    """
    your = f"{escape(subject)}'s" if subject else "your"
    whose = f"{escape(reference.player)}'s" if reference.player else "pro"
    rows = []
    for axis in ("height", "lateral"):
        if axis not in assessment.results:
            continue
        rank = round(assessment.results[axis].rank)
        words = {"height": "lower", "lateral": "closer"}[axis]
        left, right = SCALE_ENDS[axis]
        rows.append(
            f'<div><div class="scale-head"><span><b>{SCALE_NAMES[axis]}</b></span>'
            f"<span>{rank}% of {whose} contacts are {words}</span></div>"
            f'<div class="track"><div class="middle"></div>'
            f'<div class="mark" style="left:{min(max(rank, 2), 98)}%"></div></div>'
            f'<div class="ends"><span>{left}</span><span>{whose} middle half</span>'
            f"<span>{right}</span></div></div>"
        )
    pros = len(set(reference.players))
    count = assessment.count
    angled = count - (count if assessment.lateral_count is None else assessment.lateral_count)
    high = (
        f'<p class="high"><b>Above the waist:</b> {assessment.above_waist} of {your} {count} '
        f"forehand{'s' if count != 1 else ''}, {reference.share_above_waist():.0f}% of "
        f"{whose} contacts. Some balls have to be hit high; what counts is how often.</p>"
    )
    note = f"Based on {count} of {your} forehands, "
    if reference.player:
        note += f"compared with {len(reference.players)} practice forehands of {reference.player}."
    else:
        note += f"compared with {len(reference.players)} forehands of {pros} pros."
    if angled:
        were = "was" if angled == 1 else "were"
        note += (
            f" {angled} of {your} forehands {were} too far to the side of the picture: the camera "
            "angle distorts the distance from the body there, so only the height counts."
        )
    note += (
        " Filmed from behind, we see the height and the distance to the side, not how far in front "
        "of the body the ball is met."
    )
    if assessment.preliminary:
        note += " With so few forehands, treat this as a first impression."
    return f'<div class="scales">{"".join(rows)}</div>{high}<p class="note">{note}</p>'


def clock(seconds: float) -> str:
    """Time in the video as players show it, e.g. 1:05."""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def needs_clip(length: float | None) -> bool:
    """Must the visitor choose a part? Too long videos are refused by the analysis."""
    return length is not None and CLIP_S + 1 < length <= MAX_DURATION_S


def clip_text(length: float) -> str:
    """The text under the bar, and how much of the bar the chosen part covers."""
    return (
        f'<style>#clip {{ --clip-share: {100 * CLIP_S / length:.1f}% }}</style><p class="clip">'
        f"Analyze <b>{clock(0)} – {clock(CLIP_S)}</b> of {clock(length)}. <span>Drag the bar to "
        "the two minutes with the most forehands.</span></p>"
    )


def progress_html(session: Session, index: int) -> str:
    """Where this forehand is in the video, and how many are done.

    The bar is the whole video; every forehand is a dot at its time. A click opens the nearest one
    (``PICK_DOT``).
    """
    duration = float(session.times[-1])
    dots = []
    for i, shot in enumerate(session.shots):
        state = {True: "confirmed", False: "skipped", None: "open"}[shot.counted]
        current = " current" if i == index else ""
        left = 100 * float(session.times[shot.frame]) / duration
        name = f"Forehand {i + 1}, {clock(float(session.times[shot.frame]))}, {state}"
        dots.append(f'<i class="{state}{current}" style="left:{left:.1f}%" title="{name}"></i>')
    counted = [shot.counted for shot in session.shots]
    now = clock(float(session.times[session.shots[index].frame]))
    return (
        f'<div class="timeline" aria-hidden="true">{"".join(dots)}</div>'
        f'<div class="position"><span><b>{now}</b> of {clock(round(duration))}</span>'
        f"<span>{counted.count(True)} confirmed · {counted.count(False)} skipped · "
        f"{counted.count(None)} left</span></div>"
    )


def review_view(session: Session, index: int) -> list:
    """Updates of the review step: title, image, and the three buttons that change."""
    shot = session.shots[index]
    total = len(session.shots)
    confirmed = len(session.points())
    all_seen = all(s.counted is not None for s in session.shots)
    if shot.counted:
        hint = "Confirmed. Click the ball to change it."
    elif shot.counted is False:
        hint = "Skipped: this one does not count."
    elif shot.ball and session.at_an_angle(shot):
        hint = "Is the ring on the ball? This is far to the side, so only the height counts."
    elif shot.ball:
        hint = (
            "Is the ring on the ball, and the ball on the strings? Click the ball to move the ring."
        )
    else:
        hint = "No ball found here. Try a nearby frame, click the ball, or skip this one."
    title = (
        f'<div class="step"><h2>Forehand {index + 1} of {total}</h2>'
        f"{progress_html(session, index)}<p>{hint}</p></div>"
    )
    return [
        title,
        shot_image(session, shot),
        gr.update(interactive=index > 0),
        gr.update(
            value="Next" if shot.counted else "Confirm",
            variant="secondary" if all_seen else "primary",
            interactive=shot.ball is not None,
        ),
        gr.update(
            value=f"See result ({confirmed} confirmed)",
            variant="primary" if all_seen else "secondary",
            interactive=confirmed > 0,
        ),
    ]


def around_view(showing: str, own_status: str) -> list:
    """Updates of what depends on whose video is shown: example note, own-video button, two labels.

    ``showing`` is "upload", "example" or "own"; ``own_status`` is "" (no video yet) or a key of
    OWN_VIDEO_LABELS. The analysis never takes the visitor away from the example; the button at
    the top of the page leads back to their own video.
    """
    is_example = showing == "example"
    elsewhere = is_example or (showing == "upload" and own_status == "ready")
    return [
        gr.update(visible=is_example),
        gr.update(
            visible=elsewhere and own_status != "",
            value=OWN_VIDEO_LABELS.get(own_status, ""),
            variant="primary" if own_status == "ready" else "secondary",
        ),
        gr.update(value="See the single forehands" if is_example else "Back to my forehands"),
        gr.update(value="Back to the start" if is_example else "Try another video"),
    ]


def build_app(
    ref_dir: Path, example_file: Path | None = None, limits: PublicLimits | None = None
) -> gr.Blocks:
    """The page. ``ref_dir`` holds the pro reference written by build_reference.py.

    ``example_file`` is written by build_example.py; without it there is no example button.
    ``limits`` is for the public page; None on our own computer.
    """
    reference = Reference.load(ref_dir)
    example = Session.load(example_file) if example_file and example_file.exists() else None
    example_player = example.player if example else None
    pros = [ALL_PROS, *reference.choices()]

    def around_updates(showing: str, own_status: str) -> list:
        """``around_view`` and the pros to compare with: a pro is not compared with himself."""
        offered = [p for p in pros if showing != "example" or p != example_player]
        return [*around_view(showing, own_status), gr.update(choices=offered, value=ALL_PROS)]

    def on_video(video: str | None):
        """Offer the choice of a part if the new video is long."""
        length = duration(Path(video)) if video else None
        if not needs_clip(length):
            return [gr.update(visible=False), 0, ""]
        slider = gr.update(maximum=round(length - CLIP_S), value=0)
        return [gr.update(visible=True), slider, clip_text(length)]

    def on_start(video: str | None, start_s: float):
        """Show a still picture instead of the video while the analysis runs.

        A user saw the video flicker during the analysis (HDR iPhone video, busy GPU).
        """
        busy = [
            "running",
            gr.update(interactive=False),
            gr.update(interactive=False, value="Please wait…"),
            "",
        ]
        picture = first_frame(Path(video), start_s=start_s) if video else None
        if picture is None:
            return [*busy, gr.skip(), gr.skip()]
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
        return [*busy, gr.update(visible=False), gr.update(visible=True, value=picture)]

    def on_analyze(
        video: str | None,
        start_s: float,
        request: gr.Request,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ):
        """Keep the forehands for ``on_analyzed``, or say on the upload step what is wrong.

        Problems are returned, not raised, so that the visitor sees our message.
        """
        try:
            if video and limits and not limits.analyses.allow(visitor(request)):
                raise VideoError(BUSY)
            return ["ready", find_forehands(video, start_s, progress), FILMING]
        except VideoError as error:
            problem = f'<p class="problem" role="alert">{escape(str(error))}</p>'
            return ["failed" if video else "", None, problem + FILMING]

    def on_analyzed(showing: str, own_status: str, own: Session | None):
        """Bring the upload step back, and open the forehands unless the visitor is elsewhere."""
        ready = [
            gr.update(visible=True),
            gr.update(visible=False, value=None),
            gr.update(interactive=True),
            gr.update(interactive=True, value=ANALYZE_LABEL),
        ]
        if showing == "upload" and own_status == "ready":
            return [*ready, *open_own(own)]
        stay = [gr.skip()] * (3 + len(view) + len(steps))
        return [*ready, *stay, *around_view(showing, own_status), gr.skip()]

    def open_own(own: Session) -> list:
        around = around_updates("own", "ready")
        return ["own", own, 0, *review_view(own, 0), *show("review"), *around]

    def on_own_video(own_status: str, own: Session | None):
        """From the example to the own video: its forehands, or the progress or problem."""
        if own_status == "ready":
            return open_own(own)
        nothing = [gr.skip()] * len(view)
        around = around_updates("upload", own_status)
        return ["upload", None, 0, *nothing, *show("upload"), *around]

    def show(step: str) -> list:
        return [gr.update(visible=step == name) for name in ("upload", "review", "result")]

    def on_click(session: Session, index: int, event: gr.SelectData):
        shot = session.shots[index]
        height, width = shot.image.shape[:2]
        x0, y0, _, _ = view_box(session.body(shot), width, height)
        shot.move_ball(float(event.index[0] + x0), float(event.index[1] + y0))
        return [session, *review_view(session, index)]

    def on_step(session: Session, index: int, delta: int):
        session.shots[index].step(delta)
        return [session, *review_view(session, index)]

    def on_pick(session: Session, event: gr.EventData):
        index = min(max(int(event.index), 0), len(session.shots) - 1)
        return [index, *review_view(session, index)]

    def on_edit(session: Session, index: int):
        """From the result to the forehands. Drawn again: Gradio dropped the picture of the example,
        which had arrived while this step was hidden."""
        return [*review_view(session, index), *show("review")]

    def on_back(session: Session, index: int):
        index = max(index - 1, 0)
        return [index, *review_view(session, index)]

    def on_decide(session: Session, index: int, counted: bool):
        """Confirm or skip this forehand and go to the next one; stay on the last."""
        session.shots[index].counted = counted
        index = min(index + 1, len(session.shots) - 1)
        return [session, index, *review_view(session, index)]

    def on_example(own_status: str, request: gr.Request):
        """Straight to the result; the visitor can go back to the single forehands from there.

        One event, not two: a second trip to the server takes another second.
        """
        session = copy.deepcopy(example)
        last = len(session.shots) - 1
        opened = ["example", session, last, *review_view(session, last)]
        opened += around_updates("example", own_status)
        for update in on_result(session, ALL_PROS, request):
            yield [*opened, *update]
            opened = [gr.skip()] * len(opened)

    def on_restart(showing: str, own_status: str):
        """Back to the upload step; leaving the example keeps the visitor's own video."""
        around = around_updates("upload", own_status if showing == "example" else "")
        kept = [gr.skip()] * 3 if showing == "example" else [None, "", None]
        return [*kept, "upload", None, 0, *show("upload"), *around]

    def on_result(session: Session, compare_with: str, request: gr.Request):
        """Show the rule-based result at once, then the LLM note when it arrives.

        The note is written for the user and the comparison with all pros; for a single pro and
        for a pro as the example the rule sentence stays.
        """
        subject = session.player
        chosen = reference if compare_with == ALL_PROS else reference.of_player(compare_with)
        marked = session.points()
        assessment = assess([point for _, point in marked], chosen, subject)
        image = result_image(session, marked[assessment.typical][0], chosen)
        who = f"{escape(chosen.player)} meets" if chosen.player else "pros meet"
        legend_html = LEGEND.format(who=who, whose=f"{escape(subject)}'s" if subject else "your")
        if "lateral" not in assessment.results:
            legend_html = ""  # no pro boxes in the picture
        rest = [legend_html, scales_html(assessment, chosen, subject), *show("result")]
        yield [image, f'<p class="verdict">{escape(assessment.sentence)}</p>', *rest]
        wanted = subject is None and chosen is reference
        allowed = wanted and (not limits or limits.notes.allow(visitor(request)))
        note = coaching_note(assessment) if allowed else None
        if note:
            # only the text: the visitor may have moved on to another step in the meantime
            yield [gr.skip(), f'<p class="verdict">{escape(note)}</p>', *[gr.skip()] * len(rest)]

    with gr.Blocks(
        title="Contact Point", analytics_enabled=False, delete_cache=(1800, 3600)
    ) as app:
        session = gr.State(None)
        index = gr.State(0)
        showing = gr.State("upload")  # whose forehands ``session`` holds, see around_view
        own_status = gr.State("")
        own = gr.State(None)  # the visitor's own forehands, kept while they look at the example

        who = f": {escape(example_player)}" if example_player else ""
        example_note = gr.HTML(EXAMPLE_NOTE.format(who=who), visible=False)
        own_video = gr.Button(visible=False, size="lg")

        with gr.Column(visible=True) as upload:
            gr.HTML(INTRO)
            video = gr.Video(sources=["upload"], show_label=False, height=340, elem_id="video")
            still = gr.Image(
                visible=False, interactive=False, show_label=False, buttons=[], height=340
            )
            with gr.Column(visible=False) as clip_box:
                clip = gr.Slider(0, 1, 0, step=1, label="Start of the part", elem_id="clip")
                clip_info = gr.HTML(elem_id="clip-text")
            analyze_button = gr.Button(ANALYZE_LABEL, variant="primary", size="lg")
            example_button = gr.Button(EXAMPLE_LABEL, size="lg", visible=example is not None)
            gr.HTML('<p class="line" role="status"></p>', elem_id="line")
            status = gr.HTML(FILMING, elem_id="status")
            gr.HTML(PRIVACY)

        with gr.Column(visible=False) as review:
            title = gr.HTML(js_on_load=PICK_DOT)
            image = gr.Image(interactive=False, show_label=False, buttons=[], elem_id="shot")
            with gr.Row():
                earlier = gr.Button("‹ Earlier frame", min_width=120)
                later = gr.Button("Later frame ›", min_width=120)
            with gr.Row():
                back = gr.Button("Back", min_width=100)
                skip = gr.Button("Skip", min_width=100)
                confirm = gr.Button("Confirm", variant="primary", min_width=100)
            finish = gr.Button("See result", variant="primary", size="lg")

        with gr.Column(visible=False) as result:
            compare = gr.Radio(pros, value=ALL_PROS, label="Compare with")
            verdict = gr.HTML()
            result_picture = gr.Image(interactive=False, show_label=False, buttons=[])
            legend = gr.HTML()
            scales = gr.HTML()
            with gr.Row():
                edit = gr.Button("Back to my forehands")
                restart = gr.Button("Try another video")

        steps = [upload, review, result]
        view = [title, image, back, confirm, finish]
        around = [example_note, own_video, edit, restart, compare]
        app.load(None, js=WATCH_LINE)
        video.change(on_video, video, [clip_box, clip, clip_info], show_progress="hidden")
        clip.input(None, clip, clip_info, js=DRAG_CLIP, show_progress="hidden")
        analyze_button.click(  # the progress bar takes the place of the filming tips
            on_start,
            [video, clip],
            [own_status, clip, analyze_button, status, video, still],
            show_progress="hidden",
        ).then(
            on_analyze,
            [video, clip],
            [own_status, own, status],
            show_progress_on=status,
            concurrency_limit=1,
        ).then(
            on_analyzed,
            [showing, own_status, own],
            [video, still, clip, analyze_button, showing, session, index, *view, *steps, *around],
            show_progress="hidden",
        )
        own_video.click(
            on_own_video,
            [own_status, own],
            [showing, session, index, *view, *steps, *around],
            show_progress="hidden",
        ).then(  # Gradio drops a new value that comes with new choices while the step is hidden
            lambda: ALL_PROS, None, compare, show_progress="hidden"
        )
        image.select(on_click, [session, index], [session, *view], show_progress="hidden")
        for button, delta in ((earlier, -1), (later, 1)):
            button.click(
                lambda s, i, d=delta: on_step(s, i, d),
                [session, index],
                [session, *view],
                show_progress="hidden",
            )
        title.select(on_pick, session, [index, *view], show_progress="hidden")
        back.click(on_back, [session, index], [index, *view], show_progress="hidden")
        for button, counted in ((skip, False), (confirm, True)):
            button.click(
                lambda s, i, c=counted: on_decide(s, i, c),
                [session, index],
                [session, index, *view],
                show_progress="hidden",
            )
        shown = [result_picture, verdict, legend, scales, *steps]
        first = finish.click(on_result, [session, compare], shown)
        opened = example_button.click(
            on_example,
            own_status,
            [showing, session, index, *view, *around, *shown],
            show_progress_on=example_button,
        )
        compare.input(
            on_result, [session, compare], shown, show_progress="hidden", cancels=[first, opened]
        )
        edit.click(on_edit, [session, index], [*view, *steps], show_progress="hidden")
        restart.click(
            on_restart,
            [showing, own_status],
            [video, own_status, own, showing, session, index, *steps, *around],
        )
    return app
