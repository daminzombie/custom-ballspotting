from enum import Enum
from typing import NamedTuple


class Action(str, Enum):
    PASS = "pass"
    PASS_RECEIVED = "pass_received"
    FREE_KICK = "free_kick"
    GOAL_KICK = "goal_kick"
    CORNER = "corner"
    THROW_IN = "throw_in"
    RECOVERY = "recovery"
    TACKLE = "tackle"
    INTERCEPTION = "interception"
    BALL_OUT_OF_PLAY_CLEAR = "ball_out_of_play_clear"
    BALL_OUT_OF_PLAY_DISTANT = "ball_out_of_play_distant"
    CLEARANCE = "clearance"
    TAKE_ON = "take_on"
    SUBSTITUTION = "substitution"
    BLOCK = "block"
    AERIAL_DUEL = "aerial_duel"
    SHOT = "shot"
    SAVE = "save"
    FOUL = "foul"
    GOAL = "goal"


class ActionConfig(NamedTuple):
    #: Inference / post-processing scale (not used for training CE; see
    #: :data:`TRAINING_CE_RELATIVE_WEIGHTS`).
    weight: float
    min_score: float
    tolerance_seconds: float


ACTION_CONFIGS: dict[Action, ActionConfig] = {
    Action.PASS: ActionConfig(1.0, 0.0, 1.0),
    Action.PASS_RECEIVED: ActionConfig(1.4, 0.0, 1.0),
    Action.FREE_KICK: ActionConfig(1.41, 0.0, 1.5),
    Action.GOAL_KICK: ActionConfig(1.42, 0.0, 1.5),
    Action.CORNER: ActionConfig(1.43, 0.0, 1.5),
    Action.THROW_IN: ActionConfig(1.44, 0.0, 1.5),
    Action.RECOVERY: ActionConfig(1.5, 0.0, 1.5),
    Action.TACKLE: ActionConfig(2.5, 0.1, 1.5),
    Action.INTERCEPTION: ActionConfig(2.8, 0.5, 2.0),
    Action.BALL_OUT_OF_PLAY_CLEAR: ActionConfig(2.9, 0.5, 2.0),
    Action.BALL_OUT_OF_PLAY_DISTANT: ActionConfig(2.9, 0.5, 2.0),
    Action.CLEARANCE: ActionConfig(3.1, 0.5, 2.0),
    Action.TAKE_ON: ActionConfig(3.2, 0.5, 2.0),
    Action.SUBSTITUTION: ActionConfig(4.2, 0.5, 2.0),
    Action.BLOCK: ActionConfig(4.2, 0.5, 2.0),
    Action.AERIAL_DUEL: ActionConfig(4.3, 0.5, 2.0),
    Action.SHOT: ActionConfig(4.7, 0.5, 2.0),
    Action.SAVE: ActionConfig(7.3, 0.5, 2.0),
    Action.FOUL: ActionConfig(7.7, 0.5, 2.5),
    Action.GOAL: ActionConfig(10.9, 0.5, 3.0),
}

# Cross-entropy only: relative importance among actions (most frequent ≈ 1.0).
# Final CE weight for each foreground class is ``ce_foreground_scale * value``;
# background stays 1.0. Independent of :attr:`ActionConfig.weight`.
TRAINING_CE_RELATIVE_WEIGHTS: dict[Action, float] = {
    Action.PASS: 1.0,
    Action.PASS_RECEIVED: 1.4,
    Action.FREE_KICK: 1.41,
    Action.GOAL_KICK: 1.42,
    Action.CORNER: 1.43,
    Action.THROW_IN: 1.44,
    Action.RECOVERY: 1.5,
    Action.TACKLE: 2.5,
    Action.INTERCEPTION: 2.8,
    Action.BALL_OUT_OF_PLAY_CLEAR: 2.9,
    Action.BALL_OUT_OF_PLAY_DISTANT: 2.9,
    Action.CLEARANCE: 3.1,
    Action.TAKE_ON: 3.2,
    Action.SUBSTITUTION: 4.2,
    Action.BLOCK: 4.2,
    Action.AERIAL_DUEL: 4.3,
    Action.SHOT: 4.7,
    Action.SAVE: 7.3,
    Action.FOUL: 7.7,
    Action.GOAL: 10.9,
}

if len(TRAINING_CE_RELATIVE_WEIGHTS) != len(Action):
    raise RuntimeError(
        "TRAINING_CE_RELATIVE_WEIGHTS must define exactly one entry per Action enum member"
    )

ACTION_CLASS_INDEX: dict[str, int] = {
    action.value: idx for idx, action in enumerate(Action)
}
NUM_ACTION_CLASSES: int = len(ACTION_CLASS_INDEX)

# Head layout: two backgrounds, then one logit per action. Backgrounds are
# training targets only; inference never emits them as spotted events.
BACKGROUND_IN_PLAY = 0
BACKGROUND_DEAD_BALL = 1
NUM_BACKGROUND_CLASSES = 2
NUM_HEAD_CLASSES = NUM_BACKGROUND_CLASSES + NUM_ACTION_CLASSES
BACKGROUND_CLASS_NAMES: tuple[str, ...] = (
    "in_play_background",
    "dead_ball_background",
)

# A stoppage starts at these events. Foul is included because free_kick is the
# restart that ends it. Save, and a hand interception or recovery, are not
# here: those stop play only when a goal kick follows them.
DEAD_BALL_START_ACTIONS: frozenset[Action] = frozenset(
    {
        Action.BALL_OUT_OF_PLAY_CLEAR,
        Action.BALL_OUT_OF_PLAY_DISTANT,
        Action.GOAL,
        Action.FOUL,
    }
)
PLAY_RESUME_ACTIONS: frozenset[Action] = frozenset(
    {
        Action.GOAL_KICK,
        Action.FREE_KICK,
        Action.THROW_IN,
        Action.CORNER,
    }
)


def action_to_index(action: Action | str) -> int:
    """Return the action-head class index (backgrounds occupy 0 and 1)."""
    return ACTION_CLASS_INDEX[Action(action).value] + NUM_BACKGROUND_CLASSES


def index_to_action(index: int) -> Action | None:
    """Decode an action-head class index, or None for either background."""
    action_index = index - NUM_BACKGROUND_CLASSES
    if action_index < 0 or action_index >= NUM_ACTION_CLASSES:
        return None
    return list(Action)[action_index]


def _next_labeled_event(annotations: list, index: int):
    """Next annotation that is not a substitution. Substitution does not change play state."""
    for follow in annotations[index + 1 :]:
        if follow.label != Action.SUBSTITUTION:
            return follow
    return None


def _body_part(ann) -> str:
    part = getattr(ann, "body_part", None)
    if not isinstance(part, str):
        return ""
    return part.strip().lower()


def _keeper_claim_stops_play(ann, follow) -> bool:
    """A keeper claim stops play only when the next event is a goal kick.

    Save is always a claim. Interception and recovery count only when the
    recorded body part is the hand.
    """
    if follow is None or follow.label != Action.GOAL_KICK:
        return False
    if ann.label == Action.SAVE:
        return True
    return ann.label in {Action.INTERCEPTION, Action.RECOVERY} and _body_part(ann) == "hand"


def dead_ball_frame_intervals(
    annotations: list,
    fps: float,
) -> tuple[tuple[int, int], ...]:
    """Frame spans where the ball is dead, derived from existing event labels.

    A stop (ball out, goal, foul) opens a dead span on the next frame. The span
    runs through the end of the video when no restart is present. A set-piece
    restart closes it, and so does a later live action, so an unlabelled
    kick-off after a goal does not mark the rest of the video dead.

    A video that begins on a restart, with the stop cut off, is dead from frame
    0 until that restart. A save, or an interception or recovery played with
    the hand, opens a stoppage only when the next event is a goal kick.
    Substitution never starts or ends one.
    """
    if not fps or fps != fps or fps <= 0 or fps == float("inf"):
        fps = 25.0
    ordered = sorted(annotations, key=lambda ann: (ann.frame_nr(fps), ann.position))
    intervals: list[tuple[int, int]] = []
    dead_from: int | None = None
    seen_live = False
    for index, ann in enumerate(ordered):
        frame = ann.frame_nr(fps)
        if ann.label == Action.SUBSTITUTION:
            continue
        if ann.label == Action.SAVE or (
            ann.label in {Action.INTERCEPTION, Action.RECOVERY} and _body_part(ann) == "hand"
        ):
            follow = _next_labeled_event(ordered, index)
            if _keeper_claim_stops_play(ann, follow) and dead_from is None:
                dead_from = frame + 1
            if ann.label == Action.SAVE or _keeper_claim_stops_play(ann, follow):
                continue
        if ann.label in DEAD_BALL_START_ACTIONS:
            if dead_from is None:
                dead_from = frame + 1
            continue
        if ann.label in PLAY_RESUME_ACTIONS:
            if dead_from is None and not seen_live:
                dead_from = 0
            if dead_from is not None:
                end = frame - 1
                if end >= dead_from:
                    intervals.append((dead_from, end))
                dead_from = None
            seen_live = True
            continue
        if dead_from is not None:
            end = frame - 1
            if end >= dead_from:
                intervals.append((dead_from, end))
            dead_from = None
        seen_live = True
    if dead_from is not None:
        intervals.append((dead_from, 2**31 - 1))
    return tuple(intervals)


def foreground_column_for_action(action: Action | str) -> int:
    """Column index in mAP / dense score grids without background (0 .. N-1)."""
    return ACTION_CLASS_INDEX[Action(action).value]
