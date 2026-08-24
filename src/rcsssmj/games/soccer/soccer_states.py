from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class GamePhase(Enum):
    """Enum specifying available soccer game phases."""

    FIRST_HALF = 'first_half'
    """The first half of a regular soccer match."""

    SECOND_HALF = 'second_half'
    """The second half of a regular soccer match."""

    FIRST_EXTRA_HALF = 'first_extra_half'
    """The first half of extra time of a soccer match."""

    SECOND_EXTRA_HALF = 'second_extra_half'
    """The second half of extra time of a soccer match."""

    PENALTY_SHOOTOUT = 'penalty_shootout'
    """Penalty shootouts."""

    @staticmethod
    def from_value(phase_name: int) -> GamePhase:
        """Fetch the enum entry corresponding to the given game phase name."""

        for v in GamePhase:
            if v.value == phase_name:
                return v

        logger.warning('Unknown game phase: %i!', phase_name)

        return GamePhase.FIRST_HALF

    @staticmethod
    def from_index(phase_idx: int) -> GamePhase:
        """Fetch the enum entry corresponding to the given game phase index."""

        for i, v in enumerate(GamePhase):
            if i == phase_idx:
                return v

        logger.warning('Unknown game phase index: %i!', phase_idx)

        return GamePhase.FIRST_HALF


class GameState(Enum):
    """Enum specifying available game states."""

    INITIAL = 'initial'
    """The initial game state signaling the begin of a game phase."""

    READY = 'ready'
    """The ready game state in which players are expected to prepare for the current set play."""

    SET = 'set'
    """The set game state in which the game is prepared for the current set play."""

    PLAYING = 'playing'
    """The playing game state signals active game play."""

    FINISHED = 'finished'
    """The finished game state signaling the end of a game phase."""

    # TIMEOUT = 'timeout'
    # """Timeout state."""


class SetPlay(Enum):
    """Enum specifying available set plays."""

    NONE = 'none'
    """The none set play, signaling normal game play."""

    KICK_OFF = 'kick_off'
    """A kick-off is in progress."""

    DIRECT_FREE_KICK = 'direct_free_kick'
    """A direct free kick is in progress."""

    INDIRECT_FREE_KICK = 'indirect_free_kick'
    """An indirect free kick is in progress."""

    PENALTY_KICK = 'penalty_kick'
    """A penalty kick is in progress."""

    THROW_IN = 'throw_in'
    """A throw-in is in progress."""

    GOAL_KICK = 'goal_kick'
    """A goal kick is in progress."""

    CORNER_KICK = 'corner_kick'
    """A corner kick is in progress."""


class Penalty(Enum):
    """Enum specifying possible player penalties."""

    NONE = 'none'
    """The player is not penalized."""

    ILLEGAL_POSITIONING = 'illegal_positioning'
    """The player has moved to an illegal position."""

    MOTION_IN_SET = 'motion_in_set'
    """The player has moved during the Set state."""

    MOTION_IN_STOP = 'motion_in_stop'
    """The player has moved while the game was stopped."""

    LOCAL_GAME_STUCK = 'local_game_stuck'
    """The player has caused a local game stuck."""

    INCAPABLE_ROBOT = 'incapable_robot'
    """The player has fallen or become inactive for too long."""

    # PICK_UP = 'pick_up'
    # """The player has been picked up by the team captain."""

    BALL_HOLDING = 'ball_holding'
    """The player has committed a ball holding offense."""

    LEAVING_THE_FIELD = 'leaving_the_field'
    """The player has tried to leave the field."""

    PLAYING_WITH_ARMS_HANDS = 'playing_with_arms_hands'
    """The player has illegally played the ball with its arms or hands."""

    PUSHING = 'pushing'
    """The player has committed a pushing offense."""

    CAUTIONED = 'cautioned'
    """The player has committed a cautionable offense."""

    SENT_OFF = 'sent_off'
    """The player has been sent off (doesn't matter for what)."""

    SUBSTITUTE = 'substitute'
    """The player is currently a substitute."""
