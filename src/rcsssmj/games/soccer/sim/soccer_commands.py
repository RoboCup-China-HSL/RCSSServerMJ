import logging
from abc import ABC, abstractmethod
from typing import Final

from rcsssmj.games.soccer.sim.soccer_sim_interfaces import PSoccerSimCommandInterface
from rcsssmj.sim.commands import MonitorCommand
from rcsssmj.sim.sim_interfaces import PSimCommandInterface

logger = logging.getLogger(__name__)


class SoccerMonitorCommand(MonitorCommand, ABC):
    """Base class for soccer monitor commands."""

    def perform(self, ci: PSimCommandInterface) -> None:
        if isinstance(ci, PSoccerSimCommandInterface):
            self._perform(ci)
        else:
            logger.warning('Expected soccer simulation instance in soccer monitor command!')

    @abstractmethod
    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        """Perform this command.

        Parameter
        ---------
        sci: PSoccerSimCommandInterface
            The soccer simulation command interface.
        """


class KickOffCommand(SoccerMonitorCommand):
    """The kick-off command."""

    def __init__(self, side: str) -> None:
        """Construct a new kick-off command.

        Parameter
        ---------
        side: str
            The name of the team or the team side for which to grant a kick-off.
        """

        super().__init__()

        self.team: Final[str] = side
        """The name of the team or the team side for which to grant a kick-off."""

    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        sci.request_kick_off(self.team)
        # logger.info('[COMMAND] "kick-off" for team: %s', self.team)


class DropBallCommand(SoccerMonitorCommand):
    """The drop-ball command."""

    def __init__(self, pos: tuple[float, float] | None = None) -> None:
        """Construct a new drop-ball command.

        Parameter
        ---------
        pos: tuple[float, float] | None, default=None
            The position at which to drop the ball. If ``None``, the ball is dropped at it's current position.
        """

        super().__init__()

        self.pos: Final[tuple[float, float] | None] = pos
        """The position at which to drop the ball."""

    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        sci.request_drop_ball(self.pos)
        # logger.info('[COMMAND] "drop-ball @ %s"', self.pos)


class SetPlayModeCommand(SoccerMonitorCommand):
    """The set-play-mode command."""

    def __init__(self, play_mode: str) -> None:
        """Construct a new set-play-mode command.

        Parameter
        ---------
        play_mode: str
            The intended play mode.
        """

        super().__init__()

        self.play_mode: Final[str] = play_mode
        """The intended play mode."""

    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        # sci.request_play_mode(self.play_mode)
        logger.info('[COMMAND] "play-mode": %s', self.play_mode)


class PlaceBallCommand(SoccerMonitorCommand):
    """The place-ball command."""

    def __init__(self, pos: tuple[float, float, float], vel: tuple[float, float, float] | None = None) -> None:
        """Construct a new place-ball command.

        Parameter
        ---------
        pos: tuple[float, float, float]
            The position at which to place the ball.

        vel: tuple[float, float, float] | None, default=None
            The ball velocity.
        """

        super().__init__()

        self.pos: Final[tuple[float, float, float]] = pos
        """The position at which to place the ball."""

        self.vel: Final[tuple[float, float, float] | None] = vel
        """The ball velocity."""

    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        sci.request_place_ball(self.pos, self.vel)
        # logger.info('[COMMAND] "place-ball @ %s with %s velocity"', self.pos, self.vel)


class PlacePlayerCommand(SoccerMonitorCommand):
    """The command to place a player at a specified pose."""

    def __init__(
        self,
        player_id: int,
        team: str,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Construct a new place-player command.

        Parameter
        ---------
        player_id: int
            The unique id of the player in its team.

        team: str
            The name of the team the player plays in, the team side ("left" or "right") or the team identifier ("home" or "away").

        pos: tuple[float, float, float]
            The position at which to place the player.

        quat: tuple[float, float, float, float], default=None
            The 3D rotation quaternion of the root body part (typically the torso).
        """

        super().__init__()

        self.player_id: Final[int] = player_id
        """The unique id of the player in its team."""

        self.team: Final[str] = team
        """The name of the team the player plays in, the team side ("left" or "right") or the team identifier ("home" or "away")."""

        self.pos: Final[tuple[float, float, float]] = pos
        """The target position at which to place the player."""

        self.quat: Final[tuple[float, float, float, float] | None] = quat
        """The target orientation at which to place the player (if existing)."""

    def _perform(self, sci: PSoccerSimCommandInterface) -> None:
        sci.request_place_player(self.player_id, self.team, self.pos, self.quat)
        # logger.info('[COMMAND] "place player %d of team %s at %s"', self.player_id, self.team, self.pos)
