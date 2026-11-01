from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from rcsssmj.games.soccer.sim.soccer_game import PSoccerGame
from rcsssmj.games.soccer.soccer_states import Penalty
from rcsssmj.utils.timer import CommandTimer

if TYPE_CHECKING:
    from rcsssmj.games.teams import TeamSide
    from rcsssmj.sim.agent_id import AgentID


class RefereeContext:
    """Container for referee related information."""

    def __init__(self, game: PSoccerGame | None = None):
        """Construct a new referee context."""

        self._game: PSoccerGame = cast(PSoccerGame, game)
        """The soccer game."""

        self.play_timer: RefereeTimer | None = None
        """The game play timer (used for timing the general game duration)."""

        self.primary_timer: RefereeTimer | None = None
        """The primary referee timer (used for timing autostart, stopped, set, etc. phases)."""

        self.secondary_timer: RefereeTimer | None = None
        """The secondary referee timer (used for timing set play preparation and execution)."""

        self.secondary_trigger: PGameTrigger | None = None
        """The secondary game trigger (used for location or ball contact triggers in preparation for, during or after a set play)."""

        self.setup_ball_pos: tuple[float, float] | None = None
        """The placement position for the ball used during an active set-play."""

        self.penalty_timers: dict[AgentID, RefereeTimer] = {}
        """The collection of active penalty timers for individual players."""

        self.agent_na_touch_ball: AgentID | None = None
        """The ID of the agent not allowed to touch the ball a second time (if existing)."""

        self.team_na_score: TeamSide | None = None
        """The team side, which is not allowed to score a goal until another agent touches the ball again (if existing)."""

        self.team_na_own_score: TeamSide | None = None
        """The team side, which is not allowed to score an own goal until another agent touches the ball again (if existing)."""

    @property
    def game(self) -> PSoccerGame:
        """The soccer game."""

        return self._game

    def clear_temporary_penalties(self) -> None:
        """Clear timed penalties together with their state at a phase boundary."""

        for agent_id in self.penalty_timers:
            player = self.game.get_team_for_agent(agent_id).players.get(agent_id.player_no)
            if player is not None:
                player.penalty = Penalty.NONE
                player.penalty_slot = None
                player.penalty_position = None
        self.penalty_timers.clear()


class PRefereeCommand(Protocol):
    """Protocol for soccer referee commands."""

    def execute(self, ctx: RefereeContext) -> None:
        """Perform this command.

        Parameter
        ---------
        ctx: RefereeContext
            The referee context.
        """


class RefereeTimer(CommandTimer[PRefereeCommand]):
    """Timer class for time related triggers in a referee context."""


class PGameTrigger(Protocol):
    """Game related command trigger condition in a referee context."""

    def evaluate(self, ctx: RefereeContext) -> None:
        """Evaluate trigger condition."""
