from typing import Protocol, runtime_checkable

from rcsssmj.games.game import PGame
from rcsssmj.games.soccer.sim.soccer_ball import SoccerBall
from rcsssmj.games.soccer.sim.soccer_state import SoccerState
from rcsssmj.games.soccer.sim.soccer_team import SoccerTeam
from rcsssmj.games.soccer.soccer_fields import SoccerField
from rcsssmj.games.soccer.soccer_rules import SoccerRules
from rcsssmj.games.teams import PTeamSideMapping, TeamID, TeamSide
from rcsssmj.sim.agent_id import AgentID


@runtime_checkable
class PSoccerGame(PGame, Protocol):
    """Protocol for a soccer game."""

    @property
    def field(self) -> SoccerField:
        """The soccer field specification of the game."""

    @property
    def rules(self) -> SoccerRules:
        """The soccer game rule book."""

    @property
    def state(self) -> SoccerState:
        """The current soccer game state."""

    @property
    def ball(self) -> SoccerBall:
        """The soccer ball object representation."""

    @property
    def home_team(self) -> SoccerTeam:
        """The "home" team."""

    @property
    def away_team(self) -> SoccerTeam:
        """The "away" team."""

    @property
    def left_team(self) -> SoccerTeam:
        """The team currently playing on the left side."""

    @property
    def right_team(self) -> SoccerTeam:
        """The team currently playing on the right side."""

    @property
    def side_mapping(self) -> PTeamSideMapping:
        """The team side mapping."""

    def get_team_for_agent(self, agent_id: AgentID) -> SoccerTeam:
        """Return the team corresponding to the given agent id.

        Parameter
        ---------
        agent_id: AgentID
            The agent id.
        """

    def get_team_for_id(self, team_id: TeamID) -> SoccerTeam:
        """Return the team corresponding to the given team id.

        Parameter
        ---------
        team_id: TeamID
            The team id.
        """

    def get_team_for_side(self, side: TeamSide) -> SoccerTeam:
        """Return the team corresponding to the given team side.

        Parameter
        ---------
        side: TeamSide
            The team side.
        """

    def switch_sides(self, *, spawn: bool = True) -> None:
        """Switch the team sides.

        Parameter
        ---------
        spawn: bool, default=True
            If ``True`` all players will be re-spawned in their new own half, if ``False`` player positions are unchanged.
        """
