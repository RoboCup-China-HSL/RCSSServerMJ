from typing import TYPE_CHECKING, Final

from rcsssmj.games.teams import PTeamSideMapping, TeamID, TeamSide

if TYPE_CHECKING:
    from rcsssmj.games.soccer.sim.soccer_agent import SoccerAgent
    from rcsssmj.games.soccer.sim.soccer_agent_info import SoccerAgentInfo


class SoccerTeam:
    """Team representation within a soccer game."""

    def __init__(
        self,
        team_id: TeamID,
        side_mapping: PTeamSideMapping,
        name: str | None = None,
        score: int = 0,
    ):
        """Construct a new soccer team representation.

        Parameter
        ---------
        team_id: TeamID
            The team id.

        side_mapping: PTeamSideMapping
            The team side mapping.

        name: str
            The name of the soccer team.

        score: int
            The initial score of the team.
        """

        self.team_id: Final[TeamID] = team_id
        """The team id."""

        self.side_mapping: Final[PTeamSideMapping] = side_mapping
        """The play side mapping."""

        self.name: str | None = name
        """The name of the soccer team."""

        self.goalkeeper: int = 1
        """The player number of the goalkeeper."""

        self.score: int = score
        """The score of the team."""

        self.penalty_shots: int = 0
        """The penalty shot counter."""

        self.single_shots: int = 0
        """Bit-field representing penalty shot success."""

        self.penalty_counter: int = 0
        """The incremental penalty counter."""

        self.player_infos: dict[int, SoccerAgentInfo] = {}
        """The collection of persistent soccer player information for the team."""

        self.players: dict[int, SoccerAgent] = {}
        """The collection of active soccer agents playing for the team."""

    @property
    def opposing_team_id(self) -> TeamID:
        """The opposing team id (the team id of the opponent)."""

        return TeamID.AWAY if self.team_id == TeamID.HOME else TeamID.HOME

    @property
    def side(self) -> TeamSide:
        """The team side."""

        return self.side_mapping.side(self.team_id)

    @property
    def opposing_side(self) -> TeamSide:
        """The opposing team side (the team side of the opponent)."""

        return self.side_mapping.side(self.opposing_team_id)
