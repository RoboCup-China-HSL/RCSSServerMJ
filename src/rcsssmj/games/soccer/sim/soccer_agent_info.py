from typing import TYPE_CHECKING, Final

from rcsssmj.games.soccer.soccer_states import Penalty
from rcsssmj.sim.agent_id import AgentID

if TYPE_CHECKING:
    from rcsssmj.utils.timer import Timer


class SoccerAgentInfo:
    """Persistent player state information."""

    def __init__(self, agent_id: AgentID, team_name: str, model_name: str) -> None:
        """Construct a new player state.

        Parameter
        ---------
        agent_id: AgentID
            The unique identifier of the agent.

        team_name: str
            The name of the team the agent belongs to.

        model_name: str
            The name of the robot model associated with the agent.
        """

        self.agent_id: Final[AgentID] = agent_id
        """The unique id of the agent."""

        self.team_name: Final[str] = team_name
        """The name of the team the agent belongs to."""

        self.model_name: Final[str] = model_name
        """The name of the robot model associated with the agent."""

        self.penalty: Penalty = Penalty.NONE
        """The penalty assigned to the player."""

        self.penalty_timer: Timer | None = None
        """The penalty timer (used to time temporary penalties)."""

        self.cautions: int = 0
        """The number of cautions (yellow cards) of the player."""
