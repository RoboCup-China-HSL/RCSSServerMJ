from __future__ import annotations

from enum import Enum
from typing import Protocol


class TeamSide(Enum):
    """Enum identifying team play sides."""

    LEFT = 'left'
    """The left play side."""

    RIGHT = 'right'
    """The right play side."""

    @staticmethod
    def from_id(side: str) -> TeamSide | None:
        """Return the team side for the given side name, or ``None`` in case of an invalid side name parameter.

        Parameter
        ---------
        side: str
            The side name.
        """

        if side.lower() == TeamSide.LEFT.value:
            return TeamSide.LEFT

        if side.lower() == TeamSide.RIGHT.value:
            return TeamSide.RIGHT

        return None

    @staticmethod
    def get_opposing_side(side: TeamSide) -> TeamSide:
        """Return the opposite team side.

        Parameter
        ---------
        side: TeamSide
            The team side.
        """

        return TeamSide.RIGHT if side == TeamSide.LEFT else TeamSide.LEFT


class TeamID(Enum):
    """Enum for identifying teams."""

    HOME = 0
    """The "home" team id."""

    AWAY = 1
    """The "away" team id."""

    @staticmethod
    def from_id(team_id: int) -> TeamID | None:
        """Return the team ID for the given team id, or ``None`` in case of an invalid team id parameter.

        Parameter
        ---------
        team_id: int
            The team id.
        """

        if team_id == TeamID.HOME.value:
            return TeamID.HOME

        if team_id == TeamID.AWAY.value:
            return TeamID.AWAY

        return None

    @staticmethod
    def get_opposing_team(team_id: TeamID) -> TeamID:
        """Return the opposite team ID.

        Parameter
        ---------
        team_id: TeamID
            The team ID.
        """

        return TeamID.AWAY if team_id == TeamID.HOME else TeamID.HOME


class PTeamSideMapping(Protocol):
    """Simple class providing a mapping from team ids to team sides and vice versa."""

    def side(self, team_id: TeamID) -> TeamSide:
        """Return the team side for the given team id."""

    def team(self, side: TeamSide) -> TeamID:
        """Return the team id for the given team side."""


class TeamSideMapping:
    """Simple class providing a mapping from team ids to team sides and vice versa."""

    def __init__(self, home_side: TeamSide):
        """Construct a new team-side mapping.

        Parameter
        ---------
        home_side: TeamSide
            The team side of the "home" team.
        """

        self._home_side: TeamSide = home_side
        """The side of the "home" team."""

        self._away_side: TeamSide = TeamSide.get_opposing_side(home_side)
        """The side of the "away" team."""

    def switch_sides(self) -> None:
        """Switch team sides."""

        temp_side = self._home_side
        self._home_side = self._away_side
        self._away_side = temp_side

    def side(self, team_id: TeamID) -> TeamSide:
        """Return the team side for the given team id."""

        return self._home_side if team_id == TeamID.HOME else self._away_side

    def team(self, side: TeamSide) -> TeamID:
        """Return the team id for the given team side."""

        return TeamID.HOME if self._home_side == side else TeamID.AWAY
