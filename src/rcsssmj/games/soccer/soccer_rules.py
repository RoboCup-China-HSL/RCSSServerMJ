from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from rcsssmj.games.soccer.soccer_fields import SoccerFieldVersions
from rcsssmj.games.soccer.soccer_states import GamePhase, Penalty, SetPlay

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


class SoccerRuleBooks(Enum):
    """Enum specifying available soccer rule books."""

    UNKNOWN = 'unknown'
    """Unknown rule book (only used to indicate an error)."""

    FIFA = 'fifa'
    """Official FIFA rule book."""

    SSIM = 'ssim'
    """Latest version of the RoboCup Soccer Simulation League competition rule book."""

    SSIM_26 = 'ssim26'
    """2026 version of the RoboCup Soccer Simulation League competition rule book."""

    HSL_SF_2026 = 'sf_26'
    """The RoboCup HSL Small Foundation competition rule book used in 2026."""

    HSL_SA_2026 = 'sa_26'
    """The RoboCup HSL Small Advanced competition rule book used in 2026."""

    HSL_MF_2026 = 'mf_26'
    """The RoboCup HSL Middle Foundation competition rule book used in 2026."""

    HSL_MA_2026 = 'ma_26'
    """The RoboCup HSL Middle Advanced competition rule book used in 2026."""

    HSL_LF_2026 = 'lf_26'
    """The RoboCup HSL Large Foundation competition rule book used in 2026."""

    HSL_LA_2026 = 'la_26'
    """The RoboCup HSL Large Advanced competition rule book used in 2026."""

    @staticmethod
    def from_value(name: str) -> SoccerRuleBooks:
        """Fetch the enum entry corresponding to the given rule book name."""

        for v in SoccerRuleBooks:
            if v.value == name:
                return v

        logger.warning('Unknown rule book: %s!', name)

        return SoccerRuleBooks.UNKNOWN


class TeamDivision(Enum):
    """Enum specifying available HSL team divisions."""

    SMALL = 'small'
    """The HSL small division."""

    MIDDLE = 'middle'
    """The HSL middle division."""

    LARGE = 'large'
    """The HSL large division."""


class TeamConfiguration(Enum):
    """Enum specifying available HSL team configurations."""

    FOUNDATION = 'foundation'
    """The HSL foundation player configuration."""

    ADVANCED = 'advanced'
    """The HSL advanced player configuration."""


def create_soccer_rule_book(name: str) -> SoccerRules:
    """Create the soccer rule book for the given name."""

    name_id = SoccerRuleBooks.from_value(name)

    if name_id in (SoccerRuleBooks.SSIM_26, SoccerRuleBooks.SSIM):
        return SSim2026Rules()

    # 2026
    if name_id == SoccerRuleBooks.HSL_SF_2026:
        return HSL2026Rules(TeamDivision.SMALL, TeamConfiguration.FOUNDATION)
    if name_id == SoccerRuleBooks.HSL_SA_2026:
        return HSL2026Rules(TeamDivision.SMALL, TeamConfiguration.ADVANCED)
    if name_id == SoccerRuleBooks.HSL_MF_2026:
        return HSL2026Rules(TeamDivision.MIDDLE, TeamConfiguration.FOUNDATION)
    if name_id == SoccerRuleBooks.HSL_MA_2026:
        return HSL2026Rules(TeamDivision.MIDDLE, TeamConfiguration.ADVANCED)
    if name_id == SoccerRuleBooks.HSL_LF_2026:
        return HSL2026Rules(TeamDivision.LARGE, TeamConfiguration.FOUNDATION)
    if name_id == SoccerRuleBooks.HSL_LA_2026:
        return HSL2026Rules(TeamDivision.LARGE, TeamConfiguration.ADVANCED)

    # cases: FIFA and UNKNOWN
    return FIFASoccerRules()


@dataclass(frozen=True)
class SetPlayParams:
    """Set-play parameter."""

    ready_duration: float = 0
    """The duration of the ready phase."""

    setup_duration: float = 0
    """The duration of the stop / set phase."""

    duration: float = 0
    """The time to execute the set play."""

    direct: bool = True
    """Flag if the set-play is direct (the team executing the set-play is allowed to score without a second ball contact)."""


@dataclass(frozen=True)
class PenaltyParams:
    """Penalty parameter."""

    duration: float = 0
    """The base duration of the penalty."""

    incremental: bool = False
    """Flag if the penalty is incremental, increasing its duration with each previous incremental penalty of a team."""

    inplace: bool = False
    """Flag if the penalty is a in-place penalty or a standard removal penalty."""


@dataclass(frozen=True)
class SoccerRules:
    """Rule book for soccer games.

    Note: Use default values from official FIFA rule book if there exists an equivalent rule. In all other cases try to choose sensible values which work in conjunction with the official FIFA rule book.
    """

    ball_size: int = 5  # standard ball size for adult soccer is 5
    """The size (category) of the ball."""

    max_team_size: int = 11  # officially 11 vs. 11 players
    """The maximum number of players per team."""

    max_player_no: int = 99  # not sure if this is an official restriction... but limiting it to two digits max is likely to simplify rendering, etc.
    """The maximum player number a player can choose."""

    half_time: int = 45 * 60  # officially 45min per half
    """The duration (in seconds) of a game half."""

    extra_half_time: int = 15 * 60  # officially 15min per extra half
    """The duration (in seconds) of an extra half."""

    penalty_shooting_time: int = 60  # unofficial - 60 seconds per penalty kick
    """The duration (in seconds) of a penalty kick / shooting."""

    # fmt: off
    penalties: Mapping[Penalty, PenaltyParams] = field(
        default_factory=lambda: {
            Penalty.NONE:                       PenaltyParams(duration=0,  incremental=False, inplace=False),
            Penalty.ILLEGAL_POSITIONING:        PenaltyParams(duration=45, incremental=False, inplace=False),
            Penalty.MOTION_IN_SET:              PenaltyParams(duration=15, incremental=False, inplace=True),
            Penalty.MOTION_IN_STOP:             PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.LOCAL_GAME_STUCK:           PenaltyParams(duration=45, incremental=False, inplace=False),
            Penalty.INCAPABLE_ROBOT:            PenaltyParams(duration=45, incremental=False, inplace=False),
            # Penalty.PICK_UP:                    PenaltyParams(duration=45, incremental=False, inplace=False),
            Penalty.BALL_HOLDING:               PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.LEAVING_THE_FIELD:          PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.PLAYING_WITH_ARMS_HANDS:    PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.PUSHING:                    PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.CAUTIONED:                  PenaltyParams(duration=45, incremental=True , inplace=False),
            Penalty.SENT_OFF:                   PenaltyParams(duration=0,  incremental=False, inplace=False),
            Penalty.SUBSTITUTE:                 PenaltyParams(duration=0,  incremental=False, inplace=False),
        }
    )
    """The penalties parameter map."""
    # fmt: on

    penalty_duration_increment: float = 10
    """The additional penalty duration for each previous incremental penalty of a team."""

    # fmt: off
    set_plays: Mapping[SetPlay, SetPlayParams] = field(
        default_factory=lambda: {
            SetPlay.NONE:               SetPlayParams(),
            SetPlay.KICK_OFF:           SetPlayParams(ready_duration=45, setup_duration=5, duration=10, direct=False),  # DT-Rule / Touch outside center circle
            SetPlay.DIRECT_FREE_KICK:   SetPlayParams(ready_duration=0,  setup_duration=5, duration=45, direct=True ),
            SetPlay.INDIRECT_FREE_KICK: SetPlayParams(ready_duration=0,  setup_duration=5, duration=45, direct=False),
            SetPlay.PENALTY_KICK:       SetPlayParams(ready_duration=45, setup_duration=5, duration=60, direct=True ),  # DT-Rule
            SetPlay.THROW_IN:           SetPlayParams(ready_duration=0,  setup_duration=5, duration=45, direct=False),  # DT-Rule
            SetPlay.GOAL_KICK:          SetPlayParams(ready_duration=0,  setup_duration=5, duration=45, direct=True ),  # DT-Rule
            SetPlay.CORNER_KICK:        SetPlayParams(ready_duration=0,  setup_duration=5, duration=45, direct=True ),
        }
    )
    """The set-play parameter map."""
    # fmt: on

    min_players_for_double_touch: int = 3
    """The minimum number of players in a team to enforce the double touch rules after a set-play."""

    penalty_shots: int = 3
    """The number of regular penalty shots each team takes in a penalty shoot-out."""

    sudden_death_penalty_shots: int = 3
    """The number of sudden death penalty shots that each team can take before a coin is tossed."""

    default_field_version: SoccerFieldVersions = SoccerFieldVersions.FIFA  # official
    """The default field version to use with the rule book."""

    def get_start_time_for(self, phase: GamePhase) -> float:
        """Retrieve the start time for the given game phase.

        Parameter
        ---------
        phase: GamePhase
            The game phase for which to retrieve the start time.
        """

        if phase == GamePhase.SECOND_HALF:
            return self.half_time

        if phase == GamePhase.FIRST_EXTRA_HALF:
            return 2 * self.half_time

        if phase == GamePhase.SECOND_EXTRA_HALF:
            return 2 * self.half_time + self.extra_half_time

        return 0.0  # FIRST_HALF or PENALTY_SHOOTING

    def get_end_time_for(self, phase: GamePhase) -> float:
        """Retrieve the end time for the given game phase.

        Parameter
        ---------
        phase: GamePhase
            The game phase for which to retrieve the end time.
        """

        if phase == GamePhase.FIRST_HALF:
            return self.half_time

        if phase == GamePhase.SECOND_HALF:
            return 2 * self.half_time

        if phase == GamePhase.FIRST_EXTRA_HALF:
            return 2 * self.half_time + self.extra_half_time

        if phase == GamePhase.SECOND_EXTRA_HALF:
            return 2 * (self.half_time + self.extra_half_time)

        return self.penalty_shooting_time  # PENALTY_SHOOTING


@dataclass(frozen=True)
class FIFASoccerRules(SoccerRules):
    """Official FIFA soccer game rule book."""


@dataclass(frozen=True)
class SSim2026Rules(SoccerRules):
    """2026 version of the official RoboCup Soccer Simulation League rule book."""

    def __init__(self) -> None:
        """Construct a new RCSSim 2026 rule book."""

        super().__init__(
            max_team_size=7,
            half_time=5 * 60,
            extra_half_time=3 * 60,
            default_field_version=SoccerFieldVersions.FIFA_7_VS_7,
        )


@dataclass(frozen=True)
class HSL2026Rules(SoccerRules):
    """The official RoboCup HSL rule book used in 2026."""

    def __init__(
        self,
        division: TeamDivision = TeamDivision.LARGE,
        configuration: TeamConfiguration = TeamConfiguration.ADVANCED,
    ) -> None:
        """Construct a new HSL 2026 rule book for the given division and configuration.

        Parameter
        ---------
        division: TeamDivision, default=TeamDivision.LARGE
            The team division.

        configuration: TeamConfiguration, default=TeamConfiguration.ADVANCED
            The team configuration.
        """

        # defaults according to LARGE division
        ball_size: int = 5
        max_team_size: int = 3 if configuration == TeamConfiguration.FOUNDATION else 5
        default_field_version: SoccerFieldVersions = SoccerFieldVersions.HSL_L_2026

        if division == TeamDivision.SMALL:
            ball_size = 2
            max_team_size = 4 if configuration == TeamConfiguration.FOUNDATION else 7
            default_field_version = SoccerFieldVersions.HSL_S_2026

        elif division == TeamDivision.MIDDLE:
            ball_size = 4  # 3 or 4
            max_team_size = 3 if configuration == TeamConfiguration.FOUNDATION else 5
            default_field_version = SoccerFieldVersions.HSL_M_2026

        elif division != TeamDivision.LARGE:
            msg = f'Invalid HSL team division for 2026: {division}'
            raise ValueError(msg)

        super().__init__(
            ball_size=ball_size,
            max_team_size=max_team_size,
            half_time=10 * 60,
            extra_half_time=5 * 60,
            default_field_version=default_field_version,
        )
