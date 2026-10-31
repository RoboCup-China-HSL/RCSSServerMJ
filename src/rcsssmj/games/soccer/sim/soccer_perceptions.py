from typing import TYPE_CHECKING, Final

from rcsssmj.sim.perceptions import Perception

if TYPE_CHECKING:
    from collections.abc import Sequence


class RobotInfo:
    """Robot state information."""

    def __init__(
        self,
        player_no: int,
        penalty: str | None,
        secs_till_unpenalized: int,
        cautions: int,
    ):
        """Construct a new robot state information."""

        self.player_no: Final[int] = player_no
        """The player number."""

        self.penalty: Final[str | None] = penalty
        """Penalty state of the player."""

        self.secs_till_unpenalized: Final[int] = secs_till_unpenalized
        """Estimate of time till unpenalized."""

        self.cautions: Final[int] = cautions
        """Number of cautions (yellow cards)."""

    def to_sexp(self) -> str:
        """Return an symbolic expression representing this perception.

        Expression format: (RI (id <player_no>) [(p <penalty> <time_till_unpenalized>)] [(c <cautions>)])
        """

        penalty_expr = '' if self.penalty is None else f'(p {self.penalty} {self.secs_till_unpenalized})'
        cautions_expr = '' if self.cautions == 0 else f'(c {self.cautions})'

        return f'(RI (id {self.player_no}){penalty_expr}{cautions_expr})'


class TeamInfo:
    """Team state information."""

    def __init__(
        self,
        team_name: str,
        goalkeeper: int,
        score: int,
        penalty_shot: int,
        single_shots: int,
        message_budget: int,
        players: list[RobotInfo],
    ):
        """Construct a new team state information."""

        self.team_name: Final[str] = team_name
        """Unique team name."""

        self.goalkeeper: Final[int] = goalkeeper
        """The player number of the goalkeeper."""

        self.score: Final[int] = score
        """The team's score."""

        self.penalty_shot: Final[int] = penalty_shot
        """Penalty shot counter."""

        self.single_shots: Final[int] = single_shots
        """Bit-field representing penalty shot success."""

        self.message_budget: Final[int] = message_budget
        """Number of team messages the team is allowed to send for the remainder of the game."""

        self.players: Final[Sequence[RobotInfo]] = players
        """The team's players."""

    def to_sexp(self) -> str:
        """Return an symbolic expression representing this perception.

        Expression format: (TI (n <team_name>) (gk <goalkeeper>) (s <score>) [(ps <penalty_shot> <single_shots>)] (mb <message_budget>) (RI ...))
        """

        penalty_info = '' if self.penalty_shot == 0 else f'(ps {self.penalty_shot} {self.single_shots})'

        return f'(TI (n {self.team_name})(gk {self.goalkeeper})(s {self.score}){penalty_info}(mb {self.message_budget})' + ''.join(player.to_sexp() for player in self.players) + ')'


class GameStatePerception(Perception):
    """Game state perception."""

    def __init__(
        self,
        stopped: bool,  # noqa: FBT001
        game_phase: str,
        state: str,
        set_play: str | None,
        kicking_team: str | None,
        remaining_time: int,
        secondary_time: int,
        team1: TeamInfo,
        team2: TeamInfo,
    ) -> None:
        """Construct a new HSL game state perception."""

        super().__init__('GS')

        self.stopped: Final[bool] = stopped
        """Stop Flag. 1 = play is currently stopped, 0 otherwise."""

        self.game_phase: Final[str] = game_phase
        """Phase of the game (first half, second half, etc)."""

        self.state: Final[str] = state
        """State of the game (initial, ready, etc)."""

        self.set_play: Final[str | None] = set_play
        """Active set play (none, goal kick, etc)."""

        self.kicking_team: Final[str | None] = kicking_team
        """The name of the next team to kick-off, free kick etc, or None."""

        self.remaining_time: Final[int] = remaining_time
        """Estimate of number of seconds remaining in the half."""

        self.secondary_time: Final[int] = secondary_time
        """Number of seconds shown as secondary time (remaining ready, until free ball, etc)."""

        self.team1: Final[TeamInfo] = team1
        """Team one information."""

        self.team2: Final[TeamInfo] = team2
        """Team two information."""

    def to_sexp(self) -> str:
        """Return an symbolic expression representing this perception.

        Expression format: (GS [(stop)] (gp <game_phase>) (s <state>) [(sp <set_play>)] [(kt <kicking_team>)] (rt <remaining_time>) [(st <secondary_time>)] (TI ...) (TI ...))
        """

        stop_expr = '(stop)' if self.stopped else ''
        set_play_expr = '' if self.set_play is None else f'(sp {self.set_play})'
        kicking_team_expr = '' if self.kicking_team is None else f'(kt {self.kicking_team})'
        secondary_time_expr = '' if self.secondary_time == 0 else f'(st {self.secondary_time})'

        return f'(GS {stop_expr}(gp {self.game_phase})(s {self.state}){set_play_expr}{kicking_team_expr}(rt {self.remaining_time}){secondary_time_expr}{self.team1.to_sexp()}{self.team2.to_sexp()})'
