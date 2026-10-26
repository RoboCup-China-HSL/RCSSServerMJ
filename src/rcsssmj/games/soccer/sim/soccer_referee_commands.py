import logging
from abc import ABC, abstractmethod
from itertools import chain
from math import pi
from typing import Final

from rcsssmj.games.soccer.sim.soccer_referee_context import RefereeContext, RefereeTimer
from rcsssmj.games.soccer.soccer_rules import PenaltyParams, SetPlayParams
from rcsssmj.games.soccer.soccer_states import GamePhase, GameState, Penalty, SetPlay
from rcsssmj.games.teams import TeamSide
from rcsssmj.sim.agent_id import AgentID

logger = logging.getLogger(__name__)


class SoccerRefereeCommand(ABC):
    """Base class for soccer referee commands."""

    @abstractmethod
    def execute(self, ctx: RefereeContext) -> None:
        """Execute the command within the given context.

        Parameter
        ---------
        ctx: RefereeContext
            The soccer referee context.
        """


class CommandTrigger(ABC):
    """Game related command trigger condition in a referee context."""

    @abstractmethod
    def evaluate(self, ctx: RefereeContext) -> None:
        """Evaluate trigger condition and execute corresponding commands."""


class AllPlayersReadyTrigger(CommandTrigger):
    """Switch to set state if all players are ready."""

    def evaluate(self, ctx: RefereeContext) -> None:
        # TODO: Implement me.
        pass


class FinishSetPlayOnBallContactTrigger(CommandTrigger):
    """Trigger a finish-set-play command on ball contact."""

    def evaluate(self, ctx: RefereeContext) -> None:
        active_contact = ctx.game.ball.active_contact
        if active_contact is not None:
            # a player is in active contact with the ball --> trigger finish-set-play command
            FinishSetPlayCommand(interacting_player=active_contact).execute(ctx)


class SubsequentBallContactTrigger(CommandTrigger):
    """Check for a subsequent (second) ball contact after a set-play ended."""

    def __init__(self, target_pos: tuple[float, float] | None = None):
        """Construct a new subsequent ball contact trigger.

        Parameter
        ---------
        target_pos: tuple[float, float] | None, default=None
            The ball placement position used during the set-play. If ``None``, no location related checks are performed.
        """

        super().__init__()

        self.target_pos: Final[tuple[float, float] | None] = target_pos
        """The ball placement position used during the set-play. If ``None``, no location related checks are performed."""

    def evaluate(self, ctx: RefereeContext) -> None:
        active_ball_contact = ctx.game.ball.active_contact
        last_ball_contact = ctx.game.ball.last_contact

        if active_ball_contact is None or last_ball_contact is None:
            return

        # check double-touch rule
        if ctx.agent_na_touch_ball is not None:
            if ctx.agent_na_touch_ball == last_ball_contact and ctx.agent_na_touch_ball == active_ball_contact:
                last_ball_contact_change = ctx.game.ball.contact_change
                if last_ball_contact_change is not None and ctx.game.sim_time - last_ball_contact_change > 1:
                    # the player that is not allowed to touch the ball again until another player touched it touched the ball a second time after more than one second -->
                    IndirectFreeKickCommand(ctx.game.get_team_for_agent(ctx.agent_na_touch_ball).opposing_side).execute(ctx)
                    return
            else:
                # two different players touched the ball --> clear no double-touch conditions
                ClearDoubleTouchCommand().execute(ctx)

        # check no score rule
        team_na_score = ctx.team_na_score if ctx.team_na_score is not None else ctx.team_na_own_score
        if team_na_score is not None:
            if active_ball_contact != last_ball_contact:
                # two different players touched the ball --> clear no-score conditions
                ClearNoScoreRuleCommand().execute(ctx)
            else:
                # check special condition for too few players in a team
                num_players = len(ctx.game.get_team_for_side(team_na_score).players)
                if num_players <= 1 or num_players < ctx.game.rules.min_players_for_double_touch:
                    if self.target_pos is None:
                        # second contact without location restriction --> clear no-score conditions
                        ClearNoScoreRuleCommand().execute(ctx)
                    elif (self.target_pos[0] - ctx.game.ball.xpos[0]) ** 2 + (self.target_pos[1] - ctx.game.ball.xpos[1]) ** 2 > ctx.game.field.center_circle_radius**2:
                        # second contact outside the center circle radius around the set-play position --> clear no-score conditions
                        ClearNoScoreRuleCommand().execute(ctx)


class TerminateCommand(SoccerRefereeCommand):
    """The terminate game command."""

    def execute(self, ctx: RefereeContext) -> None:
        # TODO: Implement some termination trigger.
        # ctx.terminate = True

        ctx.play_timer = None
        ctx.primary_timer = None
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.setup_ball_pos = None
        ctx.agent_na_touch_ball = None
        ctx.team_na_score = None
        ctx.team_na_own_score = None


class ClearNoScoreRuleCommand(SoccerRefereeCommand):
    """The clear no-score rule command."""

    def execute(self, ctx: RefereeContext) -> None:
        ctx.team_na_score = None
        ctx.team_na_own_score = None

        # unregister secondary trigger
        if ctx.team_na_score is None and ctx.team_na_own_score is None and ctx.agent_na_touch_ball is None:
            ctx.secondary_trigger = None


class ClearDoubleTouchCommand(SoccerRefereeCommand):
    """The clear double-touch rule command."""

    def execute(self, ctx: RefereeContext) -> None:
        ctx.agent_na_touch_ball = None

        # unregister secondary trigger
        if ctx.team_na_score is None and ctx.team_na_own_score is None and ctx.agent_na_touch_ball is None:
            ctx.secondary_trigger = None


class SwitchHalfCommand(SoccerRefereeCommand):
    """The switch half command."""

    def execute(self, ctx: RefereeContext) -> None:
        if ctx.game.state.phase == GamePhase.FIRST_HALF:
            phase = GamePhase.SECOND_HALF
            phase_duration = ctx.game.rules.half_time
        elif ctx.game.state.phase == GamePhase.FIRST_EXTRA_HALF:
            phase = GamePhase.SECOND_EXTRA_HALF
            phase_duration = ctx.game.rules.extra_half_time
        else:
            logger.warning('Cannot switch half while in %s phase', str(ctx.game.state.phase.value))
            return

        ctx.play_timer = RefereeTimer(duration=phase_duration, cmd_at_zero=FinishHalfCommand())
        ctx.primary_timer = RefereeTimer(
            duration=5,
            cmd_at_zero=KickOffCommand(TeamSide.RIGHT),
        )
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.setup_ball_pos = None
        ctx.agent_na_touch_ball = None
        ctx.clear_temporary_penalties()
        ctx.team_na_score = None
        ctx.team_na_own_score = None

        ctx.game.state.phase = phase
        ctx.game.state.state = GameState.INITIAL
        ctx.game.state.set_play = SetPlay.NONE

        # switch team sides and re-spawn players in their new half
        ctx.game.switch_sides(spawn=True)


class StartExtraTimeCommand(SoccerRefereeCommand):
    """The start extra time command."""

    def execute(self, ctx: RefereeContext) -> None:
        ctx.play_timer = RefereeTimer(duration=ctx.game.rules.extra_half_time, cmd_at_zero=FinishHalfCommand())
        ctx.primary_timer = RefereeTimer(
            duration=5,
            cmd_at_zero=KickOffCommand(TeamSide.LEFT),
        )
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.setup_ball_pos = None
        ctx.clear_temporary_penalties()
        ctx.agent_na_touch_ball = None
        ctx.team_na_score = None
        ctx.team_na_own_score = None

        ctx.game.state.phase = GamePhase.FIRST_EXTRA_HALF
        ctx.game.state.state = GameState.INITIAL
        ctx.game.state.set_play = SetPlay.NONE

        # switch team sides and re-spawn players in their new half
        ctx.game.switch_sides(spawn=True)


class StartPenaltyShootoutCommand(SoccerRefereeCommand):
    """The start penalty shootout command."""

    def execute(self, ctx: RefereeContext) -> None:
        # TODO: implement me...

        ctx.play_timer = None
        ctx.primary_timer = None
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.setup_ball_pos = None
        ctx.clear_temporary_penalties()
        ctx.agent_na_touch_ball = None
        ctx.team_na_score = None
        ctx.team_na_own_score = None

        ctx.game.state.phase = GamePhase.PENALTY_SHOOTOUT
        ctx.game.state.state = GameState.INITIAL
        ctx.game.state.set_play = SetPlay.NONE


class FinishHalfCommand(SoccerRefereeCommand):
    """The finish half command."""

    def execute(self, ctx: RefereeContext) -> None:
        # clear context
        ctx.play_timer = None
        ctx.primary_timer = None
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.setup_ball_pos = None
        ctx.clear_temporary_penalties()
        ctx.agent_na_touch_ball = None
        ctx.team_na_score = None
        ctx.team_na_own_score = None

        ctx.game.state.state = GameState.FINISHED
        ctx.game.state.set_play = SetPlay.NONE
        ctx.game.state.kicking_team = None

        if ctx.game.state.phase in (GamePhase.FIRST_HALF, GamePhase.FIRST_EXTRA_HALF):
            ctx.primary_timer = RefereeTimer(
                duration=5,
                cmd_at_zero=SwitchHalfCommand(),
            )

        elif ctx.game.state.phase == GamePhase.SECOND_HALF:
            is_deciding_game = True
            is_draw = ctx.game.home_team.score == ctx.game.away_team.score
            if is_deciding_game and is_draw:
                ctx.primary_timer = RefereeTimer(
                    duration=5,
                    cmd_at_zero=StartExtraTimeCommand(),
                )
            else:
                ctx.primary_timer = RefereeTimer(
                    duration=5,
                    cmd_at_zero=TerminateCommand(),
                )

        elif ctx.game.state.phase == GamePhase.SECOND_EXTRA_HALF:
            if ctx.game.home_team.score == ctx.game.away_team.score:
                ctx.primary_timer = RefereeTimer(
                    duration=5,
                    cmd_at_zero=StartPenaltyShootoutCommand(),
                )
            else:
                ctx.primary_timer = RefereeTimer(
                    duration=5,
                    cmd_at_zero=TerminateCommand(),
                )


class GameStopCommand(SoccerRefereeCommand):
    """The reset game-stop command."""

    def __init__(self, *, stop: bool = True):
        """Construct a new game stop command."""

        super().__init__()

        self.stop: bool = stop
        """Stop or unstop the game."""

    def execute(self, ctx: RefereeContext) -> None:
        ctx.game.state.stopped = self.stop
        if not self.stop:
            # Release the setup timer so subsequent frames can process set-play timing and contacts.
            ctx.primary_timer = None
            ctx.game.ball.reset_contacts()

            if ctx.setup_ball_pos is not None:
                # TODO: Ensure no player is blocking the ball location
                ctx.game.ball.drop_at(*ctx.setup_ball_pos)


class PenalizeCommand(SoccerRefereeCommand):
    """The penalize command."""

    def __init__(
        self,
        agent_id: AgentID,
        penalty: Penalty,
    ):
        """Construct a new penalize command.

        Parameter
        ---------
        agent_id: AgentID
            The player that committed the penalty.

        penalty: Penalty
            The penalty call.
        """

        super().__init__()

        self.agent_id: Final[AgentID] = agent_id
        """The player receiving the penalty."""

        self.penalty: Final[Penalty] = penalty
        """The penalty call."""

    def execute(self, ctx: RefereeContext) -> None:
        team = ctx.game.get_team_for_agent(self.agent_id)
        player = team.players.get(self.agent_id.player_no)
        penalty = self.penalty

        if player is None:
            # invalid parameter (player to penalize does not exist)
            return

        if penalty == Penalty.NONE:
            UnpenalizeCommand(self.agent_id).execute(ctx)
            return
        if player.penalty == penalty:
            # Placement rules run every frame; do not restart an active penalty.
            return

        # if penalty == Penalty.CAUTIONED:
        #     # TODO: Forward to send-off penalty if the current penalty is the second caution penalty (yellow card) for the player
        #     if ...:
        #         penalty = Penalty.SENT_OFF
        #     else:
        #         # TODO: Increment caution penalty counter for player.
        #         pass

        # fetch penalty parameter
        params = ctx.game.rules.penalties.get(penalty) or PenaltyParams()

        penalty_duration = params.duration if params.inplace or params.duration <= 0 else params.duration + team.penalty_counter * ctx.game.rules.penalty_duration_increment

        player.penalty = penalty
        # A replacement without a timeout (e.g. sent-off) must not inherit an old timer.
        ctx.penalty_timers.pop(self.agent_id, None)

        if penalty_duration > 0:
            # setup penalty reset timer
            ctx.penalty_timers[self.agent_id] = RefereeTimer(
                duration=penalty_duration,
                cmd_at_zero=UnpenalizeCommand(self.agent_id),
            )

        # update incremental penalty time for team in case the penalty is incremental
        if params.incremental:
            team.penalty_counter += 1

        # remove player from field in case of a standard removal penalty
        if not params.inplace:
            # Changing the penalty of an already removed player keeps its slot.
            if player.penalty_slot is not None:
                return

            queued = [agent for agent in team.players.values() if agent != player and agent.penalty_slot is not None]
            first_side = -1 if ctx.game.ball.xpos[1] > 0 else 1
            if queued:
                # Keep the first player's chosen side even if the ball moves or
                # earlier players leave. Odd slots are on the opposite sideline.
                reference = queued[0]
                assert reference.penalty_position is not None and reference.penalty_slot is not None
                first_side = (1 if reference.penalty_position[1] > 0 else -1) * (1 if reference.penalty_slot % 2 == 0 else -1)

            occupied_slots = {agent.penalty_slot for agent in queued}
            own_side = -1 if team.side == TeamSide.LEFT else 1
            base_x = ctx.game.field.field_dim[0] / 2 - ctx.game.field.penalty_spot_distance
            # Matches B-Human's current HSL S/M/L ReturnFromPenalty settings.
            border_y = ctx.game.field.field_dim[1] / 2 + 0.2
            slot = 0
            while True:
                x = own_side * (base_x - slot // 2)
                y_side = first_side * (1 if slot % 2 == 0 else -1)
                y = y_side * border_y
                if slot not in occupied_slots:
                    for agent in chain(ctx.game.home_team.players.values(), ctx.game.away_team.players.values()):
                        # Reservations also prevent overlap when several commands
                        # run before MuJoCo has updated the bodies' world poses.
                        position = agent.penalty_position if agent.penalty_position is not None else agent.xpos
                        if agent != player and (position[0] - x) ** 2 + (position[1] - y) ** 2 < 1.0:
                            break
                    else:
                        player.penalty_slot = slot
                        player.penalty_position = (x, y, -pi * y_side / 2)
                        player.drop_at(*player.penalty_position)
                        break
                slot += 1
        else:
            player.penalty_slot = None
            player.penalty_position = None


class UnpenalizeCommand(SoccerRefereeCommand):
    """The unpenalize command."""

    def __init__(self, agent_id: AgentID):
        """Construct a new penalize command.

        Parameter
        ---------
        agent_id: AgentID
            The player to unpenalize.
        """

        super().__init__()

        self.agent_id: Final[AgentID] = agent_id
        """The player to unpenalize."""

    def execute(self, ctx: RefereeContext) -> None:
        player = ctx.game.get_team_for_agent(self.agent_id).players.get(self.agent_id.player_no)
        if player is not None:
            player.penalty = Penalty.NONE
            player.penalty_slot = None
            player.penalty_position = None

        ctx.penalty_timers.pop(self.agent_id, None)


class FinishSetPlayCommand(SoccerRefereeCommand):
    """The finish-set-play command."""

    def __init__(
        self,
        interacting_player: AgentID | None = None,
    ):
        """Construct a new finish set-play command.

        Parameter
        ---------
        interacting_player: AgentID | None, default=None
        """

        super().__init__()

        self.interacting_player: AgentID | None = interacting_player
        """The player whose interaction caused the end of the set-play or ``None`` in case no player interaction has been involved."""

    def execute(self, ctx: RefereeContext) -> None:
        if self.interacting_player is not None and len(ctx.game.get_team_for_agent(self.interacting_player).players) >= ctx.game.rules.min_players_for_double_touch:
            # TODO: Clarify if double touch rule applies to all set-plays.
            ctx.agent_na_touch_ball = self.interacting_player

        has_contact_or_scoring_restrictions = ctx.agent_na_touch_ball is not None or ctx.team_na_score is not None or ctx.team_na_own_score is not None

        ctx.primary_timer = None
        ctx.secondary_timer = None
        ctx.secondary_trigger = SubsequentBallContactTrigger(ctx.setup_ball_pos) if has_contact_or_scoring_restrictions else None
        ctx.game.state.set_play = SetPlay.NONE
        ctx.game.state.kicking_team = None
        ctx.setup_ball_pos = None


class FreeSetPlayCommand(SoccerRefereeCommand):
    """The free-set-play command."""

    def execute(self, ctx: RefereeContext) -> None:
        params = ctx.game.rules.set_plays.get(ctx.game.state.set_play) or SetPlayParams()

        ctx.primary_timer = None
        ctx.game.state.state = GameState.PLAYING
        ctx.game.ball.reset_contacts()
        if ctx.setup_ball_pos is not None:
            # TODO: Ensure no player is blocking the ball location.
            ctx.game.ball.drop_at(*ctx.setup_ball_pos)
        if params.duration > 0:
            # setup set-play duration timer
            ctx.secondary_timer = RefereeTimer(
                duration=params.duration,
                cmd_at_zero=FinishSetPlayCommand(),
            )
            ctx.secondary_trigger = FinishSetPlayOnBallContactTrigger()
        else:
            # set-play has no duration --> terminate instantly
            FinishSetPlayCommand().execute(ctx)


class WaitForSetCommand(SoccerRefereeCommand):
    """The wait-for-set command."""

    def execute(self, ctx: RefereeContext) -> None:
        params = ctx.game.rules.set_plays.get(ctx.game.state.set_play) or SetPlayParams()

        ctx.primary_timer = RefereeTimer(
            duration=params.setup_duration,
            cmd_at_zero=FreeSetPlayCommand(),
        )
        ctx.secondary_timer = None
        ctx.secondary_trigger = None
        ctx.game.state.state = GameState.SET


class StartSetPlayCommand(SoccerRefereeCommand, ABC):
    """The start set-play command."""

    def __init__(
        self,
        set_play: SetPlay,
        team_side: TeamSide,
    ):
        """Construct a new start set-play command.

        Parameter
        ---------
        set_play: SetPlay
            The set-play to start.

        team_side: TeamSide
            The team side for which to start the set-play.
        """

        super().__init__()

        self.set_play: Final[SetPlay] = set_play
        """The side of the team for which to grant the set-play."""

        self.team_side: Final[TeamSide] = team_side
        """The side of the team for which to grant the set-play."""

    def execute(self, ctx: RefereeContext) -> None:
        params = ctx.game.rules.set_plays.get(self.set_play) or SetPlayParams()

        if params.ready_duration > 0:
            # set-play has a dedicated ready phase
            ctx.game.state.stopped = False
            ctx.primary_timer = None
            ctx.secondary_timer = RefereeTimer(
                duration=params.ready_duration,
                cmd_at_zero=WaitForSetCommand(),
            )
            ctx.secondary_trigger = AllPlayersReadyTrigger()
            ctx.game.state.state = GameState.READY

        else:
            # set-play has no dedicated ready phase
            ctx.game.state.stopped = True
            ctx.primary_timer = RefereeTimer(
                duration=params.setup_duration,
                cmd_at_zero=GameStopCommand(stop=False),
            )
            ctx.secondary_timer = RefereeTimer(
                duration=params.duration,
                cmd_at_zero=FinishSetPlayCommand(),
            )
            ctx.secondary_trigger = FinishSetPlayOnBallContactTrigger()

        ctx.game.state.set_play = self.set_play
        ctx.game.state.kicking_team = self.team_side

        ctx.agent_na_touch_ball = None
        ctx.team_na_score = None if params.direct else self.team_side
        ctx.team_na_own_score = self.team_side

        ctx.setup_ball_pos = self._ball_target_pos(ctx)

    @abstractmethod
    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        """Determine the ball placement location for the set-play.

        Parameter
        ---------
        ctx: RefereeContext
            The soccer referee context.
        """


class KickOffCommand(StartSetPlayCommand):
    """The kick-off command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new kick-off command."""

        super().__init__(SetPlay.KICK_OFF, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        return (0, 0)


class ThrowInCommand(StartSetPlayCommand):
    """The throw-in command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new throw-in command."""

        super().__init__(SetPlay.THROW_IN, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        y = (ctx.game.field.field_area.max_y - ctx.game.field.line_width / 2) * (-1 if ctx.game.ball.xpos[1] < 0 else 1)

        return (ctx.game.ball.xpos[0], y)


class CornerKickCommand(StartSetPlayCommand):
    """The corner-kick command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new corner-kick command."""

        super().__init__(SetPlay.CORNER_KICK, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        line_hw = ctx.game.field.line_width / 2
        field_area = ctx.game.field.field_area
        x = (field_area.max_x - line_hw) * (1 if self.team_side == TeamSide.LEFT else -1)
        y = (field_area.max_y - line_hw) * (-1 if ctx.game.ball.xpos[1] < 0 else 1)

        return (x, y)


class GoalKickCommand(StartSetPlayCommand):
    """The goal-kick command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new goal-kick command."""

        super().__init__(SetPlay.GOAL_KICK, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        line_hw = ctx.game.field.line_width / 2
        right_goalie_area = ctx.game.field.right_goalie_area
        x = (right_goalie_area.min_x + line_hw) * (-1 if self.team_side == TeamSide.LEFT else 1)
        y = (right_goalie_area.max_y - line_hw) * (-1 if ctx.game.ball.xpos[1] < 0 else 1)

        return (x, y)


class DirectFreeKickCommand(StartSetPlayCommand):
    """The direct free-kick command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new direct free-kick command."""

        super().__init__(SetPlay.DIRECT_FREE_KICK, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        return (ctx.game.ball.xpos[0], ctx.game.ball.xpos[1])


class IndirectFreeKickCommand(StartSetPlayCommand):
    """The indirect free-kick command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new indirect free-kick command."""

        super().__init__(SetPlay.INDIRECT_FREE_KICK, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        return (ctx.game.ball.xpos[0], ctx.game.ball.xpos[1])


class PenaltyKickCommand(StartSetPlayCommand):
    """The penalty-kick command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new penalty-kick command."""

        super().__init__(SetPlay.PENALTY_KICK, team_side)

    def _ball_target_pos(self, ctx: RefereeContext) -> tuple[float, float]:
        x = (ctx.game.field.field_area.max_x - ctx.game.field.penalty_spot_distance) * (1 if self.team_side == TeamSide.LEFT else -1)

        return (x, 0)


class GoalCommand(SoccerRefereeCommand):
    """The goal command."""

    def __init__(self, team_side: TeamSide):
        """Construct a new goal command.

        Parameter
        ---------
        team_side: TeamSide
            The team side for which to grant a goal.
        """

        super().__init__()

        self.team_side: Final[TeamSide] = team_side
        """The side of the team for which to grant a goal."""

    def execute(self, ctx: RefereeContext) -> None:
        if ctx.game.state.phase == GamePhase.PENALTY_SHOOTOUT:
            # TODO: Implement penalty shooting specific goal counting.
            pass
        else:
            ctx.game.get_team_for_side(self.team_side).score += 1

            KickOffCommand(TeamSide.get_opposing_side(self.team_side)).execute(ctx)
