import logging
from typing import TYPE_CHECKING

from rcsssmj.games.soccer.sim.soccer_game import PSoccerGame
from rcsssmj.games.soccer.sim.soccer_referee_commands import CornerKickCommand, FinishHalfCommand, GoalCommand, GoalKickCommand, KickOffCommand, PenalizeCommand, ThrowInCommand
from rcsssmj.games.soccer.sim.soccer_referee_context import RefereeContext, RefereeTimer
from rcsssmj.games.soccer.soccer_states import GamePhase, GameState, Penalty, SetPlay
from rcsssmj.games.teams import TeamSide

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


logger = logging.getLogger(__name__)


class SoccerReferee(RefereeContext):
    """A referee, applying soccer game rules."""

    def __init__(self) -> None:
        """Create a new soccer referee."""

        super().__init__()

        self._set_play_placement_rules: Mapping[SetPlay, Callable[[], None]] = {
            SetPlay.KICK_OFF: self._check_kick_off_placing,
            SetPlay.DIRECT_FREE_KICK: self._check_free_kick_placing,
            SetPlay.INDIRECT_FREE_KICK: self._check_free_kick_placing,
            SetPlay.PENALTY_KICK: self._check_penalty_kick_placing,
            SetPlay.THROW_IN: self._check_free_kick_placing,
            SetPlay.GOAL_KICK: self._check_goal_kick_placing,
            SetPlay.CORNER_KICK: self._check_free_kick_placing,
        }
        """Dictionary of placement rules for the different set-plays."""

    def init(self, game: PSoccerGame) -> None:
        """Initialize referee.

        Parameter
        ---------
        game: PSoccerGame
            The soccer game to referee.
        """

        # store game reference
        self._game = game

        # setup game timer
        if self._game.state.phase != GamePhase.PENALTY_SHOOTOUT:
            remaining_play_time = self.game.rules.get_end_time_for(self.game.state.phase) - self.game.state.play_time
            self.play_timer = RefereeTimer(
                duration=remaining_play_time,
                cmd_at_zero=FinishHalfCommand(),
            )
        else:
            # TODO: Setup game timer for penalty shootout.
            pass

    def is_beaming_allowed(self) -> bool:
        """Check if an agent is allowed to beam in the current game state."""

        return self.game.state.state == GameState.INITIAL

    def referee(self) -> None:
        """Referee the current game situation."""

        # fetch time delta
        dt = self._game.timestep

        # progress play time
        if self._game.state.state not in (GameState.INITIAL, GameState.FINISHED):
            self._game.state.progress_play_time(dt)

            if self.play_timer is not None:
                cmd = self.play_timer.tick(dt)
                if cmd is not None:
                    cmd.execute(self)
                    return

        # progress primary or secondary timer and check secondary trigger condition (if existing)
        if self.primary_timer is not None:
            # game is stopped --> progress primary timer
            cmd = self.primary_timer.tick(dt)
            if cmd is not None:
                cmd.execute(self)
            elif self.setup_ball_pos is not None:
                # TODO: Interpolate ball position based on timer progress (0 - 50% --> free ball movement; 50 - 100% interpolate towards target).
                self._game.ball.drop_at(*self.setup_ball_pos)

        elif not self._game.state.stopped:
            # game is running --> progress secondary and penalty timers if existing and check game trigger
            if self.secondary_timer is not None:
                cmd = self.secondary_timer.tick(dt)
                if cmd is not None:
                    cmd.execute(self)
                elif self.secondary_trigger is not None:
                    self.secondary_trigger.evaluate(self)

            elif self.secondary_trigger is not None:
                self.secondary_trigger.evaluate(self)

            for timer in list(self.penalty_timers.values()):
                cmd = timer.tick(dt)
                if cmd is not None:
                    cmd.execute(self)

        # check that penalized robots didn't move
        self._check_penalized_movement()

        # check ball in field
        if not self._game.state.stopped and self._game.state.state == GameState.PLAYING:
            self._check_ball_in_field()

        # apply player placement rules
        if self._game.state.state in (GameState.SET, GameState.PLAYING):
            if not self._game.state.stopped:
                # apply set-play placement rule
                set_play_placement_rule = self._set_play_placement_rules.get(self._game.state.set_play)
                if set_play_placement_rule is not None:
                    set_play_placement_rule()

            # apply anti crowding in own goal area rule
            self._check_crowding()

    def _check_penalized_movement(self) -> None:
        """Enforce no movement while penalized rule."""

        # TODO: Implement me...

    def _check_ball_in_field(self) -> None:
        """Check if the ball has left the playing field."""

        field = self._game.field
        ball_pos = self._game.ball.xpos

        # check left goal
        if field.left_goal_box.contains(ball_pos[0], ball_pos[1], ball_pos[2]):
            if self.team_na_own_score == TeamSide.LEFT:
                CornerKickCommand(TeamSide.RIGHT).execute(self)
            elif self.team_na_score == TeamSide.RIGHT:
                GoalKickCommand(TeamSide.LEFT).execute(self)
            else:
                GoalCommand(TeamSide.RIGHT).execute(self)
            return

        # check right goal
        if field.right_goal_box.contains(ball_pos[0], ball_pos[1], ball_pos[2]):
            if self.team_na_own_score == TeamSide.RIGHT:
                CornerKickCommand(TeamSide.LEFT).execute(self)
            elif self.team_na_score == TeamSide.LEFT:
                GoalKickCommand(TeamSide.RIGHT).execute(self)
            else:
                GoalCommand(TeamSide.LEFT).execute(self)
            return

        # check if the ball left the field
        if not field.field_area.contains(ball_pos[0], ball_pos[1]):
            agent_contact = self.game.ball.get_most_recent_contact()
            last_team_contact_side = TeamSide.LEFT if agent_contact is None else self.game.get_team_for_agent(agent_contact).side

            if ball_pos[0] < field.field_area.min_x:
                # corner-kick right / goal-kick left
                if last_team_contact_side == TeamSide.LEFT:
                    CornerKickCommand(TeamSide.RIGHT).execute(self)
                else:
                    GoalKickCommand(TeamSide.LEFT).execute(self)

            elif ball_pos[0] > field.field_area.max_x:
                # corner-kick left / goal-kick right
                if last_team_contact_side == TeamSide.RIGHT:
                    CornerKickCommand(TeamSide.LEFT).execute(self)
                else:
                    GoalKickCommand(TeamSide.RIGHT).execute(self)

            # elif ball_pos[1] < -field.field_area.min_y or ball_pos[1] > field.field_area.max_y:
            else:
                # throw-in
                ThrowInCommand(TeamSide.get_opposing_side(last_team_contact_side)).execute(self)

            return

    def _check_kick_off_placing(self) -> None:
        """Check player placement for kick-off.

        During a kick-off the following placement rules apply:
        - All players of the defending team must be within their own half and outside the center circle
        - All players of the attacking team must be within their own half except for the kicking player, which is allowed to be in the opponent half within the center circle.
        """

        if self._game.state.kicking_team is None:
            return

        attacking_side = self._game.state.kicking_team
        defending_side = TeamSide.get_opposing_side(attacking_side)
        cc_radius = self._game.field.center_circle_radius**2

        kickoff_agent = None
        kickoff_agent_dist = cc_radius
        for agent in self._game.get_team_for_side(attacking_side).players.values():
            in_opponent_half = (agent.xpos[0] > 0) if attacking_side == TeamSide.LEFT else (agent.xpos[0] < 0)
            if in_opponent_half:
                # agent is in opponent half --> check if it is the closest agent to the center
                dist_to_center = agent.xpos[0] ** 2 + agent.xpos[1] ** 2
                if dist_to_center > kickoff_agent_dist:
                    # not kick-off agent or outside the center circle --> penalize
                    PenalizeCommand(agent.agent_id, Penalty.ILLEGAL_POSITIONING).execute(self)
                else:
                    # closer to center as the kick-off agent --> penalize previously considered kick-off agent
                    if kickoff_agent is not None:
                        PenalizeCommand(kickoff_agent.agent_id, Penalty.ILLEGAL_POSITIONING).execute(self)

                    kickoff_agent = agent
                    kickoff_agent_dist = dist_to_center

        for agent in self._game.get_team_for_side(defending_side).players.values():
            in_opponent_half = (agent.xpos[0] > 0) if defending_side == TeamSide.LEFT else (agent.xpos[0] < 0)
            if in_opponent_half or agent.xpos[0] ** 2 + agent.xpos[1] ** 2 < cc_radius:
                PenalizeCommand(agent.agent_id, Penalty.ILLEGAL_POSITIONING).execute(self)

    def _check_free_kick_placing(self) -> None:
        """Check player placement for free-kicks.

        During a free-kick all players of the defending team must be at least the center circle radius away from the ball.
        """

        if self.setup_ball_pos is None or self._game.state.kicking_team is None:
            return

        cc_radius = self._game.field.center_circle_radius**2
        for agent in self._game.get_team_for_side(TeamSide.get_opposing_side(self._game.state.kicking_team)).players.values():
            if (agent.xpos[0] - self.setup_ball_pos[0]) ** 2 + (agent.xpos[1] - self.setup_ball_pos[1]) ** 2 < cc_radius:
                PenalizeCommand(agent.agent_id, Penalty.ILLEGAL_POSITIONING).execute(self)

    def _check_goal_kick_placing(self) -> None:
        """Check player placement for goal-kicks.

        During a goal-kick all players of the defending team must be outside the penalty area of the attacking team.
        """

        if self._game.state.kicking_team is None:
            return

        penalty_area = self._game.field.left_penalty_area if self._game.state.kicking_team == TeamSide.LEFT else self._game.field.right_penalty_area
        for agent in self._game.get_team_for_side(TeamSide.get_opposing_side(self._game.state.kicking_team)).players.values():
            if penalty_area.contains(agent.xpos[0], agent.xpos[1]):
                PenalizeCommand(agent.agent_id, Penalty.ILLEGAL_POSITIONING).execute(self)

    def _check_penalty_kick_placing(self) -> None:
        """Check player placement for penalty-kicks."""

        # TODO: Implement me...

    def _check_crowding(self) -> None:
        """Check anti crowding in own goalie area rule."""

        # TODO: Implement me...
