import logging
from itertools import chain
from math import pi
from typing import TYPE_CHECKING

from rcsssmj.games.soccer.sim.soccer_game import PSoccerGame
from rcsssmj.games.soccer.sim.soccer_referee_commands import CornerKickCommand, FinishHalfCommand, GoalCommand, GoalKickCommand, PenalizeCommand, ThrowInCommand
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
                cmd=FinishHalfCommand(),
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

            if self.play_timer is not None and self.play_timer.tick(dt):
                self.play_timer.cmd.execute(self)
                return

        # progress primary or secondary timer and check secondary trigger condition (if existing)
        if self.primary_timer is not None:
            # game is stopped --> progress primary timer
            if self.primary_timer.tick(dt):
                self.primary_timer.cmd.execute(self)
            elif self.setup_ball_pos is not None:
                # TODO: Interpolate ball position based on timer progress (0 - 50% --> free ball movement; 50 - 100% interpolate towards target).
                self._game.ball.drop_at(*self.setup_ball_pos)

        elif not self._game.state.stopped:
            # game is running --> progress secondary and penalty timers if existing and check game trigger
            if self.secondary_timer is not None:
                if self.secondary_timer.tick(dt):
                    self.secondary_timer.cmd.execute(self)
                elif self.secondary_trigger is not None:
                    self.secondary_trigger.evaluate(self)

            elif self.secondary_trigger is not None:
                self.secondary_trigger.evaluate(self)

        # progress penalty timers
        if not self._game.state.stopped and self._game.state.state in (GameState.READY, GameState.PLAYING):
            for player_info in chain(self._game.home_team.player_infos.values(), self._game.away_team.player_infos.values()):
                if player_info.penalty_timer is not None and player_info.penalty_timer.tick(dt):
                    player_info.penalty = Penalty.NONE
                    player_info.penalty_timer = None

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
            self._check_illegal_defense()

        # enforce penalties
        self._enforce_penalties()

    def _enforce_penalties(self) -> None:
        """Enforce penalties (place penalized robots outside the field, check that they didn't move, etc.)."""

        field_area = self._game.field.field_area
        x_base = field_area.max_x - self._game.field.penalty_spot_distance

        for team in (self._game.home_team, self._game.away_team):
            side_factor = -1 if team.side == TeamSide.LEFT else 1

            for player in team.players.values():
                if player.info.penalty == Penalty.NONE:
                    # clear penalty position
                    player.penalty_position = None

                elif player.penalty_position is None:
                    # determine a new penalty position for the player and place it accordingly
                    y = field_area.max_y + 0.5

                    # shift initial y-position in case the player is a substitute or has been sent off
                    if player.info.penalty in (Penalty.SUBSTITUTE, Penalty.SENT_OFF):
                        y = field_area.max_y + self._game.field.min_field_border

                    slot = 0
                    while True:
                        x_offset = x_base + (slot + 1) // 2 if slot % 2 == 0 else x_base - (slot + 1) // 2

                        if x_offset > field_area.max_x - 0.1:
                            # position behind goal line --> skip this slot
                            slot += 1
                            continue

                        if x_offset < 1:
                            # position very close to opponent half --> skip this slot and switch touchline
                            slot = 0
                            y = -y if y > 0 else -y + 1
                            continue

                        x = side_factor * x_offset

                        for agent in chain(self._game.home_team.players.values(), self._game.away_team.players.values()):
                            if agent != player and (agent.xpos[0] - x) ** 2 + (agent.xpos[1] - y) ** 2 < 0.5625:  # 0.5625 = 0.75 ** 2
                                break
                        else:
                            player.penalty_position = (x, y, -pi / 2 if y > 0 else pi / 2)
                            player.drop_at(*player.penalty_position)
                            break

                        slot += 1

                elif (player.xpos[0] - player.penalty_position[0]) ** 2 + (player.xpos[1] - player.penalty_position[1]) ** 2 > 0.01:  # 0.01 = 0.1 ** 2
                    # player has moved away more than 0.1 m from its assigned penalty position --> re-place it and reset penalty timer if existing
                    player.drop_at(*player.penalty_position)

                    if player.info.penalty_timer is not None:
                        player.info.penalty_timer.reset()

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

    def _check_illegal_defense(self) -> None:
        """Check anti crowding in own goalie area rule."""

        # TODO: Implement me...
