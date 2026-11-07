import contextlib
import logging
from collections.abc import Iterator, Sequence
from itertools import chain
from math import ceil, cos, degrees, pi, sin
from typing import Any, Final

import mujoco
import numpy as np

from rcsssmj.games.soccer.sim.soccer_agent import SoccerAgent
from rcsssmj.games.soccer.sim.soccer_agent_info import SoccerAgentInfo
from rcsssmj.games.soccer.sim.soccer_ball import SoccerBall
from rcsssmj.games.soccer.sim.soccer_perceptions import GameStatePerception, RobotInfo, TeamInfo
from rcsssmj.games.soccer.sim.soccer_referee import SoccerReferee
from rcsssmj.games.soccer.sim.soccer_referee_commands import KickOffCommand
from rcsssmj.games.soccer.sim.soccer_state import SoccerState
from rcsssmj.games.soccer.sim.soccer_state_info import SoccerEnvironmentInformation, SoccerGameInformation
from rcsssmj.games.soccer.sim.soccer_team import SoccerTeam
from rcsssmj.games.soccer.soccer_fields import SoccerField
from rcsssmj.games.soccer.soccer_rules import FIFASoccerRules, SoccerRules
from rcsssmj.games.soccer.soccer_states import GamePhase, Penalty, SetPlay
from rcsssmj.games.teams import PTeamSideMapping, TeamID, TeamSide, TeamSideMapping
from rcsssmj.sim.agent_id import AgentID
from rcsssmj.sim.agent_params import PAgentParameter
from rcsssmj.sim.commands import MonitorCommand
from rcsssmj.sim.perceptions import Perception
from rcsssmj.sim.sim_object import SimObject
from rcsssmj.sim.simulation import BaseSimulation
from rcsssmj.sim.state_info import SimStateInformation
from rcsssmj.utils.jersey import render_jersey_texture
from rcsssmj.utils.mjutils import quat_from_axis_angle

logger = logging.getLogger(__name__)


# --- visual field line rendering parameters ------------------------------------------------
_LINE_HALF_THICKNESS: Final[float] = 0.0005
"""Half thickness (z half-size) of the visual field line geoms (kept tiny so the lines stay flush with the pitch)."""

_CIRCLE_SEGMENTS: Final[int] = 32
"""Number of line segments used to approximate a full circle."""


class SoccerSimulation(BaseSimulation):
    """Soccer simulation implementation."""

    def __init__(
        self,
        field: SoccerField,
        rules: SoccerRules | None = None,
        referee: SoccerReferee | None = None,
        *,
        initial_game_phase: GamePhase = GamePhase.FIRST_HALF,
        initial_play_time: float | None = None,
        initial_score: tuple[int, int] = (0, 0),
    ) -> None:
        """Construct a new simulation sever.

        Parameter
        ---------
        field: SoccerField
            The soccer field specification.

        rules: SoccerRules | None, default=None
            The soccer rule set to apply by the soccer referee.

        referee: SoccerReferee | None, default=None
            The soccer referee managing the game aspect of the simulation.

        initial_game_phase: GamePhase, default=GamePhase.FIRST_HALF
            The initial game phase.

        initial_play_time: float | None, default=None
            The initial play time or ``None`` for game phase related start time.

        initial_score: tuple[int, int], default=(0, 0)
            The initial score.
        """

        super().__init__(vision_interval=2)

        self.field: Final[SoccerField] = field
        """The soccer field specification."""

        self.rules: Final[SoccerRules] = FIFASoccerRules() if rules is None else rules
        """The soccer game rule book."""

        self.referee: Final[SoccerReferee] = SoccerReferee() if referee is None else referee
        """The game referee responsible for managing the soccer game aspect of the simulation."""

        # determine initial play time
        play_time = initial_play_time if initial_play_time is not None else self.rules.get_start_time_for(initial_game_phase)

        self.state: Final[SoccerState] = SoccerState(initial_game_phase, play_time)
        """The current soccer game state."""

        self._ball: SoccerBall = None  # type: ignore
        """The soccer ball representation."""

        self._team_side_mapping: Final[TeamSideMapping] = TeamSideMapping(home_side=TeamSide.LEFT)
        """The mapping from team ids to team sides."""

        self.home_team: Final[SoccerTeam] = SoccerTeam(TeamID.HOME, self._team_side_mapping, None, initial_score[0])
        """The "home" team."""

        self.away_team: Final[SoccerTeam] = SoccerTeam(TeamID.AWAY, self._team_side_mapping, None, initial_score[1])
        """The "away" team."""

    def init(self) -> bool:
        if super().init():
            self.referee.init(self)
            return True

        return False

    @property
    def ball(self) -> SoccerBall:
        """The soccer ball representation."""

        return self._ball

    @property
    def left_team(self) -> SoccerTeam:
        """The team currently playing on the left side."""

        return self.home_team if self.home_team.side == TeamSide.LEFT else self.away_team

    @property
    def right_team(self) -> SoccerTeam:
        """The team currently playing on the right side."""

        return self.home_team if self.home_team.side == TeamSide.RIGHT else self.away_team

    @property
    def side_mapping(self) -> PTeamSideMapping:
        """The team side mapping."""

        return self._team_side_mapping

    def get_team_for_agent(self, agent_id: AgentID) -> SoccerTeam:
        """Return the team corresponding to the given agent id.

        Parameter
        ---------
        agent_id: AgentID
            The agent id.
        """

        return self.home_team if agent_id.team_id == TeamID.HOME.value else self.away_team

    def get_team_for_id(self, team_id: TeamID) -> SoccerTeam:
        """Return the team corresponding to the given team id.

        Parameter
        ---------
        team_id: TeamID
            The team id.
        """

        return self.home_team if team_id == TeamID.HOME else self.away_team

    def get_team_for_side(self, side: TeamSide) -> SoccerTeam:
        """Return the team corresponding to the given team side.

        Parameter
        ---------
        side: TeamSide
            The team side.
        """

        return self.home_team if self.home_team.side == side else self.away_team

    def switch_sides(self, *, spawn: bool = True) -> None:
        """Switch the team sides.

        Parameter
        ---------
        spawn: bool, default=True
            If ``True`` all players will be re-spawned in their new own half, if ``False`` player positions are unchanged.
        """

        # switch side mapping
        self._team_side_mapping.switch_sides()

        # mirror x-position of agent spawn positions
        for agent in self.sim_agents:
            root_body = agent.spec.body(agent.root_body_name)
            root_body.pos[0] = -root_body.pos[0]

            if spawn:
                agent.drop_at(root_body.pos[0], root_body.pos[1], -pi / 2)

    @property
    def sim_objects(self) -> Iterator[SimObject]:
        return chain([self._ball], self.home_team.players.values(), self.away_team.players.values())

    @property
    def sim_agents(self) -> Iterator[SoccerAgent]:
        return chain(self.home_team.players.values(), self.away_team.players.values())

    def _create_world(self) -> Any | None:
        # load world specification
        world_spec = self.spec_provider.load_environment_spec('soccer', 'world')
        if world_spec is None:
            return None

        # load ball specification
        ball_spec = self.spec_provider.load_environment_spec('soccer', f'ball_{self.rules.ball_size}')
        if ball_spec is None:
            logger.warning('Specification for ball size "%d" not found!', self.rules.ball_size)
            return None

        # create ball representation
        self._ball = SoccerBall(ball_spec)

        # append ball to world
        frame = world_spec.worldbody.add_frame()
        frame.attach_body(ball_spec.body('ball'), '', '')

        # manipulate world to match field description
        def add_marker(name: str, x: float, y: float, z: float) -> Any:
            """Helper function for adding markers to the world."""
            world_spec.worldbody.add_site(
                name=name + '-vismarker',
                pos=(x, y, z),
            )

        field_half_x = self.field.field_dim[0] / 2
        field_half_y = self.field.field_dim[1] / 2
        field_half_z = self.field.field_dim[2] / 2

        goal_post_radius = self.field.goal_post_radius
        goal_rear_post_radius = goal_post_radius / 4
        goal_post_y = self.field.goal_dim[1] / 2 + goal_post_radius
        goal_post_height = self.field.goal_dim[2] + goal_post_radius

        goalie_area_x = field_half_x - self.field.goalie_area_dim[0]
        goalie_area_half_y = self.field.goalie_area_dim[1] / 2

        pen_area_x = field_half_x - self.field.penalty_area_dim[0]
        pen_area_half_y = self.field.penalty_area_dim[1] / 2

        line_hw = self.field.line_width / 2  # line half width

        # resize field
        world_spec.geom('pitch').size[0:3] = (field_half_x, field_half_y, field_half_z)

        # the field-pitch texture contains a 2x1 pattern, so texrepeat in x has to be divided by 2
        world_spec.material('pitch').texrepeat[0:2] = (self.field.field_stripes / 2, self.field.field_stripes * field_half_y / field_half_x)

        # resize border around the field
        min_border = self.field.min_field_border
        border_half_x = min(min_border * 2, max(min_border / 2, field_half_x * 0.1))
        border_half_y = min(min_border * 2, max(min_border / 2, field_half_y * 0.1))

        world_spec.material('lr-border').texrepeat[0:2] = (border_half_x, field_half_y)
        world_spec.material('tb-border').texrepeat[0:2] = (field_half_x + 2 * border_half_x, border_half_y)

        geom = world_spec.geom('left-border')
        geom.pos[0] = -field_half_x - border_half_x
        geom.size[0:3] = (border_half_x, field_half_y, field_half_z)

        geom = world_spec.geom('right-border')
        geom.pos[0] = field_half_x + border_half_x
        geom.size[0:3] = (border_half_x, field_half_y, field_half_z)

        geom = world_spec.geom('top-border')
        geom.pos[1] = field_half_y + border_half_y
        geom.size[0:3] = (field_half_x + 2 * border_half_x, border_half_y, field_half_z)

        geom = world_spec.geom('bottom-border')
        geom.pos[1] = -field_half_y - border_half_y
        geom.size[0:3] = (field_half_x + 2 * border_half_x, border_half_y, field_half_z)

        # add goals
        for side, x_sign in [('left', -1), ('right', 1)]:
            goal_name = f'goal-{side}'
            goal_body = world_spec.worldbody.add_body(
                name=goal_name,
                pos=(x_sign * (field_half_x - line_hw), 0, 0),
            )
            depth = x_sign * self.field.goal_dim[0]

            # vertical posts
            goal_body.add_geom(
                name=f'{goal_name}-front-left-post',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(0, -goal_post_y, goal_post_height / 2),
                size=(goal_post_radius, goal_post_height / 2, 0),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-front-right-post',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(0, goal_post_y, goal_post_height / 2),
                size=(goal_post_radius, goal_post_height / 2, 0),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-back-left-post',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(depth, -goal_post_y, goal_post_height / 2),
                size=(goal_rear_post_radius, goal_post_height / 2, 0),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-back-right-post',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(depth, goal_post_y, goal_post_height / 2),
                size=(goal_rear_post_radius, goal_post_height / 2, 0),
                material='goal-post',
            )

            # crossbars
            goal_body.add_geom(
                name=f'{goal_name}-front-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=(0, 0, goal_post_height),
                size=(goal_post_radius, goal_post_y, 0),
                quat=(0, 0, 0.7071068, 0.7071068),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-back-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=(depth, 0, goal_post_height),
                size=(goal_rear_post_radius, goal_post_y, 0),
                quat=(0, 0, 0.7071068, 0.7071068),
                material='goal-post',
            )
            # side crossbars (roof)
            goal_body.add_geom(
                name=f'{goal_name}-left-side-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(depth / 2, -goal_post_y, goal_post_height),
                size=(goal_rear_post_radius, abs(depth) / 2, 0),
                quat=(0, 0.7071068 * x_sign, 0, 0.7071068),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-right-side-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(depth / 2, goal_post_y, goal_post_height),
                size=(goal_rear_post_radius, abs(depth) / 2, 0),
                quat=(0, -0.7071068 * x_sign, 0, 0.7071068),
                material='goal-post',
            )

            # lower crossbars (ground level)
            goal_body.add_geom(
                name=f'{goal_name}-back-lower-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(depth, 0, 0),
                size=(goal_post_radius, goal_post_y, 0),
                quat=(0, 0, 0.7071068, 0.7071068),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-lower-left-side-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=(depth / 2, -goal_post_y, 0),
                size=(goal_post_radius, abs(depth) / 2, 0),
                quat=(0, 0.7071068 * x_sign, 0, 0.7071068),
                material='goal-post',
            )
            goal_body.add_geom(
                name=f'{goal_name}-lower-right-side-crossbar',
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=(depth / 2, goal_post_y, 0),
                size=(goal_post_radius, abs(depth) / 2, 0),
                quat=(0, -0.7071068 * x_sign, 0, 0.7071068),
                material='goal-post',
            )

            # nets
            goal_body.add_geom(
                name=f'{goal_name}-top-net',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(depth / 2, 0, goal_post_height),
                size=(abs(depth) / 2, goal_post_y, goal_rear_post_radius),
                material='goal-net',
            )
            goal_body.add_geom(
                name=f'{goal_name}-back-net',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(depth, 0, goal_post_height / 2),
                size=(goal_rear_post_radius, goal_post_y, goal_post_height / 2),
                material='goal-net',
            )
            goal_body.add_geom(
                name=f'{goal_name}-left-side-net',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(depth / 2, -goal_post_y, goal_post_height / 2),
                size=(abs(depth) / 2, goal_rear_post_radius, goal_post_height / 2),
                material='goal-net',
            )
            goal_body.add_geom(
                name=f'{goal_name}-right-side-net',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(depth / 2, goal_post_y, goal_post_height / 2),
                size=(abs(depth) / 2, goal_rear_post_radius, goal_post_height / 2),
                material='goal-net',
            )

        # fmt: off
        # field markers
        add_marker('l_luf', line_hw - field_half_x, field_half_y - line_hw, 0)  # L-junction: left upper field
        add_marker('l_llf', line_hw - field_half_x, line_hw - field_half_y, 0)  # L-junction: left lower field
        add_marker('l_ruf', field_half_x - line_hw, field_half_y - line_hw, 0)  # L-junction: right upper field
        add_marker('l_rlf', field_half_x - line_hw, line_hw - field_half_y, 0)  # L-junction: right lower field

        add_marker('t_cuf', 0, field_half_y - line_hw, 0)  # T-junction: center upper field
        add_marker('t_clf', 0, line_hw - field_half_y, 0)  # T-junction: center lower field

        # corner arc markers
        if self.field.corner_area_radius > 0:
            ca_radius = self.field.corner_area_radius

            add_marker('t_llcag', line_hw - field_half_x, ca_radius - field_half_y - line_hw, 0)  # T-junction: left lower corner arc goal line
            add_marker('t_llcat', ca_radius - field_half_x - line_hw, line_hw - field_half_y, 0)  # T-junction: left lower corner arc touch line
            add_marker('t_lucag', line_hw - field_half_x, field_half_y + line_hw - ca_radius, 0)  # T-junction: left upper corner arc goal line
            add_marker('t_lucat', ca_radius - field_half_x - line_hw, field_half_y - line_hw, 0)  # T-junction: left upper corner arc touch line
            add_marker('t_rlcag', field_half_x - line_hw, ca_radius - field_half_y - line_hw, 0)  # T-junction: right lower corner arc goal line
            add_marker('t_rlcat', field_half_x + line_hw - ca_radius, line_hw - field_half_y, 0)  # T-junction: right lower corner arc touch line
            add_marker('t_rucag', field_half_x - line_hw, field_half_y + line_hw - ca_radius, 0)  # T-junction: right upper corner arc goal line
            add_marker('t_rucat', field_half_x + line_hw - ca_radius, field_half_y - line_hw, 0)  # T-junction: right upper corner arc touch line

        # center circle markers
        add_marker('x_cuc', 0, self.field.center_circle_radius - line_hw, 0)  # X-junction: center upper circle
        add_marker('x_clc', 0, line_hw - self.field.center_circle_radius, 0)  # X-junction: center lower circle

        # penalty spot markers
        penalty_marker_x = field_half_x - self.field.penalty_spot_distance
        add_marker('p_lps', -penalty_marker_x, 0, 0)  # Point: left penalty spot
        add_marker('p_rps',  penalty_marker_x, 0, 0)  # Point: right penalty spot

        # add goal post markers
        add_marker('g_lup', line_hw - field_half_x,  goal_post_y, goal_post_height)  # Goal: left upper goal post
        add_marker('g_llp', line_hw - field_half_x, -goal_post_y, goal_post_height)  # Goal: left lower goal post
        add_marker('g_rup', field_half_x - line_hw,  goal_post_y, goal_post_height)  # Goal: right upper goal post
        add_marker('g_rlp', field_half_x - line_hw, -goal_post_y, goal_post_height)  # Goal: right lower goal post

        # goalie area markers
        add_marker('l_luga', -line_hw - goalie_area_x, goalie_area_half_y - line_hw, 0)  # L-junction: left upper goalie area
        add_marker('l_llga', -line_hw - goalie_area_x, line_hw - goalie_area_half_y, 0)  # L-junction: left lower goalie area
        add_marker('l_ruga',  line_hw + goalie_area_x, goalie_area_half_y - line_hw, 0)  # L-junction: right upper goalie area
        add_marker('l_rlga',  line_hw + goalie_area_x, line_hw - goalie_area_half_y, 0)  # L-junction: right lower goalie area

        add_marker('t_luga', line_hw - field_half_x, goalie_area_half_y - line_hw, 0)  # T-junction: left upper goalie area
        add_marker('t_llga', line_hw - field_half_x, line_hw - goalie_area_half_y, 0)  # T-junction: left lower goalie area
        add_marker('t_ruga', field_half_x - line_hw, goalie_area_half_y - line_hw, 0)  # T-junction: right upper goalie area
        add_marker('t_rlga', field_half_x - line_hw, line_hw - goalie_area_half_y, 0)  # T-junction: right lower goalie area

        # penalty area markers
        add_marker('l_lupa', -line_hw - pen_area_x, pen_area_half_y - line_hw, 0)  # L-junction: left upper penalty area
        add_marker('l_llpa', -line_hw - pen_area_x, line_hw - pen_area_half_y, 0)  # L-junction: left lower penalty area
        add_marker('l_rupa',  line_hw + pen_area_x, pen_area_half_y - line_hw, 0)  # L-junction: right upper penalty area
        add_marker('l_rlpa',  line_hw + pen_area_x, line_hw - pen_area_half_y, 0)  # L-junction: right lower penalty area

        add_marker('t_lupa', line_hw - field_half_x, pen_area_half_y - line_hw, 0)  # T-junction: left upper penalty area
        add_marker('t_llpa', line_hw - field_half_x, line_hw - pen_area_half_y, 0)  # T-junction: left lower penalty area
        add_marker('t_rupa', field_half_x - line_hw, pen_area_half_y - line_hw, 0)  # T-junction: right upper penalty area
        add_marker('t_rlpa', field_half_x - line_hw, line_hw - pen_area_half_y, 0)  # T-junction: right lower penalty area
        # fmt: on

        # add the (purely visual) field line markings
        self._add_field_lines(world_spec)

        return world_spec

    def _add_field_lines(self, world_spec: Any) -> None:
        """Add the visual field line markings to the given world specification.

        The lines are generated procedurally from the field description (``self.field``),
        following the layout logic of the reference ``field_plane.xml``. All generated geoms
        are purely visual (no collision: ``contype = conaffinity = 0``, ``group = 2``) and
        therefore do not alter any physical property of the pitch. Every line position and
        length is derived from the field dimensions, so the same code produces correctly
        proportioned markings for any field version defined in ``soccer_fields.py``.

        Parameter
        ---------
        world_spec: Any
            The MuJoCo world specification to which the field lines are added.
        """

        field = self.field

        field_half_x = field.field_dim[0] / 2
        field_half_y = field.field_dim[1] / 2
        line_hw = field.line_width / 2  # line half width

        def add_line(name: str, x: float, y: float, half_len_x: float, half_len_y: float, angle: float = 0.0) -> None:
            """Add a single visual line segment (thin box) to the world."""
            world_spec.worldbody.add_geom(
                name=f'line_{name}',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(x, y, 0),
                size=(half_len_x, half_len_y, _LINE_HALF_THICKNESS),
                quat=quat_from_axis_angle((0, 0, 1), angle),
                contype=0,
                conaffinity=0,
                group=2,
                material='line',
            )

        def add_corner_arc(name: str, cx: float, cy: float, start_angle: float) -> None:
            """Add lines representing a corner arc in the given segment."""
            radius = field.corner_area_radius - line_hw
            inner_radius = radius - line_hw
            n_seg = int(_CIRCLE_SEGMENTS / 4)
            seg_half_len = 1.005 * pi * radius / (n_seg * 4)  # slight overlap to close the gaps between segments
            for i in range(n_seg):
                a = start_angle + (i + 0.5) * (0.5 * pi / n_seg)
                add_line(f'{name}-{i:02d}', cx + inner_radius * cos(a), cy + inner_radius * sin(a), line_hw, seg_half_len, a)

        def add_spot(name: str, x: float, y: float) -> None:
            """Add a small visual disc (penalty / center spot) to the world."""
            world_spec.worldbody.add_geom(
                name=f'line-{name}',
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=(x, y, 0),
                size=(field.line_width, _LINE_HALF_THICKNESS, 0),
                contype=0,
                conaffinity=0,
                group=2,
                material='line',
            )

        # outer boundary lines
        add_line('boundary-top', 0, field_half_y - line_hw, field_half_x, line_hw)
        add_line('boundary-bottom', 0, line_hw - field_half_y, field_half_x, line_hw)
        add_line('boundary-left', line_hw - field_half_x, 0, line_hw, field_half_y)
        add_line('boundary-right', field_half_x - line_hw, 0, line_hw, field_half_y)

        # halfway (center) line
        add_line('center', 0, 0, line_hw, field_half_y)

        # corner arcs
        if field.corner_area_radius > 0:
            add_corner_arc('llca', line_hw - field_half_x, line_hw - field_half_y, 0)  # left lower corner arc
            add_corner_arc('rlca', field_half_x - line_hw, line_hw - field_half_y, pi / 2)  # right lower corner arc
            add_corner_arc('ruca', field_half_x - line_hw, field_half_y - line_hw, pi)  # right upper corner arc
            add_corner_arc('luca', line_hw - field_half_x, field_half_y - line_hw, 3 * pi / 2)  # left upper corner arc

        # center spot
        add_spot('center-spot', 0, 0)

        # center circle (approximated by equally spaced box segments)
        radius = field.center_circle_radius
        inner_radius = radius - line_hw
        n_seg = _CIRCLE_SEGMENTS
        seg_half_len = 1.005 * pi * radius / n_seg  # slight overlap to close the gaps between segments
        for i in range(n_seg):
            a = i * (2 * pi / n_seg)
            add_line(f'cc-{i:02d}', inner_radius * cos(a), inner_radius * sin(a), line_hw, seg_half_len, a)

        # per-side markings: goalie area, penalty area (optional) and penalty spot
        for side, x_sign in (('left', -1), ('right', 1)):
            # goalie area
            ga_depth = field.goalie_area_dim[0]
            ga_half_y = field.goalie_area_dim[1] / 2
            add_line(f'goalie-area-{side}-front', x_sign * (field_half_x - ga_depth + line_hw), 0, line_hw, ga_half_y)
            add_line(f'goalie-area-{side}-top', x_sign * (field_half_x - ga_depth / 2), ga_half_y - line_hw, ga_depth / 2, line_hw)
            add_line(f'goalie-area-{side}-bottom', x_sign * (field_half_x - ga_depth / 2), line_hw - ga_half_y, ga_depth / 2, line_hw)

            # penalty area
            pa_depth = field.penalty_area_dim[0]
            pa_half_y = field.penalty_area_dim[1] / 2
            add_line(f'penalty-area-{side}-front', x_sign * (field_half_x - pa_depth + line_hw), 0, line_hw, pa_half_y)
            add_line(f'penalty-area-{side}-top', x_sign * (field_half_x - pa_depth / 2), pa_half_y - line_hw, pa_depth / 2, line_hw)
            add_line(f'penalty-area-{side}-bottom', x_sign * (field_half_x - pa_depth / 2), line_hw - pa_half_y, pa_depth / 2, line_hw)

            # penalty spot
            add_spot(f'penalty-spot-{side}', x_sign * (field_half_x - field.penalty_spot_distance), 0)

    def add_players(self, params: Sequence[PAgentParameter]) -> list[SoccerAgent | None]:
        """Try adding player representations for the given list of agent params.

        Parameter
        ---------
        params: Sequence[PAgentParameter]
            The list of parameter for which to add agents.
        """

        # add agents
        sim_agents = [self._add_player(p) for p in params]

        # recompile spec in case new agents got added
        self._recompile()

        return sim_agents

    def _add_player(self, params: PAgentParameter) -> SoccerAgent | None:
        """Try to add an players with the given parameter.

        Parameter
        ---------
        params: PAgentParameter
            The agent parameter.
        """

        # try to load the robot model requested by the agent
        robot_spec = self.spec_provider.load_robot_spec(params.model_name)
        if robot_spec is None:
            # failed to load the requested model --> report failure
            return None

        # check player number
        if params.player_no > self.rules.max_player_no:
            # player number is out of range --> report failure
            return None

        # fetch team for agent
        team = self.home_team
        if self.home_team.name == params.team_name:
            team = self.home_team
        elif self.away_team.name == params.team_name:
            team = self.away_team
        elif self.home_team.name is None:
            self.home_team.name = params.team_name
            team = self.home_team
        elif self.away_team.name is None:
            self.away_team.name = params.team_name
            team = self.away_team
        else:
            # player could not be assigned to a participating team --> report failure
            return None

        # check if a player with the same player number of the agent is already present in the game
        if params.player_no in team.players:
            # a player with the given player number already exists in the given team --> report failure
            return None

        # check if the new player would exceed the maximum number of allowed players per team
        if len(team.players) >= self.rules.max_team_size:
            # adding the player would violate the maximum number of allowed players for the given team --> report failure
            return None

        # construct agent ID
        agent_id = AgentID(team.team_id.value, params.player_no)

        # fetch / create persistent player information
        player_info = team.player_infos.get(params.player_no)
        if player_info is None:
            # append new player information to team
            player_info = SoccerAgentInfo(agent_id, params.team_name, params.model_name)
            team.player_infos[params.player_no] = player_info
        elif player_info.model_name != params.model_name:
            # a player with a different robot model has been connected before --> report failure
            return None

        # append new player to team
        player = SoccerAgent(player_info, robot_spec, self)
        team.players[params.player_no] = player

        # set team color and spawn position
        team_rgba = [0, 0, 1, 1] if team.team_id == TeamID.HOME else [1, 0, 0, 1]
        robot_spec.material('team').rgba = team_rgba

        # add a jersey number badge if the robot model has a 'jersey' placeholder site
        self._apply_jersey_number(robot_spec, params.player_no, team_rgba)

        x_sign = -1 if team.side == TeamSide.LEFT else 1
        root_body = robot_spec.body('torso')
        root_body.pos[0] = x_sign * (2 * agent_id.player_no + 1)
        root_body.pos[1] = (self.field.field_dim[1] / 2) + self.field.min_field_border
        root_body.quat[0:4] = quat_from_axis_angle((0, 0, 1), -pi / 2)

        logger.debug('Spawn team #%d player #%02d @ (%.3f %.3f)', agent_id.team_id, agent_id.player_no, root_body.pos[0], root_body.pos[1])

        # append robot to simulation
        self._attach_agent(player)

        logger.info('Player %s #%d joined the game.', params.team_name, params.player_no)

        return player

    def _apply_jersey_number(self, robot_spec: Any, player_no: int, team_rgba: Sequence[float]) -> None:
        """Add jersey number badges to the given robot spec.

        For every placeholder ``site`` on the robot whose name starts with
        ``jersey`` (e.g. ``jersey``, ``jersey-front``), this method generates
        a player number texture, registers a corresponding material, and
        replaces the site with a thin textured box geom at the same pose.
        Robots that do not declare any ``jersey`` site are left untouched.

        Parameter
        ---------
        robot_spec: Any
            The MuJoCo model specification of the robot (already team-colored).

        player_no: int
            The player number to render onto the jersey.

        team_rgba: Sequence[float]
            The team color as ``[r, g, b, a]`` in 0-1 range, used as the
            background of the jersey badge.
        """

        # locate placeholder sites (skip silently if the robot has none)
        jersey_sites = [s for s in robot_spec.sites if s.name == 'jersey' or s.name.startswith('jersey-')]
        if not jersey_sites:
            return

        # render texture: digits on team-colored background
        bg_rgb = (
            int(round(team_rgba[0] * 255)),
            int(round(team_rgba[1] * 255)),
            int(round(team_rgba[2] * 255)),
        )
        # pick a fg color with reasonable contrast against the team color
        luminance = 0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]
        fg_rgb = (0, 0, 0) if luminance > 140 else (255, 255, 255)

        tex_w = tex_h = 128
        tex_data = render_jersey_texture(player_no, fg_rgb=fg_rgb, bg_rgb=bg_rgb, width=tex_w, height=tex_h)
        img = np.frombuffer(tex_data, dtype=np.uint8).reshape(tex_h, tex_w, 3)
        rotated_bytes = np.rot90(img, k=-1).copy().tobytes()
        # Replicate the image on all 6 cube faces (stacked vertically: data is 6*H rows tall)
        cube_data = rotated_bytes * 6

        # register texture and material on the robot spec
        tex = robot_spec.add_texture()
        tex.name = 'jersey_tex'
        tex.type = mujoco.mjtTexture.mjTEXTURE_CUBE
        tex.nchannel = 3
        tex.width = tex_w
        tex.height = tex_h * 6
        tex.data = cube_data

        mat = robot_spec.add_material()
        mat.name = 'jersey_mat'
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'jersey_tex'
        try:
            team_mat = robot_spec.material('team')
            mat.specular = team_mat.specular
            mat.shininess = team_mat.shininess
            mat.reflectance = team_mat.reflectance
            mat.emission = team_mat.emission
        except (KeyError, ValueError):
            pass

        # add a thin textured box geom on the torso at each placeholder pose
        torso = robot_spec.body('torso')
        for site in jersey_sites:
            geom = torso.add_geom()
            geom.name = site.name
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.pos = site.pos
            geom.quat = site.quat
            geom.size = site.size
            geom.material = 'jersey_mat'
            geom.contype = 0
            geom.conaffinity = 0
            geom.group = 2
            # remove the placeholder site
            robot_spec.delete(site)

    def remove_players(self, players: Sequence[SoccerAgent]) -> None:
        """Remove the given list of players.

        Parameter
        ---------
        players: Sequence[SoccerAgent]
            The list of player instances to remove.
        """

        if players:
            for agent in players:
                self._remove_player(agent)

            self._recompile()

    def _remove_player(self, player: SoccerAgent) -> None:
        """Remove the given player instance.

        Parameter
        ---------
        player: SoccerAgent
            The player to remove.
        """

        # remove agent model from simulation
        self._detach_agent(player)

        # remove agent from game
        team_id = TeamID.from_id(player.agent_id.team_id)
        if team_id is not None:
            with contextlib.suppress(KeyError):
                del self.get_team_for_id(team_id).players[player.agent_id.player_no]

        logger.info('Player %s left the game.', player)

    def _post_step(self, monitor_commands: Sequence[MonitorCommand]) -> None:
        # forward to parent
        super()._post_step(monitor_commands)

        # referee game
        self.referee.referee()

    def _generate_game_state_perception(self) -> Perception:
        kicking_team = None if self.state.kicking_team is None else self.get_team_for_side(self.state.kicking_team).name

        return GameStatePerception(
            stopped=self.state.stopped,
            game_phase=self.state.phase.value,
            state=self.state.state.value,
            set_play=None if self.state.set_play in {SetPlay.NONE, SetPlay.KICK_OFF} else self.state.set_play.value,
            kicking_team=kicking_team,
            remaining_time=0 if self.referee.play_timer is None else ceil(self.referee.play_timer.remaining),
            secondary_time=0 if self.referee.secondary_timer is None else ceil(self.referee.secondary_timer.remaining),
            team1=self._generate_team_info(self.home_team),
            team2=self._generate_team_info(self.away_team),
        )

    def _generate_team_info(self, team: SoccerTeam) -> TeamInfo:
        """Helper function for generating team information."""

        return TeamInfo(
            team_name=team.name or '<HOME>',
            goalkeeper=team.goalkeeper,
            score=team.score,
            penalty_shot=team.penalty_shots,
            single_shots=team.single_shots,
            message_budget=10000,
            players=[
                RobotInfo(
                    player_no=player_no,
                    penalty=None if player_state.penalty == Penalty.NONE else player_state.penalty.value,
                    secs_till_unpenalized=0 if player_state.penalty_timer is None else max(0, ceil(player_state.penalty_timer.remaining)),
                    cautions=player_state.cautions,
                )
                for player_no, player_state in team.player_infos.items()
            ],
        )

    def generate_state_information(self) -> list[SimStateInformation]:
        state_info = super().generate_state_information()

        state_info.insert(
            0,
            SoccerGameInformation(
                left_team=self.home_team.name or '<HOME>',
                right_team=self.away_team.name or '<AWAY>',
                left_score=self.home_team.score,
                right_score=self.away_team.score,
                play_time=self.state.play_time,
                play_mode=f'{self.state.stopped!s} | {self.state.phase.value!s} | {self.state.state.value!s} | {self.state.set_play.value!s} | {0 if self.referee.play_timer is None else self.referee.play_timer.remaining:.2f} | {0 if self.referee.primary_timer is None else self.referee.primary_timer.remaining:.2f} | {0 if self.referee.secondary_timer is None else self.referee.secondary_timer.remaining:.2f}',
            ),
        )

        if self._frame_id == 0:
            state_info.insert(0, SoccerEnvironmentInformation(self.field, self.rules))

        return state_info

    def beam_agent(self, actuator_name: str, beam_pose: tuple[float, float, float]) -> None:
        """Perform a beam action for the agent posing the given effector.

        Parameter
        ---------
        actuator_name: str
            The name of the beam actuator.

        beam_pose: tuple[float, float, float]
            The desired 2D beam pose (x, y, theta).
            Theta is given in radians.
        """

        # check if agents are allowed to beam
        if not self.referee.is_beaming_allowed():
            return

        # fetch agent id
        agent_id = AgentID.from_prefixed_name(actuator_name)
        if agent_id is None:
            return

        team_id = TeamID.from_id(agent_id.team_id)
        if team_id is None:
            msg = 'Invalid team!'
            raise ValueError(msg)

        team = self.get_team_for_id(team_id)
        player = team.players.get(agent_id.player_no)
        if player is None:
            return

        side_factor = -1 if team.side == TeamSide.LEFT else 1
        theta_shift = 0 if team.side == TeamSide.LEFT else pi

        x = abs(beam_pose[0]) * side_factor
        y = beam_pose[1]
        theta = beam_pose[2] + theta_shift

        logger.debug('Beam team #%d player #%02d to (%.3f, %.3f, %.3f)', agent_id.team_id, agent_id.player_no, x, y, degrees(theta))

        player.drop_at(x, y, theta)

    def request_kick_off(self, team: str) -> None:
        """Instruct kickoff for the given team.

        Parameter
        ---------
        team: str
            The name of the team or the team side ("left" or "right") for which to give the kick off.
        """

        side = TeamSide.from_id(team) or TeamSide.LEFT
        if team == self.home_team.name:
            side = self.home_team.side
        elif team == self.away_team.name:
            side = self.away_team.side

        KickOffCommand(side).execute(self.referee)

    def request_drop_ball(self, pos: tuple[float, float] | None = None) -> None:
        """Drop the ball at the specified position and instruct the normal progressing of the game.

        Parameter
        ---------
        pos: tuple[float, float] | None, default=None
            The position at which to drop the ball or none, to drop it at its current location.
        """

        # self.referee.drop_ball(pos)

    def request_place_ball(
        self,
        pos: tuple[float, float, float],
        vel: tuple[float, float, float] | None = None,
    ) -> None:
        """Place the ball at the specified position.

        Parameter
        ---------
        pos: tuple[float, float, float]
            The position at which to place the ball.

        vel: tuple[float, float, float] | None, default=None
            The ball velocity.
        """

        self._ball.place_at(pos, vel=vel)

    def request_place_player(
        self,
        player_id: int,
        team: str,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Place the specified player at the specified position.

        Parameter
        ---------
        player_id: int
            The unique id of the player in its team.

        team: str
            The name of the team the player belongs to, the team side ("left" or "right") or the team identifier ("home" or "away").

        pos: tuple[float, float, float]
            The position at which to place the player.

        quat: tuple[float, float, float, float] | None, default=None
            The 3D rotation quaternion of the torso.
        """

        # check if team exists
        if team == self.home_team.name:
            team_id = TeamID.HOME
        elif team == self.away_team.name:
            team_id = TeamID.AWAY
        elif team.lower() == 'left':
            team_id = self.get_team_for_side(TeamSide.LEFT).team_id
        elif team.lower() == 'right':
            team_id = self.get_team_for_side(TeamSide.RIGHT).team_id
        elif team.lower() == 'home':
            team_id = TeamID.HOME
        elif team.lower() == 'away':
            team_id = TeamID.AWAY
        else:
            logger.warning('Team %s does not exist!', team)
            return

        # check if player exists
        player = self.get_team_for_id(team_id).players.get(player_id)
        if player is not None:
            player.place_at(pos, quat)
            player.init_joints()
        else:
            logger.warning('Player %d of team %s does not exist!', player_id, team)
