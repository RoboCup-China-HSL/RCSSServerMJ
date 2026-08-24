from typing import TYPE_CHECKING

from rcsssmj.games.soccer.soccer_states import GamePhase, GameState, SetPlay

if TYPE_CHECKING:
    from rcsssmj.games.teams import TeamSide


class SoccerState:
    """The soccer game state."""

    def __init__(
        self,
        phase: GamePhase = GamePhase.FIRST_HALF,
        play_time: float = 0.0,
    ) -> None:
        """Construct a new soccer game state.

        Parameter
        ---------
        phase: GamePhase, default=GamePhase.FIRST_HALF
            The initial game phase (first half, second half, etc.).

        play_time: float, default=0.0
            The initial play time in seconds.
        """

        self.stopped: bool = False
        """Game stop flag."""

        self.phase: GamePhase = phase
        """The current soccer game phase (first half, second half, etc.)."""

        self.state: GameState = GameState.INITIAL
        """The current game state."""

        self.set_play: SetPlay = SetPlay.NONE
        """The currently active set play."""

        self.kicking_team: TeamSide | None = None
        """The side taking the current set play (the side taking kick-off, throw-in, etc.)"""

        self._play_time_ms: int = int(play_time * 1000)
        """The current play time in milliseconds (to circumvent accumulation errors)."""

        self._play_time: float = play_time
        """The current play time in seconds."""

    def reset(
        self,
        phase: GamePhase = GamePhase.FIRST_HALF,
        play_time: float = 0.0,
    ) -> None:
        """Reinitialize game state.

        Parameter
        ---------
        phase: GamePhase, default=GamePhase.FIRST_HALF
            The initial game phase (first half, second half, etc.).

        play_time: float, default=0.0
            The initial play time in seconds.
        """

        self.stopped = False
        self.phase = phase
        self.state = GameState.INITIAL
        self.set_play = SetPlay.NONE
        self.kicking_team = None
        self._play_time_ms = int(0.5 + play_time * 1000)
        self._play_time = self._play_time_ms / 1000.0

    @property
    def play_time(self) -> float:
        """The current play time."""

        return self._play_time

    def progress_play_time(self, dt: float) -> None:
        """Progress the play time about the given time delta.

        Parameter
        ---------
        dt: float
            The time delta to progress the play time.
        """

        self._play_time_ms += int(0.5 + dt * 1000)
        self._play_time = self._play_time_ms / 1000.0
