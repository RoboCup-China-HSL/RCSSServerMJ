from typing import Final, Generic, TypeVar


class Timer:
    """Simple timer class."""

    def __init__(self, duration: float):
        """Construct a new timer.

        Parameter
        ---------
        duration: float
            The initial timer duration.
        """

        self.duration: Final[float] = duration
        """The (initial) timer duration."""

        self._remaining: float = duration
        """The remaining time."""

    @property
    def remaining(self) -> float:
        """The remaining time."""

        return self._remaining

    def reset(self) -> None:
        """Reset the timer to its initial duration."""

        self._remaining = self.duration

    def tick(self, dt: float) -> bool:
        """Progress timer.

        Parameter
        ---------
        df: float
            The time delta to progress the timer.

        Returns
        -------
        expired: bool
            ``True`` if the timer expired, ``False`` otherwise.
        """

        self._remaining -= dt

        return self._remaining < 0

    def is_expired(self) -> bool:
        """Check if the timer reached zero.

        Returns
        -------
        expired: bool
            ``True`` if the timer expired, ``False`` otherwise.
        """

        return self._remaining < 0


TC = TypeVar('TC')


class CommandTimer(Timer, Generic[TC]):
    """Timer class for time related command triggers."""

    def __init__(
        self,
        duration: float,
        cmd: TC,
    ):
        """Construct a new command timer.

        Parameter
        ---------
        duration: float
            The initial timer duration.

        cmd: TC
            The command that should be executed when the timer expired (reached zero).
        """

        super().__init__(duration)

        self.cmd: Final[TC] = cmd
        """The command to execute when the timer expired (reached zero)."""
