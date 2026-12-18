"""Collect HTST spectra and pair them in request order."""

from concurrent.futures import Future
from typing import cast

from pykmc._core.result import Err, ErrorInfo, Ok, Result

from .errors import PrefactorError
from .modes import Spectrum, minimum_error, saddle_error, vineyard_thz


def _failure(context: str, exc: Exception) -> ErrorInfo:
    message = f"{context}: {type(exc).__name__}: {exc}"
    return ErrorInfo(type=PrefactorError.ENGINE_FAILURE, message=message)


def _collect(
    job: Future[Result[Spectrum, ErrorInfo]] | ErrorInfo,
) -> Result[Spectrum, ErrorInfo]:
    if isinstance(job, ErrorInfo):
        return Err(job)
    try:
        result = job.result()
        if isinstance(result, Ok):
            if not isinstance(result.ok_value(), Spectrum):
                raise TypeError(
                    f"expected Spectrum, got {type(result.ok_value()).__name__}"
                )
        elif isinstance(result, Err):
            if not isinstance(result.err_value(), ErrorInfo):
                raise TypeError(
                    f"expected ErrorInfo, got {type(result.err_value()).__name__}"
                )
        else:
            raise TypeError(f"unexpected spectrum result: {type(result).__name__}")
        return result
    except Exception as exc:
        return Err(_failure("HTST job failed", exc))


def _prefactor(
    saddle: Result[Spectrum, ErrorInfo], minimum: Result[Spectrum, ErrorInfo]
) -> Result[float, ErrorInfo]:
    """Validate the shared saddle first, then this direction's minimum."""
    if isinstance(saddle, Err):
        return cast(Err[ErrorInfo], saddle)
    error = saddle_error(saddle.ok_value())
    if error is not None:
        return Err(error)
    if isinstance(minimum, Err):
        return cast(Err[ErrorInfo], minimum)
    error = minimum_error(minimum.ok_value())
    if error is not None:
        return Err(error)
    return vineyard_thz(minimum.ok_value(), saddle.ok_value())
