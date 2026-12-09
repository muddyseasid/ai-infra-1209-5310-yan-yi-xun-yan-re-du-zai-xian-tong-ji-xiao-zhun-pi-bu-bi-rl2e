"""Calibrated ticket CVR scoring, versioned city/shared calibration, OOD rejection, ECE metrics."""

from .calibration_contracts import (
    CALIBRATION_ALLOWED_STATUS,
    CALIBRATION_PAD_STATUS,
    CALIBRATION_WITHDRAWN_STATUS,
    SCOPE_INDEPENDENT,
    SCOPE_POLICY_BASELINE,
    SCOPE_SHARED,
    SHARED_SCOPE_KEY,
    CalibrationArbitration,
    CalibrationFitResult,
    CalibrationObservation,
    CalibrationPublishResult,
    CalibrationSnapshot,
    ObservationIngestResult,
)
from .calibration_registry import CalibrationRegistryService
from .contracts import (
    CalibrationEvalResult,
    ShowCVRRequest,
    ShowCVRResponse,
    ShowCVRScore,
)
from .service import TicketCVRScorerService

__all__ = [
    "CALIBRATION_ALLOWED_STATUS",
    "CALIBRATION_PAD_STATUS",
    "CALIBRATION_WITHDRAWN_STATUS",
    "SCOPE_INDEPENDENT",
    "SCOPE_POLICY_BASELINE",
    "SCOPE_SHARED",
    "SHARED_SCOPE_KEY",
    "CalibrationArbitration",
    "CalibrationEvalResult",
    "CalibrationFitResult",
    "CalibrationObservation",
    "CalibrationPublishResult",
    "CalibrationRegistryService",
    "CalibrationSnapshot",
    "ObservationIngestResult",
    "ShowCVRRequest",
    "ShowCVRResponse",
    "ShowCVRScore",
    "TicketCVRScorerService",
]
