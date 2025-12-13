from slcascore.storage.events import EventStorage
from slcascore.storage.diagnostics import DiagnosticsStorage
from slcascore.storage.cascades import CascadeStorage

def storage_factory():
    """
    Produce a clean storage bundle for each simulation path.
    """
    return {
        "events": EventStorage(),
        "diagnostics": DiagnosticsStorage(),
        "cascades": CascadeStorage(),
    }
