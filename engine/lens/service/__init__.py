"""Local service package.

Import `create_app` from here, not from `lens.service.api`, so the wiring point
stays stable if the app is split into routers later.
"""

from lens.service.api import create_app

__all__ = ["create_app"]
