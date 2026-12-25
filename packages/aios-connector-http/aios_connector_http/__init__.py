"""Runtime-container SDK for aios connectors.

One container hosts N connections of one ``connector`` *type*; the
:class:`HttpConnector` base class handles discovery, secrets, tool
dispatch, and inbound emission against the runtime-scoped routes
introduced in #328 PR 5.  Built on the typed :mod:`aios_sdk` workspace
package; clients reach for ``aios_sdk._generated.api.*`` directly when
they need an operation not exposed at the base-class level.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._exports import *  # noqa: F403
else:

    def __getattr__(name: str) -> object:
        # Not imported with the package: every connector image's health check runs
        # ``python -m aios_connector_http.healthcheck`` every ten seconds, and loading
        # the runner and the SDK first cost it over a second of CPU each time.
        exports = import_module("._exports", __name__)
        # Importing those bound the submodules here, so ``name`` may be one of them.
        return globals()[name] if name in globals() else getattr(exports, name)
