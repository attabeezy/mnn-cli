"""Ship the trimmed MNN source inside built wheels, so an installed `mnn` builds without this repo.

Editable installs skip it: they read vendor/mnn straight from the checkout (see mnn_cli.paths.bundled_mnn_src),
so a copy would only waste space and go stale on every sync.
"""

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class VendorMnnHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if version == "standard":
            build_data["force_include"]["vendor/mnn"] = "mnn_cli/_vendor/mnn"
