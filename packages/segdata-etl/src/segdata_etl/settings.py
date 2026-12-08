"""Kedro project settings: the provenance hook and the config environments."""

from segdata_etl.hooks import ProvenanceHooks

HOOKS = (ProvenanceHooks(),)

CONFIG_LOADER_ARGS = {"base_env": "base", "default_run_env": "local"}
