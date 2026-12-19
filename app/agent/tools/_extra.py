"""Feature tool modules, discovered so a new tool is a new file, not a shared edit.

Every module of `app.agent.tools` whose name does not start with "_" and that is not a
core module (artwork, room, visualize, decor) is a feature module. Each may export:

  def tools() -> list          # its tools; empty when its own flag is off
  STEP_LABELS: dict            # tool name -> the step row label (steps.TOOL_LABELS)
  SELF_REPORTING: set          # tool names that report their own rows (steps.SELF_REPORTING)

A feature module imports ToolSteps from app.agent.steps; steps reads the labels here
lazily, so there is no import cycle.

A broken feature module never takes the app down: a module that fails to import, or whose
tools() raises, is logged by name and skipped. A feature tool whose name is already taken
(a core tool or an earlier module's) is logged and skipped, and a core step label always
wins over a feature module's.
"""
import functools
import importlib
import logging
import os
import pkgutil

_PACKAGE = "app.agent.tools"
_CORE = frozenset({"artwork", "room", "visualize", "decor"})

logger = logging.getLogger(__name__)


def _wanted(name: str) -> bool:
    return not name.startswith("_") and name not in _CORE


def _import(name: str):
    try:
        return importlib.import_module(f"{_PACKAGE}.{name}")
    except Exception:
        logger.warning("feature tool module %s failed to import", name)
        return None


@functools.lru_cache(maxsize=1)
def _discover() -> tuple:
    here = [os.path.dirname(__file__)]
    names = sorted(i.name for i in pkgutil.iter_modules(here) if _wanted(i.name))
    return tuple(m for m in (_import(n) for n in names) if m is not None)


def _modules() -> tuple:
    """The feature tool modules, sorted by name. Tests replace this."""
    return _discover()


def _name(module) -> str:
    return module.__name__.rsplit(".", 1)[-1]


def extra_tools(taken=()) -> list:
    """Each feature module's tools. `taken` is the names already bound (the core tools):
    a tool whose name is taken, here or by an earlier module, is logged and skipped."""
    out, names = [], set(taken)
    for module in _modules():
        make = getattr(module, "tools", None)
        if make is None:
            continue
        try:
            made = list(make() or [])
        except Exception:
            logger.warning("feature tool module %s failed: tools()", _name(module))
            continue
        for tool in made:
            name = getattr(tool, "name", None)
            if not isinstance(name, str) or not name or name in names:
                logger.warning("feature tool module %s: tool name taken or missing",
                               _name(module))
                continue
            names.add(name)
            out.append(tool)
    return out


def step_labels() -> dict:
    out = {}
    for module in _modules():
        labels = getattr(module, "STEP_LABELS", None) or {}
        if isinstance(labels, dict):
            out.update(labels)
        else:
            logger.warning("feature tool module %s: STEP_LABELS is not a dict", _name(module))
    return out


def self_reporting() -> set:
    out = set()
    for module in _modules():
        names = getattr(module, "SELF_REPORTING", None) or ()
        if isinstance(names, (set, frozenset, list, tuple)):
            out.update(names)
        else:
            logger.warning("feature tool module %s: SELF_REPORTING is not a set", _name(module))
    return out
