"""build_core(core=None) — the workspace core.

Cross-repo convention: compose the cores of imported repos (inheriting
their registered processes/types), then register THIS repo's own types,
processes, and composites — so a downstream importer gets everything by
calling this build_core.

The process registrar is normally provided by viva-superpowers (the
investigation framework). That dependency is OPTIONAL: when viva-superpowers
is not installed, a self-contained fallback registers this package's own
process/step classes, so `import viva_expressions` and build_core() work
standalone with only the lean compute dependencies.
"""
import importlib
import pkgutil
from types import ModuleType

from process_bigraph import allocate_core

try:
    from viva_superpowers.core_compose import register_package_processes
except ImportError:  # viva-superpowers not installed — use the local fallback.
    def register_package_processes(core, package, *, recurse: bool = False) -> int:
        """Minimal standalone equivalent of viva_superpowers' registrar.

        Register every process-bigraph-native Process/Step class *defined in*
        the given module (a leaf module like "viva_expressions.processes") into
        ``core``, keyed by class name. Best-effort and idempotent: a class that
        fails to register is skipped, never fatal. Mirrors the leaf-module
        behavior build_core relies on (a package with ``__path__`` enumerates
        its top-level modules; subpackages need ``recurse=True``).
        """
        import process_bigraph as _pb

        def _register_module(mod) -> int:
            n = 0
            for name, obj in vars(mod).items():
                if not (isinstance(obj, type) and obj.__module__ == mod.__name__):
                    continue
                if obj in (_pb.Process, _pb.Step) or not issubclass(obj, (_pb.Process, _pb.Step)):
                    continue
                try:
                    core.register_link(name, obj)
                    n += 1
                except Exception:
                    continue
            return n

        if isinstance(package, ModuleType):
            pkg = package
        else:
            try:
                pkg = importlib.import_module(package)
            except Exception:
                return 0

        pkg_path = getattr(pkg, "__path__", None)
        if not pkg_path:
            return _register_module(pkg)

        total = 0
        for modinfo in pkgutil.iter_modules(pkg_path):
            if modinfo.ispkg and not recurse:
                continue
            try:
                mod = importlib.import_module(f"{pkg.__name__}.{modinfo.name}")
            except Exception:
                continue
            total += _register_module(mod)
        return total


def build_core(core=None):
    core = core if core is not None else allocate_core()
    # Register THIS repo's own process/step classes (OdeProcess,
    # MathExpressionStep) as first-class, browsable Registry entries; a
    # composite that instantiates a process directly does NOT auto-register
    # it by name, and an editable install is invisible to allocate_core().
    register_package_processes(core, "viva_expressions.processes")
    return core
