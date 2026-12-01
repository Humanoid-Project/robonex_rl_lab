import importlib
import importlib.abc
import importlib.util
import sys

_ALIASES = (
    ("robonex_walking.tasks.manager_based.robonex_walking", "robonex_rl_lab.tasks.locomotion"),
    ("robonex_walking.tasks.manager_based", "robonex_rl_lab.tasks"),
    ("robonex_walking", "robonex_rl_lab"),
)


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self.spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        for old, new in _ALIASES:
            if name == old or name.startswith(old + "."):
                return importlib.util.spec_from_loader(name, _AliasLoader(new + name[len(old):]))
        return None


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
