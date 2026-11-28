"""Restricted unpickler for Physion++ TDW pkl files (only numpy array/scalar reconstruction allowed).
Run any script importing this with `python -I` from a cwd that contains no .py files."""
import pickle

_ALLOWED = {
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'), ('builtins', 'bytes'),
    ('builtins', 'str'), ('builtins', 'int'), ('builtins', 'float'), ('builtins', 'bool'),
    ('builtins', 'list'), ('builtins', 'dict'), ('builtins', 'tuple'), ('builtins', 'set'), ('builtins', 'complex'),
    ('_codecs', 'encode'), ('collections', 'OrderedDict'),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def load(path):
    with open(path, 'rb') as f:
        return SafeUnpickler(f).load()
