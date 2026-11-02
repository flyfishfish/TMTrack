from ._common import _BaseFilter
from typing import Sequence


class NameSelector(_BaseFilter):
    def __init__(self, names: Sequence[str]):
        assert names is not None
        self.names = names
