"""Prompt renderers.

The same underlying task can be rendered for very different consumers: a model
trained from scratch wants raw index tokens, while a pretrained LLM needs the
permutations written out, because the index labels are arbitrary to it.

``parse_answer`` returns an element **index**, which is what makes cycle
notation scorable: parse the string to a permutation, then look it up. ``(0 1 2)``
and ``(1 2 0)`` resolve to the same index, so canonicalisation falls out of the
interface rather than needing extra machinery.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, TypeVar, runtime_checkable

from gdg.bench.errors import RendererError
from gdg.bench.registry import GroupSpec

__all__ = [
    "Elements",
    "Renderer",
    "available_renderers",
    "get_renderer",
    "register_renderer",
]

Elements = Mapping[int, tuple[int, ...]]


@runtime_checkable
class Renderer(Protocol):
    """Renders composition tasks to text and parses answers back."""

    name: str

    def render_prompt(self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements) -> str:
        """Render the question shown to a model."""
        ...

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        """Render the reference answer."""
        ...

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        """Parse model output into an element index, or None if unparseable."""
        ...


# Bounding the decorator's type variable by Renderer is what makes registration
# type-safe: a class that does not satisfy the Protocol is rejected statically,
# rather than being patched into shape at registration time.
RendererT = TypeVar("RendererT", bound=Renderer)

_REGISTRY: dict[str, Renderer] = {}


def register_renderer(name: str) -> Callable[[type[RendererT]], type[RendererT]]:
    """Register a renderer class under ``name``.

    Args:
        name: Public renderer name used by ``--renderer``.

    Returns:
        A class decorator that instantiates and registers the class, and returns
        the class unchanged.

    Raises:
        RendererError: If the class's own ``name`` disagrees with ``name``. The
            two are recorded separately, and a sweep manifest records
            ``renderer.name``, so a silent disagreement would mislabel every
            task file it produced.
    """

    def decorate(cls: type[RendererT]) -> type[RendererT]:
        instance = cls()
        if instance.name != name:
            raise RendererError(
                f"renderer {cls.__name__} is registered as {name!r} but names "
                f"itself {instance.name!r}"
            )
        _REGISTRY[name] = instance
        return cls

    return decorate


def get_renderer(name: str) -> Renderer:
    """Look up a registered renderer.

    Args:
        name: Renderer name.

    Returns:
        The renderer instance.

    Raises:
        RendererError: If no renderer is registered under that name.
    """
    _load_builtin_renderers()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise RendererError(
            f"unknown renderer {name!r}; available: {', '.join(sorted(_REGISTRY))}"
        ) from None


def available_renderers() -> list[str]:
    """List registered renderer names, sorted."""
    _load_builtin_renderers()
    return sorted(_REGISTRY)


def _load_builtin_renderers() -> None:
    """Import the built-in renderer modules so they self-register."""
    from gdg.bench.render import cycle, index, inline  # noqa: F401
