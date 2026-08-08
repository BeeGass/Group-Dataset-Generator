"""Tests for the renderer registry and the index renderer.

``gdg.bench.render.index`` is deliberately not imported at module scope. The
registry populates itself lazily, and importing the renderer module here would
register it as an import side effect, so every lookup below would pass even with
``_load_builtin_renderers`` gutted.
"""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from gdg.bench import registry
from gdg.bench.errors import RendererError
from gdg.bench.groups import build_elements
from gdg.bench.registry import GroupSpec
from gdg.bench.render import (
    Elements,
    Renderer,
    available_renderers,
    get_renderer,
    register_renderer,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Registration-failure tests assert that nothing was registered afterwards, so
# the name they attempt must be one no real renderer will ever claim. Using a
# planned name such as "cycle" or "inline" turns those assertions into a
# time bomb that fires when that renderer lands. Keep this fictional.
_NEVER_A_RENDERER = "definitely-not-a-renderer"


def _elements(name: str) -> dict[int, tuple[int, ...]]:
    return {
        i: tuple(int(x) for x in perm) for i, perm in enumerate(build_elements(registry.get(name)))
    }


class _Mislabelled:
    """A conforming renderer whose own name disagrees with its registration."""

    name = "index"

    def render_prompt(self, input_ids: Sequence[int], spec: GroupSpec, elements: Elements) -> str:
        return ""

    def render_answer(self, target: int, spec: GroupSpec, elements: Elements) -> str:
        return ""

    def parse_answer(self, text: str, spec: GroupSpec, elements: Elements) -> int | None:
        return None


def test_index_renderer_is_registered() -> None:
    assert "index" in available_renderers()


def test_unknown_renderer_lists_alternatives() -> None:
    with pytest.raises(RendererError) as exc:
        get_renderer(_NEVER_A_RENDERER)
    assert "index" in str(exc.value)


def test_index_renderer_emits_space_separated_ids() -> None:
    spec = registry.get("s3")
    renderer = get_renderer("index")
    prompt = renderer.render_prompt((3, 1, 4), spec, _elements("s3"))
    assert prompt == "3 1 4"


def test_index_renderer_answer_round_trips() -> None:
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    for target in range(spec.order):
        text = renderer.render_answer(target, spec, elements)
        assert renderer.parse_answer(text, spec, elements) == target


def test_index_renderer_rejects_out_of_range() -> None:
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    assert renderer.parse_answer("999", spec, elements) is None
    assert renderer.parse_answer("not a number", spec, elements) is None


def test_index_renderer_rejects_the_first_index_past_the_end() -> None:
    """The exact boundary, which a far-out-of-range value cannot pin.

    ``parse_answer("999")`` is rejected by both ``value < spec.order`` and the
    off-by-one ``value <= spec.order``, so nothing else in this file would
    notice the latter. S3 has order 6, so index 6 is the first invalid one.
    """
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    assert spec.order == 6
    assert renderer.parse_answer("5", spec, elements) == 5
    assert renderer.parse_answer("6", spec, elements) is None


@pytest.mark.parametrize(
    ("text", "why"),
    [
        pytest.param("-1", "a negative index", id="negative"),
        pytest.param("3²", "isdigit() accepts superscripts", id="superscript"),
        pytest.param("②", "isdigit() accepts enclosed digits", id="enclosed"),
        pytest.param("1" * 5000, "int() refuses more than 4300 digits", id="oversized"),
    ],
)
def test_parse_answer_returns_none_rather_than_raising(text: str, why: str) -> None:
    """Unparseable output must come back as None, never as an exception.

    That is the entire reason parse_answer returns None: a runner scores a parse
    failure as a wrong answer and keeps going, so anything raised here aborts a
    whole sweep over one piece of model junk.

    Each case reaches int() past a plausible guard. "3²" and "②" are
    True for isdigit() but ValueError for int(), which is what the original
    isdigit() check let through. Five thousand digits are True for isdecimal()
    too, and still ValueError -- a model stuck repeating a token is exactly how
    input that long arrives. "-1" is rejected before int() is reached, so it
    pins the contract rather than the branch.
    """
    spec = registry.get("s3")
    renderer = get_renderer("index")
    assert renderer.parse_answer(text, spec, _elements("s3")) is None, why


@pytest.mark.parametrize("text", ["+5", "1_0"], ids=["signed", "underscored"])
def test_parse_answer_accepts_only_bare_decimal_digits(text: str) -> None:
    """Strings int() would happily take, but that are not the rendered format.

    ``int("+5")`` is 5 and ``int("1_0")`` is 10, so a parser built on int() alone
    would score these as answers. Accepting notation the renderer never emits is
    silent leniency in scoring, which is worse than refusing to parse. The
    isdecimal() guard is what rejects them, and this is the only place its
    contribution is visible: every other rejection here would also be caught by
    the ValueError guard behind it.
    """
    spec = registry.get("s3")
    renderer = get_renderer("index")
    assert renderer.parse_answer(text, spec, _elements("s3")) is None


def test_index_renderer_tolerates_surrounding_whitespace() -> None:
    """Model output arrives with a trailing newline far more often than not.

    Every other case here is fed text with no surrounding whitespace, so
    dropping the ``strip()`` leaves them all green while breaking every real
    generation.
    """
    spec = registry.get("s3")
    renderer = get_renderer("index")
    elements = _elements("s3")
    assert renderer.parse_answer(" 2\n", spec, elements) == 2
    assert renderer.parse_answer("", spec, elements) is None
    assert renderer.parse_answer("   ", spec, elements) is None


def test_registering_a_renderer_returns_the_class_not_the_instance() -> None:
    """The decorator registers an instance but must hand back the class.

    Returning the instance would rebind the decorated module-level name, so
    ``IndexRenderer`` would stop being constructible or subclassable. Nothing
    else here constructs one, so nothing else would notice.

    The import is local because a module-scope one would register the renderer
    as a side effect and mask a broken ``_load_builtin_renderers``.
    """
    from gdg.bench.render.index import IndexRenderer

    assert isinstance(IndexRenderer, type)
    assert isinstance(get_renderer("index"), IndexRenderer)


def test_lookup_self_populates_without_the_caller_importing_the_renderer() -> None:
    """The point of the lazy import: ``--renderer index`` must just work.

    A fresh interpreter is the only honest way to check this. Within one test
    session any earlier import of ``gdg.bench.render.index`` -- from another
    test, or from a later renderer module -- registers it as a side effect, so
    an in-process assertion would pass against a ``_load_builtin_renderers``
    that had been emptied out.
    """
    source = (
        "import sys\n"
        "from gdg.bench.render import get_renderer\n"
        "assert 'gdg.bench.render.index' not in sys.modules, 'imported eagerly'\n"
        "assert get_renderer('index').name == 'index'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_registered_renderer_satisfies_the_protocol() -> None:
    """The registry stores instances, so the Protocol is what callers get."""
    renderer = get_renderer("index")
    assert isinstance(renderer, Renderer)
    assert renderer.name == "index"


def test_registering_under_a_name_the_class_disagrees_with_is_rejected() -> None:
    """A copy-pasted renderer that forgets to update its own ``name``.

    The decorator argument and the class attribute are two separate records of
    the same fact, and a sweep manifest records ``renderer.name``. Letting them
    drift would mislabel every task file written under the registered name, with
    nothing at generation time to notice.
    """
    with pytest.raises(RendererError, match="names itself"):
        register_renderer(_NEVER_A_RENDERER)(_Mislabelled)
    assert _NEVER_A_RENDERER not in available_renderers()
