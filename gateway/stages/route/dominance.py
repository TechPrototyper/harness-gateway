"""Loader and validator of the dominance table (``dominance.yaml``, DESIGN.md (e), stage 2).

The table is the router's evidence. Everything that could let a redirect slip in without proof
is checked when the file is loaded, so a wrong table stops the service at startup:

* every row has at least one piece of evidence, every piece has source, n and p-value;
* the stated p-values are recomputed from the counts (two significant digits);
* ``redirect: true`` is only valid with ``verdict: proven``, and then the non-inferiority of the
  candidate against the incumbent is recomputed from the paired counts of *every* paired
  evidence, with the margin and level of the table (J-9: 1 percentage point, one-sided 95 %);
* an unknown key, a duplicate key, an unknown class or an unknown requirement is an error.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError, model_validator

from gateway.stages.route.stats import NonInferiority, fisher_exact_p, mcnemar_exact_p, non_inferiority

#: Task classes that the table and the router speak about.
CLASSES: Final[tuple[str, ...]] = (
    "strict_format",
    "science_reasoning",
    "function_code",
    "review",
    "refusal_risk",
    "tool_calls",
    "long_context_video",
    "general",
)

#: Conditions a redirect row may demand. The first four are evaluated per request by the router;
#: ``coder-project-runs`` is a note for people and keeps a row from becoming ``proven``.
EVALUATED_REQUIREMENTS: Final = frozenset({"abliterated-right", "refusal-risk-high", "not-review", "candidate-ready"})
DOCUMENTARY_REQUIREMENTS: Final = frozenset({"coder-project-runs"})

Verdict = Literal["incumbent", "pending", "proven", "exclusion", "no_difference"]


class DominanceError(ValueError):
    """The dominance table is invalid. The message is meant for the operator."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Evidence(_Strict):
    kind: Literal["paired", "unpaired"]
    arms: Annotated[str, Field(min_length=8)]
    source: Annotated[str, Field(min_length=8)]
    n: Annotated[StrictInt, Field(gt=0)]
    counts: dict[str, StrictInt]
    p: Annotated[float, Field(ge=0.0, le=1.0)]

    @model_validator(mode="after")
    def _counts_and_p(self) -> Evidence:
        counts = self.counts
        if any(v < 0 for v in counts.values()):
            raise ValueError("counts must not be negative")
        if self.kind == "paired":
            if set(counts) != {"incumbent_only", "candidate_only"}:
                raise ValueError("paired evidence needs exactly the counts incumbent_only and candidate_only")
            if counts["incumbent_only"] + counts["candidate_only"] > self.n:
                raise ValueError("more discordant pairs than items")
            expected = mcnemar_exact_p(counts["candidate_only"], counts["incumbent_only"])
        else:
            keys = {"first_positive", "first_total", "second_positive", "second_total"}
            if set(counts) != keys:
                raise ValueError("unpaired evidence needs exactly the counts " + ", ".join(sorted(keys)))
            if not (counts["first_total"] == counts["second_total"] == self.n):
                raise ValueError("n must equal both group sizes")
            if counts["first_positive"] > self.n or counts["second_positive"] > self.n:
                raise ValueError("more positives than items")
            expected = fisher_exact_p(
                counts["first_positive"], counts["first_total"], counts["second_positive"], counts["second_total"]
            )
        if float(f"{expected:.2g}") != float(f"{self.p:.2g}"):
            raise ValueError(f"stated p={self.p:g} does not match the counts (recomputed p={expected:.2g})")
        return self


class Row(_Strict):
    id: Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
    cls: Annotated[str, Field(alias="class")]
    prefer: str | None
    excludes: tuple[str, ...] = ()
    verdict: Verdict
    redirect: StrictBool
    requires: tuple[str, ...] = ()
    note: Annotated[str, Field(min_length=10)]
    evidence: Annotated[tuple[Evidence, ...], Field(min_length=1)]

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    @model_validator(mode="after")
    def _consistent(self) -> Row:
        if self.cls not in CLASSES:
            raise ValueError(f"unknown class '{self.cls}' (known: {', '.join(CLASSES)})")
        unknown = set(self.requires) - EVALUATED_REQUIREMENTS - DOCUMENTARY_REQUIREMENTS
        if unknown:
            raise ValueError("unknown requirement: " + ", ".join(sorted(unknown)))
        if self.redirect != (self.verdict == "proven"):
            raise ValueError("redirect must be true exactly when the verdict is 'proven'")
        if self.redirect and set(self.requires) & DOCUMENTARY_REQUIREMENTS:
            raise ValueError("a proven row cannot still carry a documentary requirement: " + ", ".join(self.requires))
        if self.prefer is None and not self.excludes:
            raise ValueError("a row needs a preferred model or an exclusion")
        return self


class _Document(_Strict):
    version: Literal[1]
    updated: str
    incumbent: str
    margin_pp: Annotated[float, Field(gt=0, le=5)]
    alpha: Annotated[float, Field(gt=0, lt=0.5)]
    rows: Annotated[tuple[Row, ...], Field(min_length=1)]


@dataclass(frozen=True)
class DominanceTable:
    version: int
    updated: str
    incumbent: str
    margin_pp: float
    alpha: float
    rows: tuple[Row, ...]

    def rows_for(self, cls: str) -> tuple[Row, ...]:
        return tuple(row for row in self.rows if row.cls == cls)

    def paired_checks(self, row: Row) -> tuple[NonInferiority, ...]:
        """Non-inferiority of the row's candidate against the incumbent, one per paired evidence."""
        return tuple(
            non_inferiority(
                e.counts["candidate_only"],
                e.counts["incumbent_only"],
                e.n,
                margin_pp=self.margin_pp,
                alpha=self.alpha,
            )
            for e in row.evidence
            if e.kind == "paired"
        )


class _UniqueLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys."""


def _unique_mapping(loader: _UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise DominanceError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _format_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        where = ".".join(str(part) for part in err["loc"]) or "<document>"
        lines.append(f"  {where}: {err['msg']}")
    return "\n".join(lines)


def parse_dominance_text(text: str, source: str = "<dominance>") -> DominanceTable:
    try:
        raw = yaml.load(text, Loader=_UniqueLoader)  # noqa: S506 - SafeLoader subclass
    except DominanceError as exc:
        raise DominanceError(f"{source}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise DominanceError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise DominanceError(f"{source}: the document must be a mapping")
    try:
        doc = _Document.model_validate(raw)
    except ValidationError as exc:
        raise DominanceError(f"{source}:\n{_format_error(exc)}") from exc
    ids = [row.id for row in doc.rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise DominanceError(f"{source}: duplicate row ids: {', '.join(duplicates)}")
    table = DominanceTable(doc.version, doc.updated, doc.incumbent, doc.margin_pp, doc.alpha, doc.rows)
    for row in table.rows:
        if row.redirect:
            if row.prefer is None or row.prefer == table.incumbent:
                raise DominanceError(f"{source}: row '{row.id}': a redirect needs a preferred model other than the incumbent")
            checks = table.paired_checks(row)
            if not checks:
                raise DominanceError(f"{source}: row '{row.id}': a redirect needs paired evidence")
            for check in checks:
                if not check.non_inferior:
                    raise DominanceError(
                        f"{source}: row '{row.id}': redirect is not proven: lower bound "
                        f"{check.lower_pp:+.2f} pp is not above -{table.margin_pp:g} pp "
                        f"(only candidate {check.only_candidate}, only incumbent {check.only_incumbent}, n={check.n})"
                    )
        elif row.prefer is not None and row.prefer == table.incumbent and row.verdict == "pending":
            raise DominanceError(f"{source}: row '{row.id}': a pending row must prefer a model other than the incumbent")
    return table


def default_table_path() -> Path:
    return Path(str(resources.files("gateway.stages.route").joinpath("dominance.yaml")))


def load_dominance(path: str | os.PathLike[str] | None = None) -> DominanceTable:
    location = Path(path) if path is not None else default_table_path()
    try:
        text = location.read_text(encoding="utf-8")
    except OSError as exc:
        raise DominanceError(f"{location}: cannot read dominance table: {exc.strerror or exc}") from exc
    return parse_dominance_text(text, str(location))
