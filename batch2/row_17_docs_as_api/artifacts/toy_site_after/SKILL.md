---
name: pointblank
description: Use when writing or repairing Python data-validation code with the pointblank package. Covers Validate(data) step methods (col_vals_between, col_vals_in_set, col_vals_regex, col_vals_gt, col_vals_not_null), YAML workflows via yaml_interrogate / validate_yaml / yaml_to_python (there is no Validate.from_yaml), Thresholds(warning, error, critical), and the na_pass footgun: nulls fail range and regex checks unless na_pass=True, and that mistake never raises. Also covers interrogate() as the required closer (validate() and run() do not exist), anchored regex patterns, and col_vals_in_set's set= parameter. Open this skill for any Pointblank validation, YAML config, or threshold-reporting task.
---

# pointblank

Data validation for Python tables (generated from installed 1.5.0 docstrings).

## Installation

```bash
pip install pointblank
```

## API overview

- `Validate`: Workflow for defining a set of validations on a table and interrogating for results.
- `Validate.col_vals_between`: Do column data lie between two specified values or data in other columns?
- `Validate.col_vals_blank`: Validate whether values in a column are blank strings.
- `Validate.col_vals_chat_format`: Validate whether column values are well-formed chat conversations.
- `Validate.col_vals_decreasing`: Are column data decreasing by row?
- `Validate.col_vals_eq`: Are column data equal to a fixed value or data in another column?
- `Validate.col_vals_expr`: Validate column values using a custom expression.
- `Validate.col_vals_ge`: Are column data greater than or equal to a fixed value or data in another column?
- `Validate.col_vals_geo_in_region`: Validate whether geometries (or points) are inside a region.
- `Validate.col_vals_geo_type`: Validate whether geometries are of the given types.
- `Validate.col_vals_geo_valid`: Validate whether geometries (or points) are valid.
- `Validate.col_vals_gt`: Are column data greater than a fixed value or data in another column?
- `Validate.col_vals_in_language`: Validate whether text is in the expected language.
- `Validate.col_vals_in_set`: Validate whether column values are in a set of values.
- `Validate.col_vals_in_table`: Validate that column values exist in a reference table (referential integrity).
- `Validate.col_vals_increasing`: Are column data increasing by row?
- `Validate.col_vals_le`: Are column data less than or equal to a fixed value or data in another column?
- `Validate.col_vals_lt`: Are column data less than a fixed value or data in another column?
- `Validate.col_vals_ne`: Are column data not equal to a fixed value or data in another column?
- `Validate.col_vals_no_pii`: Validate whether text has no personal information.
- `Validate.col_vals_not_blank`: Validate whether values in a column are not blank strings.
- `Validate.col_vals_not_in_set`: Validate whether column values are not in a set of values.
- `Validate.col_vals_not_null`: Validate whether values in a column are not Null.
- `Validate.col_vals_not_outlier`: Validate whether column values aren't outliers.
- `Validate.col_vals_null`: Validate whether values in a column are Null.
- `Validate.col_vals_outside`: Do column data lie outside of two specified values or data in other columns?
- `Validate.col_vals_regex`: Validate whether column values match a regular expression pattern.
- `Validate.col_vals_scored`: Validate whether rows have a score from a model within bounds.
- `Validate.col_vals_sql`: Validate that each row meets a condition written in SQL.
- `Validate.col_vals_str_len`: Validate whether the length of string values falls within specified bounds.
- `Validate.col_vals_text_quality`: Validate whether text passes the heuristic quality filters of web text.
- `Validate.col_vals_token_len`: Validate whether the length of text in tokens is within bounds.
- `Validate.col_vals_within_runs`: Validate whether column values are within the spread of reference runs.
- `Validate.col_vals_within_spec`: Validate whether column values fit within a specification.
- `Thresholds`: Definition of threshold values.
- `yaml_interrogate`: Execute a YAML-based validation workflow.
- `validate_yaml`: Validate YAML configuration against the expected structure.
- `yaml_to_python`: Convert YAML validation configuration to equivalent Python code.

## When to use what

| Need | Use |
|------|-----|
| Range check; nulls must pass | `Validate(df).col_vals_between(columns, left, right, na_pass=True)` then `.interrogate()` |
| YAML workflow | `yaml_interrogate(yaml, set_tbl=df)` or `validate_yaml(yaml)` — never `Validate.from_yaml` |
| Allowed category values | `col_vals_in_set(columns=..., set=[...])` — the parameter is `set`, not `values` |
| Failure thresholds | `Validate(df, thresholds=Thresholds(warning=, error=, critical=))` |
| Full-string pattern | `col_vals_regex(columns=..., pattern=r"^...$")` — parameter is `pattern`; add anchors |

## Gotchas (YAML + Python)

- `na_pass` defaults to **False** on `col_vals_between` / `col_vals_gt` / `col_vals_regex`.
  Nulls fail those steps. The call does not raise. Set `na_pass=True` to pass nulls through.
- `col_vals_in_set` has no `na_pass`. Put `None` in `set` if nulls are allowed.
- There is no `Validate.from_yaml`. Route YAML through `yaml_interrogate`, `validate_yaml`,
  or `yaml_to_python`.
- Always close a plan with `.interrogate()`. `.validate()` and `.run()` are not methods.
- `col_vals_regex` matches a substring unless the pattern is anchored with `^` and `$`.
- YAML steps use the method name as the key (`col_vals_between:`) with `columns`, `left`,
  `right`, `na_pass` nested underneath. Required top-level keys are `tbl` and `steps`.

## Progressive disclosure

1. Skill name + description (~200 tokens).
2. This body (decision table + gotchas).
3. One `page.md` twin (example: ~15 KB vs ~200 KB HTML).
4. `llms-full.txt` is the whole API for retrieval, not a single-task load.
