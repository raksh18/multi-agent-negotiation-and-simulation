"""Deterministic negotiation strategy validation helpers."""

from __future__ import annotations

import math
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, localcontext
from typing import Any

from app.job_offer.structured_output import (
    JOB_OFFER_PRIVATE_PARAMETER_NAMES,
    validate_job_offer,
)
from app.schemas.budget import CategoryRule
from app.schemas.vendor_pricing import validate_vendor_pricing_offer
from app.services.budget_validator import validate_offer as validate_budget_offer


class PrivateStrategyValidationError(ValueError):
    """A strategy constraint rejected an action using private configuration."""


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value):
            return None
    except OverflowError:
        return None
    return float(value)


def _parameter_number(parameters: dict[str, Any], names: tuple[str, ...]) -> float | None:
    for name in names:
        value = _finite_number(parameters.get(name))
        if value is not None:
            return value
    return None


def previous_valid_offer(state: dict[str, Any]) -> dict[str, Any] | None:
    offers = [
        deepcopy(event["offer"])
        for event in state.get("history", [])
        if isinstance(event, dict)
        and event.get("action") in {"offer", "counteroffer"}
        and isinstance(event.get("offer"), dict)
    ]
    return offers[-2] if len(offers) >= 2 else None


def latest_valid_offer(state: dict[str, Any]) -> dict[str, Any] | None:
    offers = [
        deepcopy(event["offer"])
        for event in state.get("history", [])
        if isinstance(event, dict)
        and event.get("action") in {"offer", "counteroffer"}
        and isinstance(event.get("offer"), dict)
    ]
    return offers[-1] if offers else None


def repeated_offer(state: dict[str, Any], offer: dict[str, Any]) -> bool:
    latest = latest_valid_offer(state)
    previous = previous_valid_offer(state)
    return bool(latest is not None and previous is not None and latest == previous == offer)


def compare_offer(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    if not previous:
        return {"changed_fields": list(current), "unchanged_fields": [], "repeated": False}
    previous_keys = set(previous)
    current_keys = set(current)
    return {
        "changed_fields": sorted(
            key for key in previous_keys | current_keys
            if previous.get(key) != current.get(key)
        ),
        "unchanged_fields": sorted(
            key for key in previous_keys & current_keys
            if previous.get(key) == current.get(key)
        ),
        "repeated": previous == current,
    }


def validate_job_offer_strategy(
    state: dict[str, Any],
    action: str,
    offer: Any,
    agent_id: str,
) -> None:
    terms = offer if action in {"offer", "counter", "counteroffer"} else state.get("current_offer")
    validate_job_offer(terms, "Job Offer")
    limit = job_offer_reservation_limit(state, agent_id)
    if (
        action in {"offer", "counter", "counteroffer"}
        and limit is not None
        and terms["base_salary"] == limit
    ):
        raise PrivateStrategyValidationError(
            "Job Offer proposal would disclose a configured compensation constraint"
        )
    if agent_id == "candidate":
        if limit is not None and terms["base_salary"] < limit:
            raise PrivateStrategyValidationError(
                "Job Offer counteroffer is below the candidate minimum"
            )
    elif agent_id == "employer":
        if limit is not None and terms["base_salary"] > limit:
            raise PrivateStrategyValidationError(
                "Job Offer offer exceeds the employer maximum"
            )


def job_offer_reservation_limit(
    state: dict[str, Any],
    agent_id: str,
) -> float | None:
    parameters = state.get("parameters")
    parameters = parameters if isinstance(parameters, dict) else {}

    if agent_id == "candidate":
        limit = _parameter_number(
            parameters,
            JOB_OFFER_PRIVATE_PARAMETER_NAMES["candidate"],
        )
        strategy_limits = [
            _finite_number(config.get("candidate_minimum_salary"))
            for config in _strategy_configurations(state, agent_id, "job-offer")
            if config.get("enabled")
        ]
        for strategy_limit in strategy_limits:
            if strategy_limit is None:
                continue
            limit = max(limit, strategy_limit) if limit is not None else strategy_limit
        return limit

    if agent_id == "employer":
        limit = _parameter_number(
            parameters,
            JOB_OFFER_PRIVATE_PARAMETER_NAMES["employer"],
        )
        strategy_limits = [
            _finite_number(config.get("employer_maximum_salary"))
            for config in _strategy_configurations(state, agent_id, "job-offer")
            if config.get("enabled")
        ]
        for strategy_limit in strategy_limits:
            if strategy_limit is None:
                continue
            limit = min(limit, strategy_limit) if limit is not None else strategy_limit
        return limit

    return None


def validate_vendor_strategy(
    state: dict[str, Any],
    action: str,
    offer: Any,
    agent_id: str,
) -> None:
    terms = offer if action in {"offer", "counter", "counteroffer"} else state.get("current_offer")
    validate_vendor_pricing_offer(
        terms,
        state.get("parameters", {}).get("quantity") if isinstance(state.get("parameters"), dict) else None,
    )
    limit = _vendor_pricing_reservation_limit(state, agent_id)
    if (
        action in {"offer", "counter", "counteroffer"}
        and limit is not None
        and terms["unit_price"] == limit
    ):
        raise PrivateStrategyValidationError(
            "Vendor Pricing proposal would disclose a configured price constraint"
        )
    if str(agent_id).startswith("vendor"):
        if limit is not None and terms["unit_price"] < limit:
            raise PrivateStrategyValidationError(
                "Vendor Pricing offer is below the vendor minimum acceptable unit price"
            )
    elif agent_id == "buyer":
        if limit is not None and terms["unit_price"] > limit:
            raise PrivateStrategyValidationError(
                "Vendor Pricing offer exceeds the buyer maximum acceptable unit price"
            )


def _vendor_pricing_reservation_limit(
    state: dict[str, Any],
    agent_id: str,
) -> float | None:
    parameters = state.get("parameters")
    parameters = parameters if isinstance(parameters, dict) else {}
    if str(agent_id).startswith("vendor"):
        limit = _parameter_number(
            parameters,
            ("vendor_minimum_price", "vendor_min_unit_price", "minimum_unit_price", "cost_basis"),
        )
        strategy_limits = [
            _finite_number(config.get("vendor_minimum_unit_price"))
            for config in _strategy_configurations(state, agent_id, "vendor-pricing")
            if config.get("enabled")
        ]
        for strategy_limit in strategy_limits:
            if strategy_limit is None:
                continue
            limit = max(limit, strategy_limit) if limit is not None else strategy_limit
        return limit

    if agent_id == "buyer":
        limit = _parameter_number(
            parameters,
            ("buyer_maximum_price", "buyer_max_unit_price", "maximum_acceptable_price"),
        )
        strategy_limits = [
            _finite_number(config.get("buyer_maximum_unit_price"))
            for config in _strategy_configurations(state, agent_id, "vendor-pricing")
            if config.get("enabled")
        ]
        for strategy_limit in strategy_limits:
            if strategy_limit is None:
                continue
            limit = min(limit, strategy_limit) if limit is not None else strategy_limit
        return limit

    return None


def validate_budget_strategy(
    state: dict[str, Any],
    action: str,
    offer: Any,
    agent_id: str,
) -> None:
    terms = offer if action in {"offer", "counter", "counteroffer"} else state.get("current_offer")
    if not isinstance(terms, dict):
        raise ValueError("Project Budget offer must be an object")

    rules, total_budget = project_budget_rules(state, agent_id)
    validation = validate_budget_offer(terms, total_budget, rules)
    if not validation.valid:
        parameters = state.get("parameters")
        has_private_limits = (
            isinstance(parameters, dict)
            and parameters.get("category_limits") is not None
        )
        if not has_private_limits:
            has_private_limits = any(
                config.get("category_limits") is not None
                for config in _project_budget_configurations(state, agent_id)
            )
        error = "Invalid Project Budget offer: " + " ".join(validation.errors)
        if has_private_limits:
            raise PrivateStrategyValidationError(error)
        raise ValueError(error)
    if action in {"offer", "counter", "counteroffer"}:
        for name, bounds in _private_project_budget_bounds(state, agent_id).items():
            value = _finite_number(terms.get(name))
            if value is not None and value in bounds.values():
                raise PrivateStrategyValidationError(
                    "Project Budget proposal would disclose a configured category constraint"
                )


def _decimal(value: float) -> Decimal:
    return Decimal(str(value))


def _integer_cents(value: Decimal, rounding: str) -> int:
    with localcontext() as context:
        context.prec = max(
            28,
            len(value.as_tuple().digits) + abs(value.adjusted()) + 5,
        )
        return int(value.quantize(Decimal("1"), rounding=rounding))


def _limit_value(value: Any, description: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    result = _finite_number(value)
    if result is None or result < 0:
        raise ValueError(f"{description} must be a finite non-negative number")
    return result


def _required_limit_value(value: Any, description: str) -> float:
    result = _limit_value(value, description)
    if result is None:
        raise ValueError(f"{description} is required")
    return result


def _project_budget_configurations(
    state: dict[str, Any],
    agent_id: str | None,
) -> list[dict[str, Any]]:
    configurations = []
    strategy = state.get("strategy")
    if strategy is not None and not isinstance(strategy, dict):
        raise ValueError("Project Budget strategy configuration is invalid")
    if isinstance(strategy, dict):
        project_budget = strategy.get("project_budget")
        if project_budget is not None:
            if not isinstance(project_budget, dict):
                raise ValueError("Project Budget strategy configuration is invalid")
            configurations.append(project_budget)

    if agent_id is not None:
        agent = next(
            (
                item for item in state.get("agents", [])
                if isinstance(item, dict) and item.get("id") == agent_id
            ),
            None,
        )
        agent_strategy = agent.get("strategy") if isinstance(agent, dict) else None
        if agent_strategy is not None:
            if not isinstance(agent_strategy, dict):
                raise ValueError("Project Budget agent strategy configuration is invalid")
            project_budget = agent_strategy.get("project_budget")
            if project_budget is not None:
                if not isinstance(project_budget, dict):
                    raise ValueError("Project Budget agent strategy configuration is invalid")
                configurations.append(project_budget)
    return configurations


def _private_project_budget_bounds(
    state: dict[str, Any],
    agent_id: str,
) -> dict[str, dict[str, float]]:
    sources: list[Any] = []
    parameters = state.get("parameters")
    if isinstance(parameters, dict):
        sources.append(parameters.get("category_limits"))
    sources.extend(
        config.get("category_limits")
        for config in _project_budget_configurations(state, agent_id)
    )

    bounds: dict[str, dict[str, float]] = {}
    for source in sources:
        if not isinstance(source, dict):
            continue
        for name, limits in source.items():
            if not isinstance(limits, dict):
                continue
            category_bounds = bounds.setdefault(name, {})
            minimum = _finite_number(limits.get("min"))
            maximum = _finite_number(limits.get("max"))
            if minimum is not None:
                category_bounds["min"] = max(
                    category_bounds.get("min", minimum),
                    minimum,
                )
            if maximum is not None:
                category_bounds["max"] = min(
                    category_bounds.get("max", maximum),
                    maximum,
                )
    return bounds


def project_budget_rules(
    state: dict[str, Any],
    agent_id: str | None,
) -> tuple[list[CategoryRule], float]:
    """Intersect field, parameter, and strategy bounds; the tightest bound wins."""
    raw_fields = state.get("offer_fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError("Project Budget category configuration is missing")

    rules_by_name: dict[str, CategoryRule] = {}
    for field in raw_fields:
        if not isinstance(field, dict) or not isinstance(field.get("key"), str) or not field["key"]:
            raise ValueError("Project Budget category configuration is invalid")
        name = field["key"]
        if name in rules_by_name:
            raise ValueError(f"Project Budget category '{name}' is configured more than once")
        minimum = _required_limit_value(
            field.get("min_amount", 0),
            f"Minimum for Project Budget category '{name}'",
        )
        maximum = _limit_value(
            field.get("max_amount"),
            f"Maximum for Project Budget category '{name}'",
            optional=True,
        )
        if maximum is not None and minimum > maximum:
            raise ValueError(
                f"Project Budget category '{name}' minimum exceeds its maximum"
            )
        rules_by_name[name] = CategoryRule(
            name=name,
            min_amount=minimum,
            max_amount=maximum,
        )

    parameters = state.get("parameters")
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError("Project Budget parameters are invalid")
    parameters = parameters if isinstance(parameters, dict) else {}
    total_budget = _finite_number(parameters.get("total_budget"))
    if total_budget is None or total_budget <= 0:
        raise ValueError("Project Budget total budget is missing or invalid")

    limit_sources: list[tuple[str, Any]] = []
    parameter_limits = parameters.get("category_limits")
    if parameter_limits is not None:
        limit_sources.append(("parameter", parameter_limits))
    for index, config in enumerate(_project_budget_configurations(state, agent_id)):
        category_limits = config.get("category_limits")
        if category_limits is not None:
            source = "strategy" if index == 0 else "agent strategy"
            limit_sources.append((source, category_limits))

    for source, category_limits in limit_sources:
        if not isinstance(category_limits, dict):
            raise ValueError(f"Project Budget {source} category limits must be an object")
        for name, limits in category_limits.items():
            if name not in rules_by_name:
                raise ValueError(
                    f"Project Budget {source} category limit '{name}' does not match an allocation field"
                )
            if not isinstance(limits, dict):
                raise ValueError(
                    f"Project Budget {source} limits for '{name}' must be an object"
                )
            existing = rules_by_name[name]
            minimum = _required_limit_value(
                limits.get("min", 0),
                f"Minimum for Project Budget category '{name}'",
            )
            maximum = _limit_value(
                limits.get("max"),
                f"Maximum for Project Budget category '{name}'",
                optional=True,
            )
            effective_minimum = max(existing.min_amount, minimum)
            existing_maximum = existing.max_amount
            effective_maximum = (
                maximum if existing_maximum is None
                else existing_maximum if maximum is None
                else min(existing_maximum, maximum)
            )
            if effective_maximum is not None and effective_minimum > effective_maximum:
                raise ValueError(
                    f"Project Budget category '{name}' has conflicting limits "
                    f"between allocation fields and {source} configuration"
                )
            rules_by_name[name] = CategoryRule(
                name=name,
                min_amount=effective_minimum,
                max_amount=effective_maximum,
            )

    rules = list(rules_by_name.values())
    _validate_budget_feasibility(total_budget, rules)
    return rules, total_budget


def _validate_budget_feasibility(
    total_budget: float,
    rules: list[CategoryRule],
) -> None:
    total_cents = _integer_cents(_decimal(total_budget) * 100, ROUND_HALF_UP)
    minimums = {
        rule.name: _integer_cents(_decimal(rule.min_amount) * 100, ROUND_CEILING)
        for rule in rules
    }
    maximums = {
        rule.name: (
            None
            if rule.max_amount is None
            else _integer_cents(_decimal(rule.max_amount) * 100, ROUND_FLOOR)
        )
        for rule in rules
    }
    for rule in rules:
        maximum = maximums[rule.name]
        if maximum is not None and minimums[rule.name] > maximum:
            raise ValueError(
                f"Project Budget category '{rule.name}' limits cannot be represented in cents"
            )
    minimum_cents = sum(minimums.values())
    maximum_cents = 0
    has_unbounded_category = False
    for rule in rules:
        maximum = maximums[rule.name]
        if maximum is None:
            has_unbounded_category = True
        else:
            maximum_cents += maximum
    if minimum_cents > total_cents:
        raise ValueError(
            "Project Budget category minimums exceed the configured total budget"
        )
    if not has_unbounded_category and maximum_cents < total_cents:
        raise ValueError(
            "Project Budget category maximums cannot cover the configured total budget"
        )


def validate_budget_configuration(state: dict[str, Any]) -> None:
    """Reject invalid or infeasible Project Budget limits before a session starts."""
    scenario_id = state.get("scenario_id")
    if scenario_id != "project-budget":
        return
    agents = state.get("agents", [])
    agent_ids = [
        item.get("id")
        for item in agents
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    for agent_id in agent_ids or [None]:
        project_budget_rules(state, agent_id)


def _cents(value: float) -> int:
    return _integer_cents(_decimal(value) * 100, ROUND_HALF_UP)


def _interpolate_cents(previous: int, proposed: int, rate: float) -> int:
    rate_decimal = _decimal(rate)
    with localcontext() as context:
        context.prec = max(
            28,
            len(str(abs(previous))) + len(str(abs(proposed))) + 16,
        )
        desired = Decimal(proposed) + (
            Decimal(previous) - Decimal(proposed)
        ) * rate_decimal
    return _integer_cents(desired, ROUND_HALF_UP)


def _bounded_allocation(
    values: dict[str, float],
    rules: list[CategoryRule],
    total_budget: float,
) -> dict[str, float]:
    total_cents = _cents(total_budget)
    minimums = {
        rule.name: _integer_cents(_decimal(rule.min_amount) * 100, ROUND_CEILING)
        for rule in rules
    }
    maximums = {
        rule.name: total_cents if rule.max_amount is None else _integer_cents(
            _decimal(rule.max_amount) * 100,
            ROUND_FLOOR,
        )
        for rule in rules
    }
    allocations = {}
    for rule in rules:
        value = _finite_number(values.get(rule.name))
        if value is None:
            raise ValueError(
                f"Project Budget allocation for '{rule.name}' must be finite"
            )
        allocations[rule.name] = min(
            max(_cents(value), minimums[rule.name]),
            maximums[rule.name],
        )

    difference = total_cents - sum(allocations.values())
    while difference:
        direction = 1 if difference > 0 else -1
        eligible = [
            rule.name
            for rule in rules
            if (
                allocations[rule.name] < maximums[rule.name]
                if direction > 0
                else allocations[rule.name] > minimums[rule.name]
            )
        ]
        if not eligible:
            raise ValueError(
                "Project Budget allocation cannot be rebalanced within category limits"
            )
        share = max(1, (abs(difference) + len(eligible) - 1) // len(eligible))
        for name in eligible:
            capacity = (
                maximums[name] - allocations[name]
                if direction > 0
                else allocations[name] - minimums[name]
            )
            adjustment = min(share, capacity, abs(difference))
            allocations[name] += direction * adjustment
            difference -= direction * adjustment
            if difference == 0:
                break

    return {name: amount / 100 for name, amount in allocations.items()}


def validate_strategy_offer(
    state: dict[str, Any],
    action: str,
    offer: Any,
    agent_id: str,
) -> None:
    scenario_id = state.get("scenario_id")
    if scenario_id == "job-offer":
        validate_job_offer_strategy(state, action, offer, agent_id)
    elif scenario_id == "vendor-pricing":
        validate_vendor_strategy(state, action, offer, agent_id)
    elif scenario_id == "project-budget":
        validate_budget_strategy(state, action, offer, agent_id)

    if action == "accept":
        if state.get("current_offer") is None:
            raise ValueError("There is no offer to accept")
        if state.get("current_offer_agent_id") == agent_id:
            raise ValueError("An agent cannot accept its own offer")


def bounded_counteroffer(
    state: dict[str, Any],
    agent_id: str,
    proposed_offer: dict[str, Any],
) -> dict[str, Any]:
    """Backward-compatible helper returning the bounded counteroffer terms."""
    decision = bounded_counteroffer_decision(
        state,
        agent_id,
        {"action": "counter", "offer": proposed_offer},
    )
    return decision.get("offer") if isinstance(decision.get("offer"), dict) else {}


def _strategy_config(
    state: dict[str, Any],
    agent_id: str,
    scenario_id: str,
) -> dict[str, Any] | None:
    configurations = _strategy_configurations(state, agent_id, scenario_id)
    return configurations[0] if configurations else None


def _strategy_configurations(
    state: dict[str, Any],
    agent_id: str,
    scenario_id: str,
) -> list[dict[str, Any]]:
    nested_key = {
        "job-offer": "job_offer",
        "vendor-pricing": "vendor_pricing",
        "project-budget": "project_budget",
    }.get(scenario_id, scenario_id)
    agents = state.get("agents", [])
    agent = next(
        (item for item in agents if isinstance(item, dict) and item.get("id") == agent_id),
        {},
    )
    configurations = []
    for source in (agent.get("strategy"), state.get("strategy")):
        if not isinstance(source, dict):
            continue
        nested = source.get(nested_key)
        if isinstance(nested, dict):
            configurations.append(nested)
    return configurations


def _step_toward(previous: float, proposed: float, step: float) -> float:
    if proposed >= previous:
        return min(proposed, previous + step)
    return max(proposed, previous - step)


def bounded_counteroffer_decision(
    state: dict[str, Any],
    agent_id: str,
    turn: dict[str, Any],
) -> dict[str, Any]:
    """Apply optional deterministic strategy to a generated counteroffer."""
    action = turn.get("action")
    if action not in {"offer", "counter", "counteroffer"}:
        return deepcopy(turn)

    normalized_action = "counter" if action == "counteroffer" else action
    proposed_offer = turn.get("offer")
    if not isinstance(proposed_offer, dict):
        return deepcopy(turn)

    scenario_id = state.get("scenario_id")
    config = _strategy_config(state, agent_id, str(scenario_id))
    if not isinstance(config, dict) or not config.get("enabled"):
        return deepcopy(turn)

    terms = deepcopy(proposed_offer)
    previous = latest_valid_offer(state)

    if scenario_id in {"job-offer", "vendor-pricing"}:
        validate_strategy_offer(state, normalized_action, terms, agent_id)

    if repeated_offer(state, terms):
        repeated_outcome = config.get("repeated_offer_outcome", "hold")
        if repeated_outcome == "reject":
            rejected = deepcopy(turn)
            rejected["action"] = "reject"
            rejected["offer"] = None
            return rejected
        return deepcopy(turn)

    if scenario_id == "project-budget":
        rate = _finite_number(config.get("allocation_step_rate"))
        rules, total_budget = project_budget_rules(state, agent_id)
        field_names = [rule.name for rule in rules]
        if set(terms) != set(field_names):
            raise ValueError(
                "Project Budget offer must contain exactly the configured allocation categories"
            )

        private_bounds = _private_project_budget_bounds(state, agent_id)
        rule_by_name = {rule.name: rule for rule in rules}
        for name, bounds in private_bounds.items():
            value = _finite_number(terms.get(name))
            rule = rule_by_name.get(name)
            if value is None or rule is None:
                continue
            if (
                ("min" in bounds and value < bounds["min"])
                or ("max" in bounds and value > bounds["max"])
            ):
                raise PrivateStrategyValidationError(
                    "Project Budget allocation violates a configured category constraint"
                )

        bounded_proposed = _bounded_allocation(terms, rules, total_budget)
        if (
            rate is not None
            and previous is not None
            and set(previous) == set(field_names)
            and all(_finite_number(previous.get(name)) is not None for name in field_names)
        ):
            bounded_previous = _bounded_allocation(previous, rules, total_budget)
            adjusted = {
                name: _interpolate_cents(
                    _cents(bounded_previous[name]),
                    _cents(bounded_proposed[name]),
                    rate,
                ) / 100
                for name in field_names
            }
            terms = _bounded_allocation(adjusted, rules, total_budget)
        else:
            terms = bounded_proposed

        for name, bounds in private_bounds.items():
            original_value = _finite_number(proposed_offer.get(name))
            adjusted_value = _finite_number(terms.get(name))
            if original_value is None or adjusted_value is None:
                continue
            if any(
                original_value != boundary and adjusted_value == boundary
                for boundary in (bounds.get("min"), bounds.get("max"))
                if boundary is not None
            ):
                raise PrivateStrategyValidationError(
                    "Project Budget adjustment would disclose a configured category constraint"
                )

        validate_strategy_offer(state, "counter", terms, agent_id)
        result = deepcopy(turn)
        result["action"] = normalized_action
        result["offer"] = terms
        return result

    if scenario_id == "job-offer":
        reservation_limit = job_offer_reservation_limit(state, agent_id)
        salary_step = _finite_number(config.get("salary_step"))
        if "base_salary" in terms:
            if previous and "base_salary" in previous:
                previous_salary = _finite_number(previous["base_salary"])
                proposed_salary = _finite_number(terms["base_salary"])
                if previous_salary is not None and proposed_salary is not None and salary_step is not None:
                    terms["base_salary"] = _step_toward(previous_salary, proposed_salary, salary_step)
            adjusted_salary = _finite_number(terms["base_salary"])
            proposed_salary = _finite_number(proposed_offer.get("base_salary"))
            if (
                reservation_limit is not None
                and adjusted_salary == reservation_limit
                and proposed_salary != reservation_limit
            ):
                raise PrivateStrategyValidationError(
                    "Job Offer adjustment would disclose a configured compensation constraint"
                )

        if previous:
            for field, config_key in (
                ("bonus_percent", "bonus_step"),
                ("joining_bonus", "joining_bonus_step"),
                ("vacation_days", "vacation_days_step"),
                ("remote_days", "remote_days_step"),
            ):
                if field not in terms or field not in previous:
                    continue
                previous_value = _finite_number(previous[field])
                proposed_value = _finite_number(terms[field])
                step = _finite_number(config.get(config_key))
                if previous_value is not None and proposed_value is not None and step is not None:
                    terms[field] = _step_toward(previous_value, proposed_value, step)

    elif scenario_id == "vendor-pricing":
        reservation_limit = _vendor_pricing_reservation_limit(state, agent_id)
        if "unit_price" in terms:
            unit_step = _finite_number(config.get("unit_price_step"))
            if previous and "unit_price" in previous and unit_step is not None:
                previous_price = _finite_number(previous["unit_price"])
                proposed_price = _finite_number(terms["unit_price"])
                if previous_price is not None and proposed_price is not None:
                    terms["unit_price"] = _step_toward(previous_price, proposed_price, unit_step)
            adjusted_price = _finite_number(terms["unit_price"])
            proposed_price = _finite_number(proposed_offer.get("unit_price"))
            if (
                reservation_limit is not None
                and adjusted_price == reservation_limit
                and proposed_price != reservation_limit
            ):
                raise PrivateStrategyValidationError(
                    "Vendor Pricing adjustment would disclose a configured price constraint"
                )

    result = deepcopy(turn)
    result["action"] = normalized_action
    result["offer"] = terms
    return result
