from app.schemas.budget import CategoryRule
from app.services.budget_validator import fix_rounding_drift, validate_offer

RULES = [CategoryRule(name="dev", min_amount=100, max_amount=600), CategoryRule(name="ops", min_amount=50)]


def test_valid_offer():
    assert validate_offer({"dev": 500, "ops": 500}, 1000, RULES).valid


def test_sum_mismatch():
    r = validate_offer({"dev": 500, "ops": 400}, 1000, RULES)
    assert not r.valid and r.difference == 100


def test_max_exceeded_and_unknown_and_missing():
    r = validate_offer({"dev": 700, "misc": 300}, 1000, RULES)
    assert not r.valid
    assert any("above its maximum" in e for e in r.errors)
    assert any("not an allowed category" in e for e in r.errors)
    assert any("'ops' is missing" in e or "Category 'ops' is missing" in e for e in r.errors)


def test_negative_amount():
    assert not validate_offer({"dev": -10, "ops": 1010}, 1000, RULES).valid


def test_no_rules_only_checks_sum():
    assert validate_offer({"a": 400, "b": 600}, 1000).valid


def test_rounding_drift_fixed_but_real_gap_not():
    assert round(sum(fix_rounding_drift({"a": 333.33, "b": 333.33, "c": 333.33}, 1000).values()), 2) == 1000
    assert fix_rounding_drift({"a": 400, "b": 400}, 1000) == {"a": 400, "b": 400}
