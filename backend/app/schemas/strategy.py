from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JobOfferStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    candidate_minimum_salary: float | None = Field(default=None, ge=0)
    employer_maximum_salary: float | None = Field(default=None, ge=0)
    salary_step: float | None = Field(default=None, gt=0)
    bonus_step: float | None = Field(default=None, gt=0)
    joining_bonus_step: float | None = Field(default=None, gt=0)
    vacation_days_step: int | None = Field(default=None, gt=0)
    remote_days_step: int | None = Field(default=None, gt=0)
    repeated_offer_outcome: Literal["hold", "reject"] = "hold"

    @model_validator(mode="after")
    def validate_reservations(self):
        if (
            self.candidate_minimum_salary is not None
            and self.employer_maximum_salary is not None
            and self.candidate_minimum_salary > self.employer_maximum_salary
        ):
            raise ValueError(
                "candidate_minimum_salary cannot exceed employer_maximum_salary"
            )
        return self


class VendorPricingStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    buyer_maximum_unit_price: float | None = Field(default=None, ge=0)
    vendor_minimum_unit_price: float | None = Field(default=None, ge=0)
    unit_price_step: float | None = Field(default=None, gt=0)
    repeated_offer_outcome: Literal["hold", "reject"] = "hold"

    @model_validator(mode="after")
    def validate_reservations(self):
        if (
            self.buyer_maximum_unit_price is not None
            and self.vendor_minimum_unit_price is not None
            and self.vendor_minimum_unit_price > self.buyer_maximum_unit_price
        ):
            raise ValueError(
                "vendor_minimum_unit_price cannot exceed buyer_maximum_unit_price"
            )
        return self


class BudgetCategoryLimit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min: float = Field(default=0, ge=0)
    max: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_limit(self):
        if self.max is not None and self.max < self.min:
            raise ValueError("category max cannot be below category min")
        return self


class ProjectBudgetStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    category_limits: dict[str, BudgetCategoryLimit] = Field(default_factory=dict)
    allocation_step_rate: float | None = Field(default=None, ge=0, le=1)
    repeated_offer_outcome: Literal["hold", "reject"] = "hold"


class NegotiationStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_offer: JobOfferStrategy | None = None
    vendor_pricing: VendorPricingStrategy | None = None
    project_budget: ProjectBudgetStrategy | None = None
