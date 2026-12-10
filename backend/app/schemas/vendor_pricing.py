import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from app.schemas.strategy import VendorPricingStrategy


VENDOR_PRICING_OFFER_FIELDS = {
    "unit_price",
    "quantity",
    "delivery_days",
    "payment_terms_days",
    "warranty_months",
}

VendorPricingOfferValue = int | float | str


class VendorPricingOfferFieldChange(BaseModel):
    previous: VendorPricingOfferValue | None = None
    current: VendorPricingOfferValue | None = None


class VendorPricingOfferProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offer_count: int = Field(ge=0)
    invalid_offer_count: int = Field(ge=0)
    latest_offer: dict[str, VendorPricingOfferValue] | None = None
    latest_offer_owner_id: str | None = None
    latest_offer_owner: str | None = None
    previous_offer: dict[str, VendorPricingOfferValue] | None = None
    previous_offer_owner_id: str | None = None
    previous_offer_owner: str | None = None
    changed_fields: dict[str, VendorPricingOfferFieldChange] = Field(default_factory=dict)
    unchanged_fields: list[str] = Field(default_factory=list)
    repeated_offer: bool = False
    progress_status: Literal["no_offers", "first_offer", "changed", "repeated"]


class VendorPricingContext(BaseModel):
    """Internal model context; scenario-specific fields remain dynamically supplied."""

    model_config = ConfigDict(extra="allow")

    offer_progress: VendorPricingOfferProgress | None = None


class VendorPricingStartRequest(BaseModel):
    """Input for creating isolated vendor negotiations for one purchase."""

    model_config = ConfigDict(extra="forbid")

    number_of_vendors: int = Field(strict=True, ge=1, le=10)
    product: str = Field(min_length=2, max_length=300)
    quantity: int = Field(strict=True, gt=0, le=10_000_000)
    context: str = Field(default="", max_length=4000)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    max_rounds: int = Field(default=8, strict=True, ge=1, le=30)
    vendor_names: list[str] | None = None
    strategy: VendorPricingStrategy | None = None

    @field_validator("product")
    @classmethod
    def validate_product(cls, value: str) -> str:
        value = value.strip()
        if not 2 <= len(value) <= 300:
            raise ValueError("product must contain 2 to 300 non-whitespace characters")
        return value

    @field_validator("context")
    @classmethod
    def strip_context(cls, value: str) -> str:
        return value.strip()

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        value = value.strip().upper()
        if len(value) != 3 or not value.isascii() or not value.isalpha():
            raise ValueError("currency must be a 3-letter alphabetic currency code")
        return value

    @field_validator("vendor_names")
    @classmethod
    def normalize_vendor_names(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [name.strip() for name in value]
        if any(not name or len(name) > 120 for name in cleaned):
            raise ValueError("Vendor names must contain 1 to 120 non-whitespace characters")
        if len({name.casefold() for name in cleaned}) != len(cleaned):
            raise ValueError("Vendor names must be unique")
        return cleaned

    @model_validator(mode="after")
    def validate_vendor_names_count(self):
        if self.vendor_names is not None and len(self.vendor_names) != self.number_of_vendors:
            raise ValueError("vendor_names length must equal number_of_vendors")
        return self


def validate_vendor_pricing_offer(offer: Any, requested_quantity: Any) -> dict[str, int | float]:
    """Validate complete Vendor Pricing terms at every backend action boundary."""
    if not isinstance(offer, dict):
        raise ValueError("Vendor Pricing offer must be an object")
    missing = VENDOR_PRICING_OFFER_FIELDS - set(offer)
    unknown = set(offer) - VENDOR_PRICING_OFFER_FIELDS
    if missing:
        raise ValueError(f"Vendor Pricing offer is missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"Vendor Pricing offer has unknown fields: {', '.join(sorted(unknown))}")

    for key, value in offer.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Vendor Pricing offer field '{key}' must be numeric")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"Vendor Pricing offer field '{key}' must be finite")

    if offer["unit_price"] <= 0:
        raise ValueError("unit_price must be greater than zero")
    if not isinstance(requested_quantity, int) or isinstance(requested_quantity, bool):
        raise ValueError("The session has an invalid requested quantity")
    if not isinstance(offer["quantity"], int) or offer["quantity"] != requested_quantity:
        raise ValueError("Offer quantity must be an integer matching the requested quantity")
    for key in ("delivery_days", "payment_terms_days", "warranty_months"):
        value = offer[key]
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    return offer
