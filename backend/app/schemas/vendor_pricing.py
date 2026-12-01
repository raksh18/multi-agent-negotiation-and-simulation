from pydantic import BaseModel, Field, field_validator, model_validator


class VendorPricingStartRequest(BaseModel):
    """Create N independent vendor negotiations for one purchasing request."""

    number_of_vendors: int = Field(ge=1, le=10)
    product: str = Field(min_length=2, max_length=300)
    quantity: int = Field(gt=0, le=10_000_000)
    context: str = Field(default="", max_length=4000)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    max_rounds: int = Field(default=8, ge=1, le=30)
    vendor_names: list[str] | None = None

    @field_validator("product", "context")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        value = value.strip().upper()
        if len(value) != 3 or not value.isalpha():
            raise ValueError("currency must be a 3-letter currency code")
        return value

    @field_validator("vendor_names")
    @classmethod
    def normalize_vendor_names(cls, value: list[str] | None):
        if value is None:
            return value
        cleaned = [name.strip() for name in value]
        if any(not name for name in cleaned):
            raise ValueError("Vendor names cannot be blank")
        if len({name.casefold() for name in cleaned}) != len(cleaned):
            raise ValueError("Vendor names must be unique")
        return cleaned

    @model_validator(mode="after")
    def validate_vendor_names_count(self):
        if self.vendor_names is not None and len(self.vendor_names) != self.number_of_vendors:
            raise ValueError("vendor_names length must equal number_of_vendors")
        return self
