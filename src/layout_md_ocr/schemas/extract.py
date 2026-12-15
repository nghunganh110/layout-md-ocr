"""Preset Pydantic schemas, dynamic JSON Schema validation, and grounding models for /api/extract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, create_model

from layout_md_ocr.schemas.response import ObjectBlock, ProcessingMetadata


class InvoiceLineItem(BaseModel):
    description: str = Field(..., description="Item or service description")
    quantity: float | None = Field(default=None, description="Quantity")
    unit_price: float | None = Field(default=None, description="Price per unit")
    amount: float | None = Field(default=None, description="Line total amount")


class InvoiceSchema(BaseModel):
    """Structured schema for VAT / commercial invoices (supports Vietnamese & English)."""

    invoice_number: str | None = Field(default=None, description="Invoice number / Số hóa đơn")
    invoice_date: str | None = Field(default=None, description="Issue date / Ngày hóa đơn")
    seller_name: str | None = Field(default=None, description="Seller / Đơn vị bán hàng")
    seller_tax_id: str | None = Field(default=None, description="Seller tax code / Mã số thuế bán")
    buyer_name: str | None = Field(default=None, description="Buyer / Đơn vị mua hàng")
    buyer_tax_id: str | None = Field(default=None, description="Buyer tax code / Mã số thuế mua")
    currency: str | None = Field(default=None, description="Currency code (VND, USD, EUR...)")
    subtotal: float | None = Field(default=None, description="Pre-tax subtotal / Cộng tiền hàng")
    tax_amount: float | None = Field(default=None, description="VAT / Tax amount / Tiền thuế GTGT")
    total_amount: float | None = Field(
        default=None, description="Grand total / Tổng cộng tiền thanh toán"
    )
    line_items: list[InvoiceLineItem] = Field(default_factory=list, description="Line items")


class ReceiptItem(BaseModel):
    name: str = Field(..., description="Purchased item name")
    quantity: float | None = Field(default=None)
    price: float | None = Field(default=None)


class ReceiptSchema(BaseModel):
    """Structured schema for retail / POS receipts."""

    merchant_name: str | None = Field(default=None)
    receipt_number: str | None = Field(default=None)
    date: str | None = Field(default=None)
    payment_method: str | None = Field(default=None)
    currency: str | None = Field(default=None)
    total_amount: float | None = Field(default=None)
    items: list[ReceiptItem] = Field(default_factory=list)


class FormSchema(BaseModel):
    """Structured schema for administrative / application forms."""

    form_title: str | None = Field(default=None, description="Title of the form")
    form_code: str | None = Field(default=None, description="Official form number / Mẫu số")
    applicant_name: str | None = Field(default=None, description="Full name / Họ và tên")
    date: str | None = Field(default=None, description="Submission / signing date")
    reference_number: str | None = Field(default=None, description="Application / reference ID")
    fields: dict[str, Any] = Field(
        default_factory=dict, description="Additional extracted key-value pairs"
    )


class IDDocumentSchema(BaseModel):
    """Structured schema for ID cards, certificates, and official credentials."""

    document_type: str | None = Field(default=None)
    document_number: str | None = Field(default=None)
    full_name: str | None = Field(default=None)
    date_of_birth: str | None = Field(default=None)
    issue_date: str | None = Field(default=None)
    expiry_date: str | None = Field(default=None)
    issuing_authority: str | None = Field(default=None)
    address: str | None = Field(default=None)


PRESET_SCHEMAS: dict[str, type[BaseModel]] = {
    "invoice": InvoiceSchema,
    "receipt": ReceiptSchema,
    "form": FormSchema,
    "id_document": IDDocumentSchema,
}


class FieldGrounding(BaseModel):
    field_path: str = Field(..., description="Dot/index path to the extracted field")
    value: Any = Field(..., description="Validated field value")
    bbox: list[int] | None = Field(
        default=None, description="Source bounding box [x1, y1, x2, y2] on the page"
    )
    page: int | None = Field(default=None, description="1-based page number of the source block")
    block_id: str | None = Field(default=None, description="Matched block identifier (e.g. 'B3')")
    source_text: str | None = Field(default=None, description="Text snippet from the source block")
    match_method: str = Field(
        default="unmatched",
        description="Grounding provenance: 'vlm_block_ref', 'text_grounding', or 'unmatched'",
    )


class IndexedBlock(ObjectBlock):
    block_id: str = Field(..., description="Unique block ID referenced by field groundings")


class ExtractResponse(BaseModel):
    preset: str | None = Field(default=None, description="Preset schema name if used")
    data: dict[str, Any] = Field(..., description="Pydantic-validated extracted JSON data")
    fields: list[FieldGrounding] = Field(
        default_factory=list,
        description="Per-field values annotated with grounded source bounding boxes",
    )
    validation_status: str = Field(default="valid", description="Pydantic validation status")
    blocks: list[IndexedBlock] = Field(
        default_factory=list, description="Detected OCR blocks indexed by block_id"
    )
    metadata: ProcessingMetadata


def _json_schema_type_to_python(prop_schema: dict[str, Any], field_name: str) -> Any:
    """Convert a JSON Schema property specification into a Python typing annotation for Pydantic."""
    raw_type = prop_schema.get("type")
    nullable = False

    if isinstance(raw_type, list):
        nullable = "null" in raw_type
        non_null = [t for t in raw_type if t != "null"]
        raw_type = non_null[0] if non_null else None

    if "anyOf" in prop_schema and isinstance(prop_schema["anyOf"], list):
        sub_types = []
        for option in prop_schema["anyOf"]:
            if isinstance(option, dict):
                if option.get("type") == "null":
                    nullable = True
                else:
                    sub_types.append(_json_schema_type_to_python(option, field_name))
        py_type: Any = sub_types[0] if sub_types else Any
        return py_type | None if nullable else py_type

    if raw_type == "string":
        py_type = str
    elif raw_type == "integer":
        py_type = int
    elif raw_type == "number":
        py_type = float
    elif raw_type == "boolean":
        py_type = bool
    elif raw_type == "array":
        items_schema = prop_schema.get("items")
        if isinstance(items_schema, dict):
            item_type = _json_schema_type_to_python(items_schema, f"{field_name}_item")
            py_type = list[item_type]  # type: ignore[valid-type]
        else:
            py_type = list[Any]
    elif raw_type == "object":
        if isinstance(prop_schema.get("properties"), dict):
            py_type = build_pydantic_model_from_json_schema(
                prop_schema, model_name=f"{field_name.title().replace('_', '')}Model"
            )
        else:
            py_type = dict[str, Any]
    else:
        py_type = Any

    return py_type | None if nullable else py_type


def build_pydantic_model_from_json_schema(
    json_schema: dict[str, Any], model_name: str = "CustomExtractSchema"
) -> type[BaseModel]:
    """Dynamically build a Pydantic v2 BaseModel from a standard JSON Schema object."""
    if not isinstance(json_schema, dict):
        raise TypeError("JSON Schema must be a JSON object.")

    schema_type = json_schema.get("type", "object")
    if schema_type != "object":
        raise ValueError("Top-level JSON Schema 'type' must be 'object'.")

    properties = json_schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        raise ValueError("JSON Schema must define a non-empty 'properties' object.")

    required_fields = set(json_schema.get("required") or [])
    model_fields: dict[str, Any] = {}

    for prop_name, prop_spec in properties.items():
        if not isinstance(prop_spec, dict):
            raise TypeError(f"Schema property '{prop_name}' must be an object.")
        py_type = _json_schema_type_to_python(prop_spec, prop_name)
        desc = prop_spec.get("description")
        if prop_name in required_fields:
            model_fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            default_val = prop_spec.get("default")
            model_fields[prop_name] = (py_type | None, Field(default=default_val, description=desc))

    return create_model(model_name, **model_fields)
