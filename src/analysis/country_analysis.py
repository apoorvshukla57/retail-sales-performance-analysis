
"""Country-level retail sales performance analysis.

Provides country-level performance, rankings, monthly trends, period
comparisons, lifecycle revenue reconciliation, revenue concentration,
and transaction diagnostics.

Missing country values are retained in an explicit "Unknown" bucket.
Standard-sales and merchandise-sales metrics remain separate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Invoice",
    "InvoiceDate",
    "Country",
    "Quantity",
    "Price",
    "standard_sales_value",
    "merchandise_sales_value",
    "merchandise_quantity",
    "is_standard_sale",
    "is_merchandise_sale",
    "is_cancellation_invoice",
    "is_negative_quantity",
    "is_zero_quantity",
    "is_negative_price",
    "is_zero_price",
    "is_accounting_adjustment",
}

DEFAULT_PREVIOUS_START = pd.Timestamp("2010-01-01")
DEFAULT_PREVIOUS_END = pd.Timestamp("2010-12-01")
DEFAULT_CURRENT_START = pd.Timestamp("2011-01-01")
DEFAULT_CURRENT_END = pd.Timestamp("2011-12-01")

RECONCILIATION_RTOL = 1e-9
RECONCILIATION_ATOL = 1e-8

PERIOD_MAP = {
    "M": "M",
    "ME": "M",
    "Q": "Q",
    "QE": "Q",
    "W": "W",
    "D": "D",
}


def _validate_country_data(df: pd.DataFrame) -> None:
    """Validate the prepared analytical DataFrame."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.columns.duplicated().any():
        raise ValueError("DataFrame contains duplicate column names.")

    boolean_columns = [
        "is_standard_sale",
        "is_merchandise_sale",
        "is_cancellation_invoice",
        "is_negative_quantity",
        "is_zero_quantity",
        "is_negative_price",
        "is_zero_price",
        "is_accounting_adjustment",
    ]

    for column in boolean_columns:
        if not pd.api.types.is_bool_dtype(df[column]):
            raise ValueError(f"'{column}' must have boolean dtype.")
        if df[column].isna().any():
            raise ValueError(f"'{column}' contains missing values.")

    numeric_columns = [
        "Quantity",
        "Price",
        "standard_sales_value",
        "merchandise_sales_value",
        "merchandise_quantity",
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"'{column}' must be numeric.")

    for flag, columns in (
        (
            "is_standard_sale",
            ["Invoice", "InvoiceDate", "Quantity", "standard_sales_value"],
        ),
        (
            "is_merchandise_sale",
            ["Invoice", "InvoiceDate", "merchandise_quantity",
             "merchandise_sales_value"],
        ),
    ):
        eligible = df.loc[df[flag]]

        for column in columns:
            if eligible[column].isna().any():
                raise ValueError(
                    f"'{column}' contains missing values in {flag} records."
                )

        for column in (
            ["Quantity", "standard_sales_value"]
            if flag == "is_standard_sale"
            else ["merchandise_quantity", "merchandise_sales_value"]
        ):
            values = eligible[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"'{column}' contains non-finite values in {flag} records."
                )

    standard = df.loc[df["is_standard_sale"]]
    if not standard.empty:
        if (standard["Quantity"] <= 0).any():
            raise ValueError("Standard-sale quantities must be positive.")
        if (standard["standard_sales_value"] < 0).any():
            raise ValueError("Standard-sales values must not be negative.")

    merchandise = df.loc[df["is_merchandise_sale"]]
    if not merchandise.empty:
        if (merchandise["merchandise_quantity"] <= 0).any():
            raise ValueError("Merchandise quantities must be positive.")
        if (merchandise["merchandise_sales_value"] < 0).any():
            raise ValueError("Merchandise-sales values must not be negative.")

    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        raise ValueError("'InvoiceDate' must be datetime64 dtype.")

    if standard["InvoiceDate"].isna().any():
        raise ValueError("Standard-sale records contain missing InvoiceDate.")

    if merchandise["InvoiceDate"].isna().any():
        raise ValueError("Merchandise-sale records contain missing InvoiceDate.")


def _normalize_country(series: pd.Series) -> pd.Series:
    """Normalize missing and whitespace-only country values."""

    result = series.astype("string").str.strip()
    return result.fillna("Unknown").replace("", "Unknown")


def _validate_positive_integer(n: int, param_name: str = "n") -> None:
    """Require a positive integer, excluding booleans."""

    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"'{param_name}' must be a positive integer.")

    if n <= 0:
        raise ValueError(f"'{param_name}' must be a positive integer.")


def _validate_date_bounds(
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    prefix: str = "",
) -> None:
    """Validate date boundaries and timezone compatibility."""

    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if value is not None and pd.isna(value):
            raise ValueError(f"{prefix}{name} cannot be NaT.")

    if start_date is None or end_date is None:
        return

    start_tz = getattr(start_date, "tz", None)
    end_tz = getattr(end_date, "tz", None)

    if start_tz != end_tz:
        raise ValueError(
            f"{prefix}date boundaries must have matching timezones."
        )

    if start_date >= end_date:
        raise ValueError(f"{prefix}start_date must precede end_date.")


def _coerce_date(value: pd.Timestamp | str | None):
    if isinstance(value, str):
        return pd.Timestamp(value)
    return value


def _standard_country_sales(
    df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return standard-sale rows with normalized country names."""

    _validate_date_bounds(start_date, end_date)

    invoice_tz = getattr(df["InvoiceDate"].dtype, "tz", None)

    for name, bound in (("start_date", start_date), ("end_date", end_date)):
        if bound is not None and getattr(bound, "tz", None) != invoice_tz:
            raise ValueError(
                f"{name} timezone must match InvoiceDate timezone."
            )

    result = df.loc[df["is_standard_sale"]].copy()
    result["country"] = _normalize_country(result["Country"])

    if start_date is not None:
        result = result.loc[result["InvoiceDate"] >= start_date]
    if end_date is not None:
        result = result.loc[result["InvoiceDate"] < end_date]

    return result


def _merchandise_country_sales(
    df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return merchandise-sale rows with normalized country names."""

    _validate_date_bounds(start_date, end_date)

    invoice_tz = getattr(df["InvoiceDate"].dtype, "tz", None)

    for name, bound in (("start_date", start_date), ("end_date", end_date)):
        if bound is not None and getattr(bound, "tz", None) != invoice_tz:
            raise ValueError(
                f"{name} timezone must match InvoiceDate timezone."
            )

    result = df.loc[df["is_merchandise_sale"]].copy()
    result["country"] = _normalize_country(result["Country"])

    if start_date is not None:
        result = result.loc[result["InvoiceDate"] >= start_date]
    if end_date is not None:
        result = result.loc[result["InvoiceDate"] < end_date]

    return result


def _weighted_asp(revenue: float, units: float) -> float:
    """Return weighted ASP, or NaN when units are zero."""

    if units == 0:
        return np.nan
    return float(revenue / units)


def _country_aggregation(
    df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate standard and merchandise metrics by normalized country.

    Standard and merchandise eligibility are treated independently. All
    countries present in the (optionally date-filtered) transaction
    population are retained, including those with no eligible sales.
    """

    standard = _standard_country_sales(df, start_date, end_date)
    merchandise = _merchandise_country_sales(df, start_date, end_date)

    # Full country population from the relevant transaction rows.
    base = df.copy()
    if start_date is not None:
        base = base.loc[base["InvoiceDate"] >= start_date]
    if end_date is not None:
        base = base.loc[base["InvoiceDate"] < end_date]
    base["country"] = _normalize_country(base["Country"])
    population = pd.DataFrame({"country": base["country"].unique()})

    standard_metrics = (
        standard.groupby("country", as_index=False)
        .agg(
            standard_revenue=("standard_sales_value", "sum"),
            standard_orders=("Invoice", "nunique"),
            standard_units=("Quantity", "sum"),
        )
        if not standard.empty
        else pd.DataFrame(
            columns=["country", "standard_revenue", "standard_orders", "standard_units"]
        )
    )

    merchandise_metrics = (
        merchandise.groupby("country", as_index=False)
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            merchandise_orders=("Invoice", "nunique"),
            merchandise_units=("merchandise_quantity", "sum"),
            merchandise_sale_lines=("Invoice", "size"),
        )
        if not merchandise.empty
        else pd.DataFrame(
            columns=[
                "country",
                "merchandise_revenue",
                "merchandise_orders",
                "merchandise_units",
                "merchandise_sale_lines",
            ]
        )
    )

    result = population.merge(standard_metrics, on="country", how="left")
    result = result.merge(merchandise_metrics, on="country", how="left")

    numeric = [
        "standard_revenue",
        "standard_orders",
        "standard_units",
        "merchandise_revenue",
        "merchandise_orders",
        "merchandise_units",
        "merchandise_sale_lines",
    ]
    result[numeric] = result[numeric].fillna(0)

    result["standard_aov"] = result["standard_revenue"].div(
        result["standard_orders"].replace(0, np.nan)
    )
    result["standard_asp"] = result["standard_revenue"].div(
        result["standard_units"].replace(0, np.nan)
    )
    result["merchandise_aov"] = result["merchandise_revenue"].div(
        result["merchandise_orders"].replace(0, np.nan)
    )
    result["merchandise_asp"] = result["merchandise_revenue"].div(
        result["merchandise_units"].replace(0, np.nan)
    )

    total = result["standard_revenue"].sum()
    result["standard_revenue_share_pct"] = (
        result["standard_revenue"] / total * 100 if total > 0 else 0.0
    )

    return result.sort_values(
        ["standard_revenue", "country"], ascending=[False, True]
    ).reset_index(drop=True)


def country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize standard and merchandise performance by country."""

    _validate_country_data(df)
    return _country_aggregation(df)


def top_countries(
    df: pd.DataFrame,
    n: int = 10,
    metric: str = "standard_revenue",
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Rank countries by a supported performance metric."""

    _validate_country_data(df)
    _validate_positive_integer(n)
    start_date = _coerce_date(start_date)
    end_date = _coerce_date(end_date)
    _validate_date_bounds(start_date, end_date)

    supported = {
        "standard_revenue",
        "standard_orders",
        "standard_units",
        "merchandise_revenue",
        "merchandise_orders",
        "merchandise_units",
    }
    if metric not in supported:
        raise ValueError(f"Unsupported metric: {metric}")

    if start_date is None and end_date is None:
        result = country_summary(df)
    else:
        standard = _standard_country_sales(df, start_date, end_date)
        merchandise = _merchandise_country_sales(df, start_date, end_date)

        result = _aggregate_country_period(standard, merchandise)

    if result.empty:
        return result

    return result.sort_values(
        [metric, "country"],
        ascending=[False, True],
    ).head(n).reset_index(drop=True)


def _aggregate_country_period(
    standard: pd.DataFrame,
    merchandise: pd.DataFrame,
) -> pd.DataFrame:
    """Combine separately filtered standard and merchandise metrics."""

    std = (
        standard.groupby("country", as_index=False)
        .agg(
            standard_revenue=("standard_sales_value", "sum"),
            standard_orders=("Invoice", "nunique"),
            standard_units=("Quantity", "sum"),
        )
    )

    merch = (
        merchandise.groupby("country", as_index=False)
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            merchandise_orders=("Invoice", "nunique"),
            merchandise_units=("merchandise_quantity", "sum"),
            merchandise_sale_lines=("Invoice", "size"),
        )
    )

    result = std.merge(merch, on="country", how="outer")
    if result.empty:
        return country_summary_empty()

    numeric = result.select_dtypes(include="number").columns
    result[numeric] = result[numeric].fillna(0)

    result["standard_aov"] = (
        result["standard_revenue"]
        .div(result["standard_orders"].replace(0, np.nan))
    )
    result["standard_asp"] = (
        result["standard_revenue"]
        .div(result["standard_units"].replace(0, np.nan))
    )
    result["merchandise_aov"] = (
        result["merchandise_revenue"]
        .div(result["merchandise_orders"].replace(0, np.nan))
    )
    result["merchandise_asp"] = (
        result["merchandise_revenue"]
        .div(result["merchandise_units"].replace(0, np.nan))
    )

    total = result["standard_revenue"].sum()
    result["standard_revenue_share_pct"] = (
        result["standard_revenue"] / total * 100 if total > 0 else 0.0
    )

    return result


def country_summary_empty() -> pd.DataFrame:
    """Return the standard empty country summary schema."""

    return pd.DataFrame(
        columns=[
            "country",
            "standard_revenue",
            "standard_orders",
            "standard_units",
            "standard_aov",
            "standard_asp",
            "merchandise_revenue",
            "merchandise_orders",
            "merchandise_units",
            "merchandise_aov",
            "merchandise_asp",
            "merchandise_sale_lines",
            "standard_revenue_share_pct",
        ]
    )


def country_monthly_performance(
    df: pd.DataFrame,
    period: str = "M",
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Calculate monthly or other period-level country performance."""

    _validate_country_data(df)
    period = PERIOD_MAP.get(period, period)
    if period not in {"M", "Q", "W", "D"}:
        raise ValueError("period must be one of M, Q, W, or D.")

    start_date = _coerce_date(start_date)
    end_date = _coerce_date(end_date)
    _validate_date_bounds(start_date, end_date)

    standard = _standard_country_sales(df, start_date, end_date)
    merchandise = _merchandise_country_sales(df, start_date, end_date)

    columns = [
        "sales_period",
        "country",
        "standard_revenue",
        "standard_orders",
        "standard_units",
        "standard_aov",
        "standard_asp",
        "merchandise_revenue",
        "merchandise_orders",
        "merchandise_units",
        "merchandise_aov",
        "merchandise_asp",
        "merchandise_sale_lines",
    ]

    if standard.empty and merchandise.empty:
        return pd.DataFrame(columns=columns)

    for frame in (standard, merchandise):
        if not frame.empty:
            frame["sales_period"] = (
                frame["InvoiceDate"].dt.to_period(period).dt.to_timestamp()
            )

    std = (
        standard.groupby(["sales_period", "country"], as_index=False)
        .agg(
            standard_revenue=("standard_sales_value", "sum"),
            standard_orders=("Invoice", "nunique"),
            standard_units=("Quantity", "sum"),
        )
    )

    merch = (
        merchandise.groupby(["sales_period", "country"], as_index=False)
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            merchandise_orders=("Invoice", "nunique"),
            merchandise_units=("merchandise_quantity", "sum"),
            merchandise_sale_lines=("Invoice", "size"),
        )
    )

    result = std.merge(
        merch,
        on=["sales_period", "country"],
        how="outer",
    )

    numeric = result.select_dtypes(include="number").columns
    result[numeric] = result[numeric].fillna(0)

    result["standard_aov"] = (
        result["standard_revenue"]
        .div(result["standard_orders"].replace(0, np.nan))
    )
    result["standard_asp"] = (
        result["standard_revenue"]
        .div(result["standard_units"].replace(0, np.nan))
    )
    result["merchandise_aov"] = (
        result["merchandise_revenue"]
        .div(result["merchandise_orders"].replace(0, np.nan))
    )
    result["merchandise_asp"] = (
        result["merchandise_revenue"]
        .div(result["merchandise_units"].replace(0, np.nan))
    )

    return result.sort_values(
        ["sales_period", "country"]
    ).reset_index(drop=True)


def compare_country_performance(
    df: pd.DataFrame,
    previous_start: pd.Timestamp | str = DEFAULT_PREVIOUS_START,
    previous_end: pd.Timestamp | str = DEFAULT_PREVIOUS_END,
    current_start: pd.Timestamp | str = DEFAULT_CURRENT_START,
    current_end: pd.Timestamp | str = DEFAULT_CURRENT_END,
) -> dict[str, object]:
    """Compare country performance and classify observed activity."""

    _validate_country_data(df)
    previous_start = _coerce_date(previous_start)
    previous_end = _coerce_date(previous_end)
    current_start = _coerce_date(current_start)
    current_end = _coerce_date(current_end)

    _validate_date_bounds(previous_start, previous_end, "previous_")
    _validate_date_bounds(current_start, current_end, "current_")

    previous = _standard_country_sales(df, previous_start, previous_end)
    current = _standard_country_sales(df, current_start, current_end)

    def aggregate(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(
                columns=[
                    "country",
                    f"{prefix}_revenue",
                    f"{prefix}_orders",
                    f"{prefix}_units",
                ]
            )

        return (
            frame.groupby("country", as_index=False)
            .agg(
                **{
                    f"{prefix}_revenue": ("standard_sales_value", "sum"),
                    f"{prefix}_orders": ("Invoice", "nunique"),
                    f"{prefix}_units": ("Quantity", "sum"),
                }
            )
        )

    prev = aggregate(previous, "previous")
    curr = aggregate(current, "current")

    merged = prev.merge(curr, on="country", how="outer")

    numeric = [
        column for column in merged.columns if column != "country"
    ]
    merged[numeric] = merged[numeric].fillna(0)

    if merged.empty:
        details = pd.DataFrame(
            columns=[
                "country",
                "country_status",
                "previous_revenue",
                "current_revenue",
                "revenue_change",
                "revenue_growth_pct",
                "previous_orders",
                "current_orders",
                "previous_units",
                "current_units",
            ]
        )
    else:
        has_previous = merged["previous_revenue"] > 0
        has_current = merged["current_revenue"] > 0

        merged["country_status"] = np.select(
            [
                ~has_previous & has_current,
                has_previous & has_current,
                has_previous & ~has_current,
            ],
            ["new", "continuing", "inactive"],
            default="unclassified",
        )

        merged["revenue_change"] = (
            merged["current_revenue"] - merged["previous_revenue"]
        )
        merged["revenue_growth_pct"] = (
            merged["revenue_change"]
            .div(merged["previous_revenue"].replace(0, np.nan))
            .mul(100)
        )

        merged["_abs_change"] = merged["revenue_change"].abs()
        details = merged.sort_values(
            ["_abs_change", "country"],
            ascending=[False, True],
        ).drop(columns="_abs_change").reset_index(drop=True)

    transition_counts = {
        status: int((details["country_status"] == status).sum())
        for status in ("new", "continuing", "inactive")
    }

    transition_revenue = {
        "new_current": float(
            details.loc[
                details["country_status"] == "new", "current_revenue"
            ].sum()
        ),
        "continuing_previous": float(
            details.loc[
                details["country_status"] == "continuing", "previous_revenue"
            ].sum()
        ),
        "continuing_current": float(
            details.loc[
                details["country_status"] == "continuing", "current_revenue"
            ].sum()
        ),
        "inactive_previous": float(
            details.loc[
                details["country_status"] == "inactive", "previous_revenue"
            ].sum()
        ),
    }

    previous_revenue = float(details["previous_revenue"].sum())
    current_revenue = float(details["current_revenue"].sum())

    identified_change = (
        transition_revenue["new_current"]
        + transition_revenue["continuing_current"]
        - transition_revenue["continuing_previous"]
        - transition_revenue["inactive_previous"]
    )

    return {
        "previous_period": {
            "start": previous_start,
            "end": previous_end,
            "country_count": int((details["previous_revenue"] > 0).sum()),
            "revenue": previous_revenue,
            "orders": int(previous["Invoice"].nunique()),
            "units": float(previous["Quantity"].sum()),
        },
        "current_period": {
            "start": current_start,
            "end": current_end,
            "country_count": int((details["current_revenue"] > 0).sum()),
            "revenue": current_revenue,
            "orders": int(current["Invoice"].nunique()),
            "units": float(current["Quantity"].sum()),
        },
        "transition_counts": transition_counts,
        "transition_revenue": transition_revenue,
        "reconciliation": {
            "actual_revenue_change": current_revenue - previous_revenue,
            "identified_revenue_change": identified_change,
            "difference": (
                current_revenue - previous_revenue - identified_change
            ),
            "verified": bool(
                np.isclose(
                    current_revenue - previous_revenue,
                    identified_change,
                    rtol=RECONCILIATION_RTOL,
                    atol=RECONCILIATION_ATOL,
                )
            ),
        },
        "country_comparison": details,
    }


def decompose_country_revenue_change(
    comparison: dict[str, object],
) -> dict[str, float | bool]:
    """Return the lifecycle-based country revenue change decomposition."""

    reconciliation = comparison["reconciliation"]

    return {
        "new_country_revenue": float(
            comparison["transition_revenue"]["new_current"]
        ),
        "continuing_country_change": float(
            comparison["transition_revenue"]["continuing_current"]
            - comparison["transition_revenue"]["continuing_previous"]
        ),
        "inactive_country_revenue_lost": float(
            comparison["transition_revenue"]["inactive_previous"]
        ),
        "actual_revenue_change": float(
            reconciliation["actual_revenue_change"]
        ),
        "identified_revenue_change": float(
            reconciliation["identified_revenue_change"]
        ),
        "verified": bool(reconciliation["verified"]),
    }


def country_revenue_concentration(
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Calculate country revenue shares and cumulative concentration."""

    _validate_country_data(df)
    _validate_positive_integer(top_n, "top_n")

    result = country_summary(df)
    columns = [
        "country",
        "standard_revenue",
        "revenue_share_pct",
        "cumulative_revenue_share_pct",
        "rank",
    ]

    if result.empty:
        return pd.DataFrame(columns=columns)

    result = result.sort_values(
        ["standard_revenue", "country"],
        ascending=[False, True],
    ).copy()

    total = result["standard_revenue"].sum()

    result["revenue_share_pct"] = (
        result["standard_revenue"] / total * 100
        if total > 0
        else 0.0
    )
    result["cumulative_revenue_share_pct"] = (
        result["revenue_share_pct"].cumsum()
    )
    result["rank"] = np.arange(1, len(result) + 1)

    return result.loc[:, columns].head(top_n).reset_index(drop=True)


def country_transaction_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize transaction-quality indicators by normalized country."""

    _validate_country_data(df)

    work = df.copy()
    work["country"] = _normalize_country(work["Country"])

    if "line_value" in work.columns:
        work["_line_value"] = work["line_value"]
    else:
        work["_line_value"] = work["Quantity"] * work["Price"]

    work["_is_cancellation_invoice"] = work["is_cancellation_invoice"]

    cancellation_invoices = (
        work.loc[work["is_cancellation_invoice"]]
        .groupby("country")["Invoice"]
        .nunique()
    )

    result = (
        work.groupby("country", as_index=False)
        .agg(
            transaction_lines=("Invoice", "size"),
            distinct_invoices=("Invoice", "nunique"),
            standard_sale_lines=("is_standard_sale", "sum"),
            merchandise_sale_lines=("is_merchandise_sale", "sum"),
            cancellation_lines=("is_cancellation_invoice", "sum"),
            negative_quantity_lines=("is_negative_quantity", "sum"),
            zero_quantity_lines=("is_zero_quantity", "sum"),
            negative_price_lines=("is_negative_price", "sum"),
            zero_price_lines=("is_zero_price", "sum"),
            accounting_adjustment_lines=("is_accounting_adjustment", "sum"),
            signed_line_value=("_line_value", "sum"),
        )
    )
    result["cancellation_invoices"] = (
        result["country"].map(cancellation_invoices).fillna(0).astype(int)
    )

    return result.sort_values("country").reset_index(drop=True)
