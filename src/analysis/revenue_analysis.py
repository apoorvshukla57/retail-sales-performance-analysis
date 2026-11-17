
"""Revenue analysis for the Online Retail II analytical dataset."""

from itertools import permutations
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Invoice",
    "InvoiceDate",
    "Quantity",
    "standard_sales_value",
    "is_standard_sale",
}


def _validate_sales_data(df: pd.DataFrame) -> None:
    """Validate the analytical DataFrame schema and numeric fields."""
    missing = REQUIRED_COLUMNS.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_bool_dtype(df["is_standard_sale"]):
        raise ValueError("'is_standard_sale' must have boolean dtype.")

    for column in ("Quantity", "standard_sales_value"):
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"'{column}' must be numeric.")

        values = df[column].dropna().to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"'{column}' contains non-finite values.")

    standard = df.loc[df["is_standard_sale"]]

    required_standard_columns = [
        "Invoice",
        "InvoiceDate",
        "Quantity",
        "standard_sales_value",
    ]

    if standard[required_standard_columns].isna().any().any():
        raise ValueError(
            "Standard-sale records contain missing required values."
        )

    if not standard.empty:
        if (standard["Quantity"] <= 0).any():
            raise ValueError(
                "Standard-sale quantities must be positive."
            )

        if (standard["standard_sales_value"] < 0).any():
            raise ValueError(
                "Standard-sale values cannot be negative."
            )


def _standard_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Return standard-sale records without modifying the input."""
    _validate_sales_data(df)

    return df.loc[df["is_standard_sale"]].copy()


def _calculate_metrics(
    revenue: float,
    orders: int,
    units: float,
) -> dict[str, float | int]:
    """Calculate revenue decomposition metrics."""
    return {
        "standard_sales_revenue": float(revenue),
        "standard_sales_order_count": int(orders),
        "standard_sales_units": float(units),
        "average_order_value": (
            float(revenue / orders) if orders else np.nan
        ),
        "units_per_order": (
            float(units / orders) if orders else np.nan
        ),
        "average_selling_price": (
            float(revenue / units) if units else np.nan
        ),
    }


def analyze_revenue_over_time(
    df: pd.DataFrame,
    period: str = "M",
) -> pd.DataFrame:
    """Calculate standard-sales performance metrics by time period.

    Args:
        df: Prepared analytical DataFrame.
        period: Pandas period frequency, such as 'D', 'W', 'M', 'Q', or 'Y'.

    Returns:
        Chronologically ordered period-level performance metrics.
    """
    sales = _standard_sales(df)

    columns = [
        "sales_period",
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
        "average_order_value",
        "units_per_order",
        "average_selling_price",
        "revenue_growth_pct",
    ]

    if sales.empty:
        return pd.DataFrame(columns=columns)

    sales["sales_period"] = (
        pd.to_datetime(sales["InvoiceDate"])
        .dt.to_period(period)
        .dt.to_timestamp()
    )

    grouped = (
        sales.groupby("sales_period", sort=True)
        .agg(
            standard_sales_revenue=("standard_sales_value", "sum"),
            standard_sales_order_count=("Invoice", "nunique"),
            standard_sales_units=("Quantity", "sum"),
        )
        .reset_index()
    )

    grouped["average_order_value"] = (
        grouped["standard_sales_revenue"]
        / grouped["standard_sales_order_count"].replace(0, np.nan)
    )

    grouped["units_per_order"] = (
        grouped["standard_sales_units"]
        / grouped["standard_sales_order_count"].replace(0, np.nan)
    )

    grouped["average_selling_price"] = (
        grouped["standard_sales_revenue"]
        / grouped["standard_sales_units"].replace(0, np.nan)
    )

    grouped["revenue_growth_pct"] = (
        grouped["standard_sales_revenue"].pct_change(fill_method=None)
        * 100
    )

    return grouped[columns]


def _shapley_contributions(
    old_values: tuple[float, float, float],
    new_values: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Calculate exact three-factor Shapley contributions.

    Factors:
        1. Order volume.
        2. Units per order.
        3. Average selling price.
    """
    contributions = np.zeros(3, dtype=float)
    factor_permutations = list(permutations(range(3)))

    for permutation in factor_permutations:
        current = list(old_values)

        for factor in permutation:
            before = current[0] * current[1] * current[2]

            current[factor] = new_values[factor]

            after = current[0] * current[1] * current[2]

            contributions[factor] += after - before

    contributions /= len(factor_permutations)

    return tuple(float(value) for value in contributions)


def decompose_revenue_change(
    monthly_df: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose consecutive-period revenue changes using Shapley values.

    Revenue identity:
        Revenue = Orders * Units per Order * Average Selling Price

    Periods with zero orders or zero units cannot be decomposed reliably.
    Such comparisons are retained with a status and NaN contributions.
    """
    required = {
        "sales_month",
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
    }

    missing = required.difference(monthly_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = monthly_df.copy()

    if data["sales_month"].isna().any():
        raise ValueError("'sales_month' contains missing values.")

    data["sales_month"] = pd.to_datetime(
        data["sales_month"],
        errors="raise",
    )

    numeric_columns = [
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"'{column}' contains non-finite values."
            )

    if data["sales_month"].duplicated().any():
        raise ValueError(
            "'sales_month' must contain unique periods."
        )

    if (
        (data["standard_sales_order_count"] < 0).any()
        or (data["standard_sales_units"] < 0).any()
        or (data["standard_sales_revenue"] < 0).any()
    ):
        raise ValueError(
            "Revenue, orders, and units cannot be negative."
        )

    if not np.equal(
        data["standard_sales_order_count"],
        np.floor(data["standard_sales_order_count"]),
    ).all():
        raise ValueError("Order counts must be integers.")

    data = (
        data.sort_values("sales_month")
        .reset_index(drop=True)
    )

    results: list[dict[str, Any]] = []

    for index in range(1, len(data)):
        previous = data.iloc[index - 1]
        current = data.iloc[index]

        old_revenue = float(
            previous["standard_sales_revenue"]
        )
        new_revenue = float(
            current["standard_sales_revenue"]
        )

        old_orders = int(
            previous["standard_sales_order_count"]
        )
        new_orders = int(
            current["standard_sales_order_count"]
        )

        old_units = float(
            previous["standard_sales_units"]
        )
        new_units = float(
            current["standard_sales_units"]
        )

        row: dict[str, Any] = {
            "previous_period": previous["sales_month"],
            "current_period": current["sales_month"],
            "previous_revenue": old_revenue,
            "current_revenue": new_revenue,
            "revenue_change": new_revenue - old_revenue,
            "revenue_growth_pct": (
                (new_revenue / old_revenue - 1) * 100
                if old_revenue != 0
                else np.nan
            ),
            "order_volume_contribution": np.nan,
            "units_per_order_contribution": np.nan,
            "average_selling_price_contribution": np.nan,
            "decomposition_status": "calculated",
        }

        if (
            old_orders == 0
            or new_orders == 0
            or old_units == 0
            or new_units == 0
        ):
            row["decomposition_status"] = (
                "not_comparable_zero_order_period"
            )

        else:
            old_factors = (
                float(old_orders),
                old_units / old_orders,
                old_revenue / old_units,
            )

            new_factors = (
                float(new_orders),
                new_units / new_orders,
                new_revenue / new_units,
            )

            contributions = _shapley_contributions(
                old_factors,
                new_factors,
            )

            row["order_volume_contribution"] = (
                contributions[0]
            )

            row["units_per_order_contribution"] = (
                contributions[1]
            )

            row["average_selling_price_contribution"] = (
                contributions[2]
            )

            reconciled = sum(contributions)

            if not np.isclose(
                reconciled,
                new_revenue - old_revenue,
                rtol=1e-9,
                atol=1e-8,
            ):
                raise ArithmeticError(
                    "Shapley contributions do not reconcile "
                    "to the observed revenue change."
                )

        results.append(row)

    return pd.DataFrame(results)


def revenue_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate an overall standard-sales performance summary."""
    sales = _standard_sales(df)

    revenue = float(
        sales["standard_sales_value"].sum()
    )

    orders = int(
        sales["Invoice"].nunique()
    )

    units = float(
        sales["Quantity"].sum()
    )

    result = _calculate_metrics(
        revenue,
        orders,
        units,
    )

    result["standard_sales_line_count"] = int(
        len(sales)
    )

    return result
