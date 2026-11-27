# Power BI Implementation Checklist

## Data connection
- Use ODBC DSN RetailAnalytics_DuckDB (Import mode)
- Load FactRetailTransactions and create DimDate, DimProduct, DimCustomer, DimCountry via Power Query.

## Relationships
- DimDate[Date] -> FactRetailTransactions[InvoiceDate] (1:*)
- DimProduct[StockCode] -> FactRetailTransactions[StockCode] (1:*)
- DimCustomer[Customer ID] -> FactRetailTransactions[Customer ID] (1:*, nullable BIGINT)
- DimCountry[country] -> FactRetailTransactions[Country] (1:*, normalized)

## DAX measures
- See docs/powerbi_measures.dax

## Shapley export
- Import RevenueDecomposition from data/exports (if present) as separate table.

## Validation
- Reconcile Standard Sales Revenue to DuckDB view.
- Verify relationship integrity and row counts.
