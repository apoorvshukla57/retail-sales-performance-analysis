# Power BI Data Model

## Model architecture
- Fact table: FactRetailTransactions
- Dimensions: DimDate, DimProduct, DimCustomer, DimCountry
- Star schema, single-direction relationships from dimensions to fact.

## Relationships
- DimDate[Date] -> FactRetailTransactions[InvoiceDate]
- DimProduct[StockCode] -> FactRetailTransactions[StockCode]
- DimCustomer[Customer ID] -> FactRetailTransactions[Customer ID]
- DimCountry[Country] -> FactRetailTransactions[Country]

## Key definitions
- Standard Sales Revenue = SUM(standard_sales_value)
- Merchandise Revenue = SUM(merchandise_sales_value)
- Customer ID is nullable BIGINT; missing values map to blank in DimCustomer.
- DimCountry key is normalized: trim + Unknown for missing/blank.
- Revenue Shapley decomposition is sourced from Python export, not recomputed in DAX.
- Duplicate flag: is_duplicate_within_source.
```
Standard Sales Revenue = SUM(standard_sales_value)
```
See full measure list in scripts/powerbi_measures.dax.

## Known limitations
- ODBC driver must be installed for DuckDB connectivity.
- DirectQuery not verified.
