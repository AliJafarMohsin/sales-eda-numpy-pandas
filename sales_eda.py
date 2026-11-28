import os

import numpy as np
import pandas as pd

# Ensure the output data folder exists before saving the cleaned CSV
os.makedirs("data", exist_ok=True)


def create_raw_dataset(n_rows=5000, seed=42):
    """Generate a reproducible retail sales dataset with intentional data issues."""
    # Fix random seed so the synthetic dataset remains identical on every run
    np.random.seed(seed)

    # Create DataFrame with order, region, category, quantity, price, and discount columns
    df = pd.DataFrame(
        {
            "order_id": np.arange(1001, 1001 + n_rows),
            "region": np.random.choice(
                ["North", "South", "East", "West", None],
                size=n_rows,
                p=[0.28, 0.25, 0.22, 0.23, 0.02],
            ),
            "category": np.random.choice(
                ["Electronics", "Clothing", "Home & Kitchen", "Books"],
                size=n_rows,
            ),
            "units_sold": np.random.randint(1, 15, size=n_rows).astype(float),
            "unit_price": np.round(np.random.uniform(200, 5000, size=n_rows), 2),
            "discount_pct": np.random.choice(
                [0, 5, 10, 15, 20, None],
                size=n_rows,
                p=[0.30, 0.20, 0.20, 0.15, 0.10, 0.05],
            ),
        }
    )

    # Inject missing values into units_sold to practice null handling
    df.loc[np.random.choice(df.index, 80, replace=False), "units_sold"] = np.nan

    # Inject extreme high values into unit_price to test outlier detection
    df.loc[np.random.choice(df.index, 12, replace=False), "unit_price"] = np.array(
        [45000, 52000, 48000, 60000] * 3
    )

    # Duplicate the first 15 rows to simulate duplicate order records
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    return df


def clean_and_engineer_features(df):
    """Audit data quality, remove duplicates, fill missing values, and add metrics."""
    print("--- INITIAL DATASET AUDIT ---")
    print("Shape (rows, columns):", df.shape)
    print("Missing Values Before Cleaning:\n", df.isnull().sum())
    print("Duplicate Rows:", df.duplicated().sum())

    # Remove duplicate order_id records while keeping the first occurrence
    cleaned = df.drop_duplicates(subset=["order_id"], keep="first").copy()

    # Replace missing regions with 'Unknown'
    cleaned["region"] = cleaned["region"].fillna("Unknown")

    # Impute missing numeric values with the median to reduce outlier skew
    cleaned["units_sold"] = cleaned["units_sold"].fillna(cleaned["units_sold"].median())
    cleaned["discount_pct"] = cleaned["discount_pct"].fillna(
        cleaned["discount_pct"].median()
    )

    # Calculate gross amount before discount and net revenue after discount
    cleaned["gross_amount"] = np.round(cleaned["units_sold"] * cleaned["unit_price"], 2)
    cleaned["net_revenue"] = np.round(
        cleaned["gross_amount"] * (1 - cleaned["discount_pct"] / 100), 2
    )

    print("\nMissing Values After Cleaning:\n", cleaned.isnull().sum())
    return cleaned


def analyze_data(df):
    """Print KPIs, descriptive stats, IQR outliers, and grouped summaries."""
    print("\n--- OVERALL REVENUE KPIs ---")
    total_orders = len(df)
    total_net_revenue = np.round(df["net_revenue"].sum(), 2)
    avg_order_value = np.round(df["net_revenue"].mean(), 2)

    # Use 'INR' instead of the Rupee symbol to avoid Windows console encoding errors
    print(
        f"Total Orders: {total_orders} | Total Net Revenue: INR {total_net_revenue:,.2f} | AOV: INR {avg_order_value:,.2f}"
    )

    print("\n--- NUMERICAL SUMMARY ---")
    print(
        df[["units_sold", "unit_price", "discount_pct", "gross_amount", "net_revenue"]]
        .describe()
        .round(2)
    )

    # Detect upper unit_price outliers using the 1.5 * IQR rule
    q1 = df["unit_price"].quantile(0.25)
    q3 = df["unit_price"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outliers = df[df["unit_price"] > upper_bound]
    print(
        f"\nUnit Price IQR Upper Bound: {upper_bound:.2f} | High Outliers: {len(outliers)}"
    )

    # Aggregate order count, units, net revenue, and average order value by category
    category_summary = (
        df.groupby("category", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            total_units=("units_sold", "sum"),
            total_revenue=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
        )
        .sort_values(by="total_revenue", ascending=False)
    )
    category_summary["revenue_share_%"] = np.round(
        (category_summary["total_revenue"] / category_summary["total_revenue"].sum())
        * 100,
        2,
    )
    category_summary["avg_order_value"] = np.round(
        category_summary["avg_order_value"], 2
    )

    # Aggregate orders, net revenue, and average discount by region
    region_summary = (
        df.groupby("region", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue=("net_revenue", "sum"),
            avg_discount=("discount_pct", "mean"),
        )
        .sort_values(by="total_revenue", ascending=False)
    )
    region_summary["avg_discount"] = np.round(region_summary["avg_discount"], 2)

    # Aggregate order count, total revenue, and average net revenue by discount tier
    discount_summary = df.groupby("discount_pct", as_index=False).agg(
        orders=("order_id", "count"),
        total_revenue=("net_revenue", "sum"),
        avg_net_revenue=("net_revenue", "mean"),
    )
    discount_summary["avg_net_revenue"] = np.round(
        discount_summary["avg_net_revenue"], 2
    )

    print("\n--- CATEGORY PERFORMANCE ---")
    print(category_summary.to_string(index=False))

    print("\n--- REGIONAL PERFORMANCE ---")
    print(region_summary.to_string(index=False))

    print("\n--- DISCOUNT IMPACT ---")
    print(discount_summary.to_string(index=False))


def main():
    """Execute the full EDA pipeline and export the cleaned dataset."""
    raw_df = create_raw_dataset(n_rows=5000, seed=42)
    cleaned_df = clean_and_engineer_features(raw_df)
    analyze_data(cleaned_df)

    # Export cleaned dataset without row index numbers
    output_path = os.path.join("data", "cleaned_sales_eda.csv")
    cleaned_df.to_csv(output_path, index=False)
    print(f"\nCleaned dataset saved to '{output_path}'.")


if __name__ == "__main__":
    main()