import os
import pandas as pd
import matplotlib.pyplot as plt


def load_data(filepath):
    """Load sales records from CSV. Returns a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


def clean_data(df):
    """Handle missing values and fix data types. Returns a cleaned DataFrame."""
    cleaned = df.copy()

    cleaned["quantity"] = cleaned["quantity"].fillna(cleaned["quantity"].median())
    cleaned["unit_price"] = cleaned["unit_price"].fillna(cleaned["unit_price"].median())

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    cleaned = cleaned.dropna(subset=["quantity", "unit_price"], how="all")

    print(f"Cleaned data: {len(cleaned)} records")
    return cleaned


def add_features(df):
    """Add revenue and day_of_week columns. Returns an enriched DataFrame."""
    enriched = df.copy()
    enriched["revenue"] = enriched["quantity"] * enriched["unit_price"]
    enriched["day_of_week"] = enriched["date"].dt.day_name()
    return enriched


def generate_summary(df):
    """Compute summary statistics. Returns a dict."""
    summary = {
        "total_revenue": df["revenue"].sum(),
        "avg_order_value": df["revenue"].mean(),
        "top_category": df.groupby("product_category")["revenue"].sum().idxmax(),
        "record_count": len(df),
    }
    return summary


def create_visualizations(df, output_dir="output"):
    """Create and save 3 charts to output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    # 1) Bar chart — total revenue by product category
    revenue_by_category = df.groupby("product_category")["revenue"].sum()
    fig, ax = plt.subplots()
    revenue_by_category.plot(kind="bar", ax=ax)
    ax.set_title("Total Revenue by Product Category")
    ax.set_xlabel("Product Category")
    ax.set_ylabel("Revenue")
    fig.savefig(f"{output_dir}/revenue_by_category.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Line chart — daily revenue trend
    daily_revenue = df.groupby("date")["revenue"].sum().sort_index()
    fig, ax = plt.subplots()
    daily_revenue.plot(kind="line", ax=ax)
    ax.set_title("Daily Revenue Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue")
    fig.savefig(f"{output_dir}/daily_revenue_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3) Horizontal bar chart — average order value by payment method
    avg_order_by_payment = df.groupby("payment_method")["revenue"].mean().sort_values()
    fig, ax = plt.subplots()
    avg_order_by_payment.plot(kind="barh", ax=ax)
    ax.set_title("Average Order Value by Payment Method")
    ax.set_xlabel("Average Revenue")
    ax.set_ylabel("Payment Method")
    fig.savefig(f"{output_dir}/avg_order_by_payment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run the full pipeline end-to-end."""
    filepath = "data/sales_records.csv"

    df = load_data(filepath)
    cleaned = clean_data(df)
    enriched = add_features(cleaned)
    summary = generate_summary(enriched)

    print("=== Summary ===")
    print(f"Total Revenue: {summary['total_revenue']}")
    print(f"Average Order Value: {summary['avg_order_value']}")
    print(f"Top Category: {summary['top_category']}")
    print(f"Record Count: {summary['record_count']}")

    create_visualizations(enriched)
    print("Pipeline complete.")


if __name__ == "__main__":
    main()