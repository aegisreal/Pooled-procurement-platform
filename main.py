import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

# Simulate medicine demand: ARV or insulin across 5 countries
countries = ['Ghana', 'Nigeria', 'Senegal', 'Côte d’Ivoire', 'Mali']
months = pd.date_range("2024-01-01", periods=36, freq='ME')
data = []

for country in countries:
    base = np.random.randint(5000, 15000)
    trend = np.linspace(0, 3000, 36)  # growing need
    seasonality = 800 * np.sin(2 * np.pi * np.arange(36)/12)  # seasonal peaks
    noise = np.random.normal(0, 300, 36)
    demand = base + trend + seasonality + noise
    for i, month in enumerate(months):
        data.append([country, month, int(demand[i])])

df = pd.DataFrame(data, columns=['country', 'month', 'demand'])
df.set_index('month', inplace=True)

# Forecast regional demand
total_forecast = 0
for country in countries:
    series = df[df['country'] == country]['demand']
    try:
        model = ARIMA(series, order=(1,1,1), seasonal_order=(1,1,1,12)).fit()
    except:
        model = ARIMA(series, order=(1,0,0)).fit()
    forecast = model.forecast(steps=12)
    total_forecast += forecast.sum()

# Financial modeling
unit_cost_bulk = 2.00    # USD (with joint bid)
unit_cost_individual = 2.50
annual_demand = int(total_forecast)

# Savings
individual_cost = annual_demand * unit_cost_individual
bulk_cost = annual_demand * unit_cost_bulk
savings = individual_cost - bulk_cost

print(f"Forecasted demand (next 12 months): {annual_demand:,} units")
print(f"Projected savings via pooled procurement: ${savings:,.0f}")

# Visualize
df_pivot = df.pivot_table(index='month', columns='country', values='demand', aggfunc='sum')
df_pivot.plot(figsize=(10, 6))
plt.title("Monthly Medicine Demand by Country")
plt.ylabel("Units"); plt.xlabel("Month")
plt.legend(title="Country"); plt.grid(True); plt.show()
