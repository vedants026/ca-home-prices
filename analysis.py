import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your generated predictions file
results = pd.read_csv('output.csv')

actual = results['median_house_value']
predicted = results['predicted_house_value']
residuals = actual - predicted

# # Plot 1: Prediction Error Scatter
# plt.figure(figsize=(10, 5))
# plt.subplot(1, 2, 1)
# plt.scatter(actual, predicted, alpha=0.3, color='teal')
# plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
# plt.xlabel('Actual Values')
# plt.ylabel('Predictions')
# plt.title('Actual vs. Predicted Prices')

# # Plot 2: Residual Distribution (Should ideally look like a normal bell curve around 0)
# plt.subplot(1, 2, 2)
# sns.histplot(residuals, kde=True, color='crimson')
# plt.axvline(x=0, color='black', linestyle='--')
# plt.xlabel('Residual Error (Actual - Predicted)')
# plt.title('Distribution of Errors')

# plt.tight_layout()
# plt.show()





import numpy as np
import matplotlib.ticker as mtick

# Assuming you already loaded 'actual' and 'predicted' from your output.csv
# actual = results['median_house_value']
# predicted = results['predicted_house_value']

# 1. Calculate the absolute percentage error for every single house
percentage_error = np.abs((actual - predicted) / actual) * 100

# 2. Check margins of error from 1% off to 50% off
margins_of_error = np.arange(1, 51) 
accuracy_rates = []

for margin in margins_of_error:
    # Count how many predictions were closer to the real price than this margin
    accurate_predictions = (percentage_error <= margin).sum()
    
    # Calculate what percentage of the total dataset this represents
    accuracy_rate = (accurate_predictions / len(actual)) * 100
    accuracy_rates.append(accuracy_rate)

# 3. Plot the "Accuracy" Curve
plt.figure(figsize=(8, 6))
plt.plot(margins_of_error, accuracy_rates, color='forestgreen', linewidth=3)

# Add gridlines to make it easy to read
plt.grid(True, linestyle='--', alpha=0.7)

# Format the axes to show the '%' symbol
plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter())
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())

plt.xlabel('Acceptable Margin of Error (e.g., within X% of true price)')
plt.ylabel('Percentage of Predictions Meeting Criteria')
plt.title('Model "Accuracy": How close are our predictions?')

# Highlight a specific benchmark (e.g., how many predictions are within 20% of the real price?)
plt.axvline(x=20, color='red', linestyle=':', label='20% Error Mark')
plt.legend()

plt.show()