import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chisquare
import os
import json

data = pd.read_excel('cneos_fireball_data.xlsx', header=None, skiprows=3)
dates = pd.to_datetime(data[0], errors='coerce').dropna()
dates = dates[(dates.dt.year >= 2000) & (dates.dt.year <= 2025)]

months = np.arange(12)  
labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
all_days = pd.Series(pd.date_range('2000-01-01', '2025-12-31'))

counts = []
days = []
for m in range(1, 13):
    counts.append(sum(dates.dt.month == m))
    days.append(sum(all_days.dt.month == m))

counts = np.array(counts)
days = np.array(days)
rates = 100 * counts / days  
print('Number of fireballs:', sum(counts))


def coefficients(y, K):
    c = np.mean(y)
    beta = [c]
    for k in range(1, K + 1):
        angle = 2 * np.pi * k * months / 12
        a = 2 * np.mean(y * np.cos(angle))
        b = 2 * np.mean(y * np.sin(angle))
        beta.append(a)
        beta.append(b)
    return beta

def fourier(t, beta, K):
    result = beta[0] + np.zeros_like(t, dtype=float)
    for k in range(1, K + 1):
        angle = 2 * np.pi * k * t / 12
        a = beta[2*k - 1]
        b = beta[2*k]
        result = result + a * np.cos(angle) + b * np.sin(angle)
    return result

def rmse(observed, predicted):
    return np.sqrt(np.mean((observed - predicted)**2))

os.makedirs('figures', exist_ok=True)
t = np.linspace(0, 12, 300)
plt.figure(figsize=(10, 5))
plt.bar(months, rates, alpha=0.4, label='Observed rate')
models = []

for K in range(4):
    beta = coefficients(rates, K)
    predicted = fourier(months, beta, K)
    error = rmse(rates, predicted)
    print('Harmonics:', K, '| RMSE:', round(error, 3))
    plt.plot(t, fourier(t, beta, K), label=str(K) + ' harmonics')
    models.append({'harmonics': K, 'coefficients': [float(v) for v in beta],
                   'training_rmse': float(error)})

plt.xticks(months, labels)
plt.xlim(-0.5, 11.5)
plt.xlabel('Month')
plt.ylabel('Fireballs per 100 calendar days')
plt.title('Fourier models of fireball activity (2000–2025)')
plt.legend()
plt.tight_layout()
plt.savefig('figures/01_fourier_models.pdf')
plt.savefig('figures/01_fourier_models.png', dpi=160)
plt.close()


for K in range(4):
    squared_errors = []
    for year in range(2000, 2026):
        test_dates = dates[dates.dt.year == year]
        test_days = all_days[all_days.dt.year == year]
        test_counts = []
        test_month_days = []
        for m in range(1, 13):
            test_counts.append(sum(test_dates.dt.month == m))
            test_month_days.append(sum(test_days.dt.month == m))
        test_counts = np.array(test_counts)
        test_month_days = np.array(test_month_days)

        train_rates = 100 * (counts - test_counts) / (days - test_month_days)
        test_rates = 100 * test_counts / test_month_days
        beta = coefficients(train_rates, K)
        prediction = fourier(months, beta, K)
        squared_errors.extend((test_rates - prediction)**2)

    validation_error = np.sqrt(np.mean(squared_errors))
    models[K]['validation_rmse'] = float(validation_error)
    print('Harmonics:', K, '| Validation RMSE:', round(validation_error, 3))


expected = sum(counts) * days / sum(days)
chi_square, p_value = chisquare(counts, expected)
print('Chi-square:', round(chi_square, 4))
print('p-value:', round(p_value, 4))
if p_value < 0.05:
    print('Reject H0: evidence of differences among months.')
else:
    print('Do not reject H0: insufficient evidence of differences among months.')

plt.figure(figsize=(10, 5))
plt.bar(months - 0.2, counts, width=0.4, label='Observed')
plt.bar(months + 0.2, expected, width=0.4, label='Expected')
plt.xticks(months, labels)
plt.xlabel('Month')
plt.ylabel('Number of fireballs')
plt.title('Observed and expected fireball counts')
plt.legend()
plt.tight_layout()
plt.savefig('figures/02_chi_square.pdf')
plt.savefig('figures/02_chi_square.png', dpi=160)
plt.close()

summary = pd.DataFrame({'month': labels, 'observed_count': counts,
                        'calendar_days': days, 'rate_per_100_days': rates,
                        'expected_count': expected,
                        'chi_square_contribution': (counts - expected)**2 / expected})
summary.to_csv('monthly_results.csv', index=False)
best = min(models, key=lambda model: model['validation_rmse'])
results = {'start_year': 2000, 'end_year': 2025, 'events': int(sum(counts)),
           'models': models, 'best_harmonics': best['harmonics'],
           'chi_square': float(chi_square), 'degrees_of_freedom': 11,
           'p_value': float(p_value)}
with open('results.json', 'w') as file:
    json.dump(results, file, indent=2)
print(summary)
