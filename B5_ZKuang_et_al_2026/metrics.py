import numpy as np


def mad(actual, forecast):
    return np.mean(np.abs(np.array(actual) - np.array(forecast)))


def rmse(actual, forecast):
    mse = np.mean((np.array(actual) - np.array(forecast))**2)
    return np.sqrt(mse)


def mape(actual, forecast):
    actual = np.array(actual)
    forecast = np.array(forecast)
    
    actual_non_zero = np.where(actual == 0, 1e-10, actual)
    return np.mean(np.abs((actual - forecast) / actual_non_zero)) * 100