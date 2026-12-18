
import math

def normalize(data: list[float]) -> list[float]:
  n = len(data)
  if n == 0:
    raise ValueError("Input list cannot be empty")
  mean = sum(data) / n
  variance = sum((x - mean) ** 2 for x in data) / n
  std = math.sqrt(variance)
  if std == 0:
    raise ValueError("Standard deviation is zero")
  return [(x - mean) / std for x in data]
