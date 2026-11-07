import csv
import math

# Hardcoded order to return probabilities in
HARDCODED_ORDER = ["anaconda", "cobra", "python"]

# Calculates mean and std dev for each class and measurement and returns in the format:
# { snake_type: [[mean_length, std_length], [mean_weight, std_weight], [mean_speed, std_speed]] }
def calc_class_features(data):
  params = {}

  for snake in data.keys():
    params[snake] = []
    for measure in data[snake]:
      mean = sum(measure)/len(measure)
      var = sum([(num - mean) ** 2 for num in measure])/(len(measure) - 1)
      std = math.sqrt(var)
      params[snake].append([mean,std])

  return params

# Calculates probability with mean, std dev, and measurement
def calc_P(x, mean, std):
  if std == 0:
    raise ValueError("Standard Deviation cannot be 0")
  
  exponent = ((x - mean)/std) ** 2
  exponent *= -1/2

  denom = math.sqrt(2 * math.pi * (std ** 2))

  return math.exp(exponent)/denom

def naive_bayes_classifier(dataset_filepath, snake_measurements):
  # dataset_filepath is the full file path to a CSV file containing the dataset
  # snake_measurements is a list of [length, weight, speed] measurements for a snake

  with open(dataset_filepath, 'r') as file:
    dataset = [row for row in csv.reader(file) if row]

  data = {}

  # Create Dictionary of Data in the form:
  # { snake_type: [[lengths], [weights], [speeds]] }
  for row in dataset:
    classification = row[0]
    if classification not in data:
      data[classification] = [[] for _ in range(len(row) - 1)]
    for i in range(len(row) - 1):
      data[classification][i].append(float(row[i + 1]))

  # Calculate mean and std dev
  params = calc_class_features(data)

  class_probabilities = []

  # Calculate probability for each class
  for snake in HARDCODED_ORDER:
    # Learned probability = # of samples in class / total # of samples
    P_snake = len(data[snake][0])/len(dataset)
    for i in range(len(params[snake])):
      mean, std = params[snake][i]
      # Bayes Probability
      P_snake *= calc_P(snake_measurements[i], mean, std)
    class_probabilities.append(P_snake)

  # Each class has the same denom
  norm = sum(class_probabilities)

  class_probabilities = [(prob/norm) for prob in class_probabilities]

  most_likely_index = class_probabilities.index(max(class_probabilities))

  most_likely_class = HARDCODED_ORDER[most_likely_index]

  # most_likely_class is a string indicating the most likely class, either "anaconda", "cobra", or "python"
  # class_probabilities is a three element list indicating the probability of each class in the order [anaconda probability, cobra probability, python probability]
  return most_likely_class, class_probabilities
