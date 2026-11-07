import csv
import math

#Calculates mean and std dev for each class and measurement
def calcParams(data):
  params = {}

  for snake in data.keys():
    params[snake] = []
    for measure in data[snake]:
      mean = sum(measure)/len(measure)
      var = sum([(num - mean) ** 2 for num in measure])/(len(measure) - 1)
      std = math.sqrt(var)
      params[snake].append([mean,std])

  return params

#Calculates probability with mean, std dev, and measurement
def calc_P(x, mean, std):
  if std == 0:
    raise ValueError("Standard Deviation cannot be 0")
  
  exp = (x - mean)/std
  exp = (-1/2) * (exp ** 2)

  denom = math.sqrt(2 * math.pi * (std ** 2))

  return math.exp(exp)/denom

def naive_bayes_classifier(dataset_filepath, snake_measurements):
    # dataset_filepath is the full file path to a CSV file containing the dataset
    # snake_measurements is a list of [length, weight, speed] measurements for a snake

  with open(dataset_filepath, 'r') as datasetFile:
  dataset = [row for row in csv.reader(datasetFile) if row]

  data = {}

  #Create Dictionary of Data
  for a in dataset:
    classification = a[0]
    if classification not in data:
      data[classification] = [[] for _ in range(len(a) - 1)]
    for b in range(len(a) - 1):
      data[classification][b].append(float(a[b + 1]))

  #Calculate mean and std dev
  params = calcParams(data)

  class_probabilities = []

  #Harcoded order to return probabilties
  hardcoded_order = ["anaconda", "cobra", "python"]

  #Calculate probability for each class
  for snake in hardcoded_order:
    P_snake = len(data[snake][0])/len(dataset)
    for i in range(len(params[snake])):
      mean = params[snake][i][0]
      std = params[snake][i][1]
      P_snake *= calc_P(snake_measurements[i], mean, std)
    class_probabilities.append(P_snake)

  #Each class has the same denom
  norm = sum(class_probabilities)

  class_probabilities = [(prob/norm) for prob in class_probabilities]

  most_likely_class = class_probabilities.index(max(class_probabilities))

  most_likely_class = hardcoded_order[most_likely_class]

  # most_likely_class is a string indicating the most likely class, either "anaconda", "cobra", or "python"
  # class_probabilities is a three element list indicating the probability of each class in the order [anaconda probability, cobra probability, python probability]
  return most_likely_class, class_probabilities
