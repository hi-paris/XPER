import os
from os.path import join

import numpy as np
import pandas as pd
import sklearn.datasets


def boston():
    url = "https://github.com/hi-paris/XPER/blob/main/XPER/datasets/boston/BostonHousing.csv?raw=true"
    df = pd.read_csv(url)
    return df


def loan_status():
    url = "https://github.com/hi-paris/XPER/blob/main/XPER/datasets/loan/Loan_Status.csv?raw=true"
    df = pd.read_csv(url)
    return df


def xper_car_loan():
    url = "https://github.com/hi-paris/XPER/blob/main/XPER/datasets/XPER_car_loan/XPER_car_loan.csv?raw=true"
    df = pd.read_csv(url)
    return df


def iris():
    data = sklearn.datasets.load_iris()
    return data


def adult():
    data = pd.read_csv("adult.data", sep=",")
    return data
