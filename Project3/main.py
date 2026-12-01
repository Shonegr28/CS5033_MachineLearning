"""
FILE: main functions for training and evaluating k-means models for each dataset.
"""

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score
from pathlib import Path


K_VALUES = [1, 2, 3, 4, 5, 6]
NUM_RUNS = 30
RANDOM_SEED = 42

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")

def load_and_split_data(dataset_number):

    # load the original dataset
    data = pd.read_csv(
        f"data/Dataset {dataset_number}.csv",
        header=None
    ).to_numpy()

    # split the data into 70% training and 30% remaining
    X_train, X_remaining = train_test_split(
        data,
        test_size=0.30,
        random_state=RANDOM_SEED
    )

    # split the remaining data into validation and testing
    X_val, X_test = train_test_split(
        X_remaining,
        test_size=0.50,
        random_state=RANDOM_SEED
    )

    return data, X_train, X_val, X_test


def package_metrics(model, X):

    labels = model.predict(X)
    centroids = model.cluster_centers_

    # calculate sse using the learned centroids
    sse = 0.0

    for i in range(len(X)):
        centroid = centroids[labels[i]]
        sse += np.sum((X[i] - centroid) ** 2)

    # calculate sse per observation
    sse_per_observation = sse / len(X)

    # calculate the overall mean of the data
    overall_mean = np.mean(X, axis=0)

    # calculate ssb using the mean of each assigned cluster
    ssb = 0.0

    for cluster in np.unique(labels):
        cluster_points = X[labels == cluster]
        cluster_mean = np.mean(cluster_points, axis=0)

        ssb += len(cluster_points) * np.sum(
            (cluster_mean - overall_mean) ** 2
        )

    # calculate ssb per observation
    ssb_per_observation = ssb / len(X)

    # silhouette requires at least two occupied clusters
    num_clusters = len(np.unique(labels))

    silhouette = np.nan

    if 2 <= num_clusters < len(X):
        silhouette = silhouette_score(X, labels)

    return {
        "sse": sse,
        "sse_per_observation": sse_per_observation,
        "ssb": ssb,
        "ssb_per_observation": ssb_per_observation,
        "silhouette": silhouette
    }


def train(X_train, X_val):

    metrics = {}

    # iterate all k values we want to test
    for k in K_VALUES:

        models = []
        train_results = []
        val_results = []

        # iterate all runs for this k value create new odel for each.
        for run in range(NUM_RUNS):

            # use a different seed for each independent run
            seed = RANDOM_SEED + run

            # create a separate k-means model for this run
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=1,
                max_iter=300,
                tol=0.0001,
                algorithm="lloyd",
                random_state=seed
            )

            model.fit(X_train)

            # keep the trained model and its seed
            models.append({
                "seed": seed,
                "model": model
            })

            # evaluate the model on training and validation data
            train_metrics = package_metrics(model, X_train)
            val_metrics = package_metrics(model, X_val)

            # temporarily store the metrics from each run
            train_results.append(train_metrics)
            val_results.append(val_metrics)

        # organize the results for this k value
        metrics[k] = {
            "models": models,
            "train": {},
            "validation": {}
        }

        # convert the temporary results into dataframes
        train_df = pd.DataFrame(train_results)
        val_df = pd.DataFrame(val_results)

        # calculate the mean and std of each metric across the 30 runs
        for metric in train_df.columns:

            metrics[k]["train"][metric] = {
                "mean": train_df[metric].mean(),
                "std": train_df[metric].std()
            }

            metrics[k]["validation"][metric] = {
                "mean": val_df[metric].mean(),
                "std": val_df[metric].std()
            }

    return metrics


def select_representative_models(dataset_metrics):

    # select one representative model for each k
    for k in K_VALUES:

        lowest_sse = float("inf")
        representative_model = None

        # compare the training sse of the 30 models for this k
        for entry in dataset_metrics[k]["models"]:

            model = entry["model"]

            # inertia is the training sse computed by k-means
            training_sse = model.inertia_

            if training_sse < lowest_sse:

                lowest_sse = training_sse

                representative_model = {
                    "seed": entry["seed"],
                    "model": model,
                    "training_sse": training_sse
                }

        # store the representative model for this k
        dataset_metrics[k]["representative_model"] = representative_model


def select_best_k(dataset_metrics):

    best_k = None
    best_silhouette = -float("inf")

    # select the k with the highest mean validation silhouette
    for k in K_VALUES:

        silhouette = dataset_metrics[k]["validation"]["silhouette"]["mean"]

        if silhouette > best_silhouette:

            best_silhouette = silhouette
            best_k = k

    if best_k is None:
        raise ValueError("no valid silhouette scores for selecting k")

    # store the selected k for this dataset
    dataset_metrics["selected_k"] = best_k

    return best_k


def select_final_representative_model(dataset_metrics):

    selected_k = dataset_metrics["selected_k"]

    # get the representative model corresponding to the selected k
    representative_model = dataset_metrics[selected_k]["representative_model"]

    # store the final representative model for this dataset
    dataset_metrics["final_representative_model"] = {
        "k": selected_k,
        "seed": representative_model["seed"],
        "model": representative_model["model"],
        "training_sse": representative_model["training_sse"]
    }


def evaluate_test(dataset_metrics):

    selected_k = dataset_metrics["selected_k"]
    X_test = dataset_metrics["X_test"]

    test_results = []

    # evaluate all 30 trained models for the selected k
    for entry in dataset_metrics[selected_k]["models"]:

        model = entry["model"]

        test_metrics = package_metrics(model, X_test)

        test_results.append(test_metrics)

    # convert the temporary results into a dataframe
    test_df = pd.DataFrame(test_results)

    dataset_metrics[selected_k]["test"] = {}

    # calculate the mean and std of each metric across the 30 runs
    for metric in test_df.columns:

        dataset_metrics[selected_k]["test"][metric] = {
            "mean": test_df[metric].mean(),
            "std": test_df[metric].std()
        }


def evaluate_representative_models(dataset_metrics):

    data = dataset_metrics["data"]

    for k in K_VALUES:

        model = dataset_metrics[k]["representative_model"]["model"]

        # assign all original data points to their nearest centroid
        labels = model.predict(data)

        # calculate the metrics for the entire dataset
        full_metrics = package_metrics(model, data)

        # count the number of observations assigned to each cluster
        cluster_sizes = {}

        for cluster in range(k):
            cluster_sizes[cluster] = int(np.sum(labels == cluster))

        # store the representative model's results for the entire dataset
        dataset_metrics[k]["full_dataset"] = {
            "labels": labels,
            "centroids": model.cluster_centers_,
            "cluster_sizes": cluster_sizes,
            "metrics": full_metrics
        }


# THE BELOW ARE JUST RUN DATASET FUNCTIONS REPEATED FOR CLARIY INSTEAD OF WRITING ONE DYNAMIC FUNCTION
def run_dataset1(metrics):

    print("\n-----------DATASET 1 -----------")

    dataset_number = 1

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 1
    metrics["dataset1"] = train(X_train, X_val)

    # store the data and splits for later evaluation and plotting
    metrics["dataset1"]["data"] = data
    metrics["dataset1"]["X_train"] = X_train
    metrics["dataset1"]["X_val"] = X_val
    metrics["dataset1"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset1"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset1"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset1"])

    # evaluate the 30 trained models for the selected k on the test set
    evaluate_test(metrics["dataset1"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset1"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]
    # iterate all k values
    for k in K_VALUES:

        print(f"\nK = {k}")
        # iterate all metrics we want
        for metric in metric_names:

            train_result = metrics["dataset1"][k]["train"][metric]
            val_result = metrics["dataset1"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset1"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset1"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset1"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")

def run_dataset2(metrics):

    print("\n-----------DATASET 2 -----------")

    dataset_number = 2

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 2
    metrics["dataset2"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset2"]["data"] = data
    metrics["dataset2"]["X_train"] = X_train
    metrics["dataset2"]["X_val"] = X_val
    metrics["dataset2"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset2"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset2"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset2"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset2"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset2"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset2"][k]["train"][metric]
            val_result = metrics["dataset2"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset2"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset2"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset2"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")


def run_dataset3(metrics):

    print("\n-----------DATASET 3 -----------")

    dataset_number = 3

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 3
    metrics["dataset3"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset3"]["data"] = data
    metrics["dataset3"]["X_train"] = X_train
    metrics["dataset3"]["X_val"] = X_val
    metrics["dataset3"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset3"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset3"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset3"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset3"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset3"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset3"][k]["train"][metric]
            val_result = metrics["dataset3"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset3"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset3"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset3"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")

def run_dataset4(metrics):

    print("\n-----------DATASET 4 -----------")

    dataset_number = 4

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 4
    metrics["dataset4"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset4"]["data"] = data
    metrics["dataset4"]["X_train"] = X_train
    metrics["dataset4"]["X_val"] = X_val
    metrics["dataset4"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset4"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset4"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset4"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset4"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset4"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset4"][k]["train"][metric]
            val_result = metrics["dataset4"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset4"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset4"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset4"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")

def run_dataset5(metrics):

    print("\n-----------DATASET 5 -----------")

    dataset_number = 5

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 5
    metrics["dataset5"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset5"]["data"] = data
    metrics["dataset5"]["X_train"] = X_train
    metrics["dataset5"]["X_val"] = X_val
    metrics["dataset5"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset5"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset5"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset5"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset5"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset5"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset5"][k]["train"][metric]
            val_result = metrics["dataset5"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset5"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset5"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset5"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")


def run_dataset6(metrics):

    print("\n-----------DATASET 6 -----------")

    dataset_number = 6

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 6
    metrics["dataset6"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset6"]["data"] = data
    metrics["dataset6"]["X_train"] = X_train
    metrics["dataset6"]["X_val"] = X_val
    metrics["dataset6"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset6"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset6"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset6"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset6"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset6"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset6"][k]["train"][metric]
            val_result = metrics["dataset6"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset6"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset6"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset6"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")

def run_dataset7(metrics):

    print("\n-----------DATASET 7 -----------")

    dataset_number = 7

    data, X_train, X_val, X_test = load_and_split_data(dataset_number)

    print(f"Total observations: {len(data)}")
    print(f"Dimensions: {data.shape[1]}")
    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Testing observations: {len(X_test)}")

    # train the models and store the results for dataset 7
    metrics["dataset7"] = train(X_train, X_val)

    # store the original data and splits
    metrics["dataset7"]["data"] = data
    metrics["dataset7"]["X_train"] = X_train
    metrics["dataset7"]["X_val"] = X_val
    metrics["dataset7"]["X_test"] = X_test

    # select the representative model for each k
    select_representative_models(metrics["dataset7"])

    # select the best k based on validation performance
    selected_k = select_best_k(metrics["dataset7"])

    # select the final representative model for the dataset
    select_final_representative_model(metrics["dataset7"])

    # evaluate the 30 trained models for the selected k
    evaluate_test(metrics["dataset7"])

    # apply each representative model to the entire dataset
    evaluate_representative_models(metrics["dataset7"])

    # print the metrics we want to compare
    metric_names = [
        "sse_per_observation",
        "ssb_per_observation",
        "silhouette"
    ]

    for k in K_VALUES:

        print(f"\nK = {k}")

        for metric in metric_names:

            train_result = metrics["dataset7"][k]["train"][metric]
            val_result = metrics["dataset7"][k]["validation"][metric]

            print(f"\n{metric}:")
            print(f"  train mean: {train_result['mean']:.4f}")
            print(f"  train std:  {train_result['std']:.4f}")
            print(f"  val mean:   {val_result['mean']:.4f}")
            print(f"  val std:    {val_result['std']:.4f}")

    # print the representative model selected for each k
    print("\n-----------REPRESENTATIVE MODELS-----------")

    for k in K_VALUES:

        representative = metrics["dataset7"][k]["representative_model"]

        print(f"\nK = {k}")
        print(f"Seed: {representative['seed']}")
        print(f"Training SSE: {representative['training_sse']:.4f}")

    # print the final representative model for the dataset
    final_model = metrics["dataset7"]["final_representative_model"]

    print("\n-----------FINAL REPRESENTATIVE MODEL-----------")
    print(f"Selected K: {final_model['k']}")
    print(f"Seed: {final_model['seed']}")
    print(f"Training SSE: {final_model['training_sse']:.4f}")

    # print the testing results for the selected k
    print(f"\n-----------SELECTED K = {selected_k} TEST RESULTS-----------")

    for metric in metric_names:

        test_result = metrics["dataset7"][selected_k]["test"][metric]

        print(f"\n{metric}:")
        print(f"  test mean: {test_result['mean']:.4f}")
        print(f"  test std:  {test_result['std']:.4f}")


if __name__ == "__main__":

    metrics = {}

    run_dataset1(metrics)
    # run_dataset2(metrics)
    # run_dataset3(metrics)
    # run_dataset4(metrics)
    # run_dataset5(metrics)
    # run_dataset6(metrics)
    # run_dataset7(metrics)