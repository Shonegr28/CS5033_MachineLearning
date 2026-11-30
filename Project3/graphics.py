"""
FILE: functions for generating plots and tables for each dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from main import K_VALUES, run_dataset1, run_dataset2

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")



def original_scaatter_plot(metrics, dataset_name):

    data = metrics[dataset_name]["data"]

    fig = plt.figure(figsize=(6, 5))

    # plot the data based on its number of dimensions
    if data.shape[1] == 2:

        ax = fig.add_subplot(111)
        ax.scatter(data[:, 0], data[:, 1], s=15)
        ax.set_aspect("equal")

    else:

        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(data[:, 0], data[:, 1], data[:, 2], s=15)
        ax.set_zlabel("z")
        ax.set_box_aspect(np.ptp(data, axis=0))

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Original Data")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "original_scatter.png", dpi=300)
    plt.close(fig)


def sse_below_curve_plot(metrics, dataset_name):

    means = []
    stds = []

    # get the mean and std of training sse for each k
    for k in K_VALUES:

        result = metrics[dataset_name][k]["train"]["sse"]

        means.append(result["mean"])
        stds.append(result["std"])

    plt.figure(figsize=(6, 4))

    plt.errorbar(K_VALUES, means, yerr=stds, marker="o", capsize=3)

    plt.xlabel("K")
    plt.ylabel("Mean Training SSE")
    plt.title("SSE Elbow Curve")
    plt.xticks(K_VALUES)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "sse_elbow.png", dpi=300)
    plt.close()


def silhouette_coefficient_plot(metrics, dataset_name):

    k_values = []
    means = []
    stds = []

    # get the mean and std of validation silhouette for each k
    for k in K_VALUES:

        result = metrics[dataset_name][k]["validation"]["silhouette"]

        # skip undefined silhouette scores
        if np.isnan(result["mean"]):
            continue

        k_values.append(k)
        means.append(result["mean"])
        stds.append(result["std"])

    plt.figure(figsize=(6, 4))

    plt.errorbar(k_values, means, yerr=stds, marker="o", capsize=3)

    plt.xlabel("K")
    plt.ylabel("Mean Validation Silhouette Coefficient")
    plt.title("Silhouette Coefficient")
    plt.xticks(K_VALUES)
    plt.ylim(-1, 1)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "silhouette_coefficient.png", dpi=300)
    plt.close()


def sse_train_val_plot(metrics, dataset_name):

    train_means = []
    train_stds = []

    val_means = []
    val_stds = []

    # get the training and validation sse per observation for each k
    for k in K_VALUES:

        train_result = metrics[dataset_name][k]["train"]["sse_per_observation"]
        val_result = metrics[dataset_name][k]["validation"]["sse_per_observation"]

        train_means.append(train_result["mean"])
        train_stds.append(train_result["std"])

        val_means.append(val_result["mean"])
        val_stds.append(val_result["std"])

    plt.figure(figsize=(6, 4))

    plt.errorbar(
        K_VALUES, train_means, yerr=train_stds,
        marker="o", capsize=3, label="Training"
    )

    plt.errorbar(
        K_VALUES, val_means, yerr=val_stds,
        marker="o", capsize=3, label="Validation"
    )

    plt.xlabel("K")
    plt.ylabel("Mean SSE per Observation")
    plt.title("Training vs Validation SSE")
    plt.xticks(K_VALUES)
    plt.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "sse_train_val.png", dpi=300)
    plt.close()


def cluster_assignment_scatter_plot(metrics, dataset_name):

    data = metrics[dataset_name]["data"]
    selected_k = metrics[dataset_name]["selected_k"]

    fig = plt.figure(figsize=(12, 8))

    # plot the clustering results for each representative model
    for i, k in enumerate(K_VALUES):

        result = metrics[dataset_name][k]["full_dataset"]

        labels = result["labels"]
        centroids = result["centroids"]

        if data.shape[1] == 2:

            ax = fig.add_subplot(2, 3, i + 1)

            # plot the points assigned to each cluster
            for cluster in range(k):

                points = data[labels == cluster]
                ax.scatter(points[:, 0], points[:, 1], s=15)

            # plot the learned centroids
            ax.scatter(
                centroids[:, 0], centroids[:, 1],
                marker="x", color="black", s=60
            )

            ax.set_aspect("equal")

        else:

            ax = fig.add_subplot(2, 3, i + 1, projection="3d")

            # plot the points assigned to each cluster
            for cluster in range(k):

                points = data[labels == cluster]
                ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=15)

            # plot the learned centroids
            ax.scatter(
                centroids[:, 0], centroids[:, 1], centroids[:, 2],
                marker="x", color="black", s=60
            )

            ax.set_zlabel("z")
            ax.set_box_aspect(np.ptp(data, axis=0))
            ax.set_zlim(data[:, 2].min(), data[:, 2].max())

        # use the same axis limits for each k
        ax.set_xlim(data[:, 0].min(), data[:, 0].max())
        ax.set_ylim(data[:, 1].min(), data[:, 1].max())

        ax.set_xlabel("x")
        ax.set_ylabel("y")

        if k == selected_k:
            ax.set_title(f"K = {k} (Selected)")
        else:
            ax.set_title(f"K = {k}")

    fig.suptitle("Cluster Assignments")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "cluster_assignments.png", dpi=300)
    plt.close(fig)


def ssb_table_plot(metrics, dataset_name):

    rows = []

    # get the mean and std of training and validation ssb
    for k in K_VALUES:

        train_result = metrics[dataset_name][k]["train"]["ssb"]
        val_result = metrics[dataset_name][k]["validation"]["ssb"]

        rows.append({
            "K": k,
            "Train Mean": train_result["mean"],
            "Train Std": train_result["std"],
            "Val Mean": val_result["mean"],
            "Val Std": val_result["std"]
        })

    table = pd.DataFrame(rows).round(4)

    # save the table as a figure for the write up
    fig, ax = plt.subplots(figsize=(8, 3))

    ax.axis("off")

    ax.table(
        cellText=table.values,
        colLabels=table.columns,
        cellLoc="center",
        loc="center"
    )

    ax.set_title("SSB Across K Values")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / dataset_name / "ssb_table.png", dpi=300)
    plt.close(fig)

    print("\nSSB Table")
    print(table.to_string(index=False))


def export_cluster_point_data(metrics, dataset_name):

    data = metrics[dataset_name]["data"]

    # determine the column names based on the dimensions
    if data.shape[1] == 2:
        columns = ["x", "y"]
    else:
        columns = ["x", "y", "z"]

    # export the cluster points for each representative model
    for k in K_VALUES:

        labels = metrics[dataset_name][k]["full_dataset"]["labels"]

        output_dir = RESULTS_DIR / dataset_name / f"k{k}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # create a separate csv for each cluster
        for cluster in range(k):

            # get the original points assigned to this cluster
            cluster_points = data[labels == cluster]

            cluster_df = pd.DataFrame(cluster_points, columns=columns)

            cluster_df.to_csv(
                output_dir / f"cluster_{cluster + 1}.csv",
                index=False
            )

        # verify that all original observations were assigned
        assert sum(
            np.sum(labels == cluster) for cluster in range(k)
        ) == len(data)

        print(f"{dataset_name}, K = {k}: exported {k} cluster csv files")


def model_selection_table_plot(metrics, dataset_name):

    rows = []

    selected_k = metrics[dataset_name]["selected_k"]

    # get the model selection results for each k
    for k in K_VALUES:

        train_sse = metrics[dataset_name][k]["train"]["sse"]["mean"]

        val_silhouette = metrics[dataset_name][k]["validation"]["silhouette"]["mean"]

        representative = metrics[dataset_name][k]["representative_model"]

        # handle the undefined silhouette score for k=1
        if np.isnan(val_silhouette):
            val_silhouette = "N/A"
        else:
            val_silhouette = f"{val_silhouette:.4f}"

        # identify the selected k
        selected = ""

        if k == selected_k:
            selected = "Yes"

        rows.append({
            "K": k,
            "Mean Val Silhouette": val_silhouette,
            "Mean Train SSE": f"{train_sse:.4f}",
            "Rep. Model SSE": f"{representative['training_sse']:.4f}",
            "Rep. Seed": representative["seed"],
            "Selected": selected
        })

    table = pd.DataFrame(rows)

    # create the model selection table
    fig, ax = plt.subplots(figsize=(12, 3))

    ax.axis("off")

    ax.table(
        cellText=table.values,
        colLabels=table.columns,
        cellLoc="center",
        loc="center"
    )

    ax.set_title("Model Selection Across K Values")

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / dataset_name / "model_selection_table.png",
        dpi=300
    )
    plt.close(fig)

    print("\nModel Selection Table")
    print(table.to_string(index=False))


if __name__ == "__main__":

    metrics = {}

    # run the dataset experiments
    # run_dataset1(metrics)
    run_dataset2(metrics)
    # run_dataset3(metrics)
    # run_dataset4(metrics)
    # run_dataset5(metrics)
    # run_dataset6(metrics)
    # run_dataset7(metrics)

    # generate plots and tables for each completed dataset
    for dataset_name in metrics:

        (FIGURES_DIR / dataset_name).mkdir(parents=True, exist_ok=True)

        original_scaatter_plot(metrics, dataset_name)
        sse_below_curve_plot(metrics, dataset_name)
        silhouette_coefficient_plot(metrics, dataset_name)
        sse_train_val_plot(metrics, dataset_name)
        cluster_assignment_scatter_plot(metrics, dataset_name)
        model_selection_table_plot(metrics, dataset_name)
        ssb_table_plot(metrics, dataset_name)

        # export the point data for each cluster
        export_cluster_point_data(metrics, dataset_name)

        print(f"\nSaved graphics and cluster data for {dataset_name}")