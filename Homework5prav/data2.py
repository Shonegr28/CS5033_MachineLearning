"""run this file from the Homework5prav folder."""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def run_pca():
    data = pd.read_csv("data/Dataset 2.csv")
    features = data[["x1", "x2", "x3", "x4", "x5"]]

    # standardize the features so they are on the same scale before pca.
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(features)

    # run pca without limiting how many components it keeps.
    pca = PCA()
    pca.fit(standardized_features)

    print("Number of principal components:", pca.n_components_)

    for component_number in range(1, pca.n_components_ + 1):
        print("PC" + str(component_number))

    return pca, standardized_features


def print_variance_explained(pca):
    # each value is the proportion of variance explained by one pc alone.
    variance_ratios = pca.explained_variance_ratio_

    for index in range(len(variance_ratios)):
        component_number = index + 1
        percentage = variance_ratios[index] * 100
        print(f"PC{component_number}: {percentage:.2f}%")


def print_cumulative_variance_explained(pca):
    variance_ratios = pca.explained_variance_ratio_
    cumulative_ratio = 0

    for index in range(len(variance_ratios)):
        component_number = index + 1

        # add this pc's share to the total explained by the earlier pcs.
        cumulative_ratio = cumulative_ratio + variance_ratios[index]
        percentage = cumulative_ratio * 100

        print(f"Through PC{component_number}: {percentage:.2f}%")


def plot_scree(pca):
    pc_labels = []
    individual_percentages = []
    cumulative_percentages = []
    cumulative_ratio = 0

    for index in range(pca.n_components_):
        ratio = pca.explained_variance_ratio_[index]
        pc_labels.append("PC" + str(index + 1))

        # the left plot shows the variance explained by this pc alone.
        individual_percentages.append(ratio * 100)

        # the right plot shows the total explained through this pc.
        cumulative_ratio = cumulative_ratio + ratio
        cumulative_percentages.append(cumulative_ratio * 100)

    figure, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)

    axes[0].plot(pc_labels, individual_percentages, marker="o")
    axes[0].set_title("Individual PVE")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].set_ylim(0, 105)

    axes[1].plot(pc_labels, cumulative_percentages, marker="o")
    axes[1].set_title("Cumulative PVE")

    figure.suptitle("Dataset 2 Scree Plot")
    figure.tight_layout()
    figure.savefig("dataset2_scree.png", dpi=300)
    plt.show()


def print_component_loadings(pca):
    feature_names = ["x1", "x2", "x3", "x4", "x5"]
    loadings = pca.components_

    print("Feature\tPC1\tPC2\tPC3\tPC4\tPC5")

    for feature_index in range(len(feature_names)):
        line = feature_names[feature_index]

        # get the loading for this feature on each pc.
        for pc_index in range(pca.n_components_):
            loading = loadings[pc_index][feature_index]
            line = line + "\t" + f"{loading:.4f}"

        print(line)


def plot_scores(pca, standardized_features):
    # turn the standardized features into scores on the pc axes.
    scores = pca.transform(standardized_features)

    pc1_scores = scores[:, 0]
    pc2_scores = scores[:, 1]

    plt.figure()
    plt.scatter(pc1_scores, pc2_scores)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Dataset 2 PCA Scores")
    plt.tight_layout()
    plt.savefig("dataset2_scores.png", dpi=300)
    plt.show()


def plot_loadings(pca):
    feature_names = ["x1", "x2", "x3", "x4", "x5"]
    loadings = pca.components_

    plt.figure(figsize=(5, 5))

    for index in range(len(feature_names)):
        # use the pc1 and pc2 loadings to place each feature's arrow.
        pc1_loading = loadings[0][index]
        pc2_loading = loadings[1][index]

        plt.annotate(
            "",
            xy=(pc1_loading, pc2_loading),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->"}
        )

        # move the x5 label down because its arrow is close to x4.
        label_y = pc2_loading + 0.03
        if feature_names[index] == "x5":
            label_y = pc2_loading - 0.10

        plt.text(pc1_loading + 0.03, label_y, feature_names[index])

    plt.axhline(0, color="lightgray")
    plt.axvline(0, color="lightgray")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Dataset 2 PCA Loadings")
    plt.tight_layout()
    plt.savefig("dataset2_loadings.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    pca, standardized_features = run_pca()
    print_variance_explained(pca)
    print_cumulative_variance_explained(pca)
    print_component_loadings(pca)

    plot_scree(pca)
    plot_scores(pca, standardized_features)
    plot_loadings(pca)