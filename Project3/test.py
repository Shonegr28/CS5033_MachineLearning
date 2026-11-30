import pandas as pd
import matplotlib.pyplot as plt


def plot_datasets():
    fig = plt.figure(figsize=(18, 9))

    for i in range(1, 8):
        # load the dataset
        data = pd.read_csv(f"data/Dataset {i}.csv")

        if i <= 5:
            # plot the 2d datasets
            ax = fig.add_subplot(2, 4, i)
            ax.scatter(data.iloc[:, 0], data.iloc[:, 1], s=5)

        else:
            # plot the 3d datasets
            ax = fig.add_subplot(2, 4, i, projection="3d")
            ax.scatter(
                data.iloc[:, 0],
                data.iloc[:, 1],
                data.iloc[:, 2],
                s=5
            )
            ax.set_zlabel("z")

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Dataset {i} (n = {len(data)})")

    fig.suptitle("Original Dataset Distributions", fontsize=16)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_datasets()