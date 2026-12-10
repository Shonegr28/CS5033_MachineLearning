from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# gridworld settings
GRID_SIZE = 5
GAMMA = 0.9
NUM_ITERATIONS = 10

# special states and where they take the agent
A = (0, 1)
A_PRIME = (4, 1)
B = (0, 3)
B_PRIME = (2, 3)

# rewards
A_REWARD = 10
B_REWARD = 5
MOVE_REWARD = 0
WALL_REWARD = -1

CONVERGENCE_THRESHOLD = 1e-8

# each action changes the row or column of the agent
ACTIONS = {
    "north": (-1, 0),
    "south": (1, 0),
    "east": (0, 1),
    "west": (0, -1)
}


def transition(state, action, b_reward=B_REWARD):
    # special states have the same transition for every action
    if state == A:
        return A_PRIME, A_REWARD

    if state == B:
        return B_PRIME, b_reward

    # calculate the next position
    row, col = state
    row_change, col_change = ACTIONS[action]
    new_row = row + row_change
    new_col = col + col_change

    # the agent stays in the same state if it hits a wall
    if new_row < 0 or new_row >= GRID_SIZE:
        return state, WALL_REWARD

    if new_col < 0 or new_col >= GRID_SIZE:
        return state, WALL_REWARD

    return (new_row, new_col), MOVE_REWARD


def create_random_policy():
    policy = {}
    probability = 1 / len(ACTIONS)

    # every action has the same probability in every state
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            policy[state] = {}

            for action in ACTIONS:
                policy[state][action] = probability

    return policy


def iterative_policy_evaluation(policy, b_reward=B_REWARD):
    # start with zero values for all states
    values = np.zeros((GRID_SIZE, GRID_SIZE))
    value_history = []
    change_history = []

    for iteration in range(NUM_ITERATIONS):
        # keep the old grid unchanged during the sweep
        new_values = np.zeros((GRID_SIZE, GRID_SIZE))

        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                state = (row, col)
                state_value = 0.0

                for action in ACTIONS:
                    probability = policy[state][action]
                    next_state, reward = transition(state, action, b_reward)

                    # combine immediate reward and discounted future value
                    action_value = reward + GAMMA * values[next_state]
                    state_value += probability * action_value

                new_values[state] = state_value

        # record the signed change in each cell
        changes = new_values - values
        value_history.append(new_values.copy())
        change_history.append(changes.copy())

        print(f"\nIteration {iteration + 1}")
        print("State values:")
        print(np.round(new_values, 4))
        print("Changes in state values:")
        print(np.round(changes, 4))

        values = new_values

    return value_history, change_history


def plot_heatmap(ax, data, title, limit):
    # red for negative, white/yellow near zero, green for positive
    image = ax.imshow(data, cmap="RdYlGn", vmin=-limit, vmax=limit)

    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))

    # draw lines between cells
    ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # show the numerical value in each cell
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            value = data[row, col]
            color = "black"

            # use white text on darker cells
            if abs(value) > 0.6 * limit:
                color = "white"

            ax.text(
                col, row, f"{value:.4f}",
                ha="center", va="center",
                color=color, fontsize=9
            )

    return image


def plot_results(value_history, change_history, policy_name, output_folder):
    # save figures relative to the location of main.py
    output_folder = Path(__file__).resolve().parent / output_folder
    output_folder.mkdir(parents=True, exist_ok=True)

    print(f"Saving figures to: {output_folder}")

    # keep the color scales consistent across all iterations
    value_limit = max(np.max(np.abs(value_history)), 1e-12)
    change_limit = max(np.max(np.abs(change_history)), 1e-12)

    for iteration in range(len(value_history)):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5),
                                 constrained_layout=True)

        fig.suptitle(f"{policy_name} - Iteration {iteration + 1}")

        # create the state values heatmap
        value_image = plot_heatmap(
            axes[0], value_history[iteration], "State Values", value_limit
        )

        # create the changes in state values heatmap
        change_image = plot_heatmap(
            axes[1], change_history[iteration],
            "Change in State Values", change_limit
        )

        # add a colorbar with only three labels to each heatmap
        fig.colorbar(
            value_image,
            ax=axes[0],
            orientation="horizontal",
            ticks=[-value_limit, 0, value_limit],
            shrink=0.6
        )

        fig.colorbar(
            change_image,
            ax=axes[1],
            orientation="horizontal",
            ticks=[-change_limit, 0, change_limit],
            shrink=0.6
        )

        # save each iteration as a separate figure
        filename = output_folder / f"iteration_{iteration + 1:02d}.png"

        fig.savefig(filename, dpi=300,
                    bbox_inches="tight", facecolor="white")

        print(f"Saved: {filename}")

        plt.close(fig)


def plot_policy_comparison(random_values, optimal_values):
    # calculate the difference between the final state values
    difference = optimal_values - random_values

    # create the folder for the comparison figure
    output_folder = Path(__file__).resolve().parent / "figures/optimal_policy_comparison"
    output_folder.mkdir(parents=True, exist_ok=True)

    # calculate the color scale limit
    limit = max(np.max(np.abs(difference)), 1e-12)

    # create the heatmap showing the difference
    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)

    image = plot_heatmap(
        ax,
        difference,
        "Optimal Policy - Uniform Random Policy (Iteration 10)",
        limit
    )

    # add the color scale
    fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        ticks=[-limit, 0, limit],
        shrink=0.6
    )

    # save the comparison figure
    filename = output_folder / "policy_comparison.png"
    fig.savefig(filename, dpi=300,
                bbox_inches="tight", facecolor="white")

    plt.close(fig)

    # display the differences and summary statistics
    print("\n--- Policy Comparison ---")
    print("Difference in state values:")
    print(np.round(difference, 4))

    print(f"Mean difference: {np.mean(difference):.4f}")
    print(f"Maximum difference: {np.max(difference):.4f}")
    print(f"Minimum difference: {np.min(difference):.4f}")

    print(f"Saved: {filename}")

def value_iteration(b_reward=B_REWARD):
    # start with zero values for all states
    values = np.zeros((GRID_SIZE, GRID_SIZE))
    iteration = 0

    while True:
        new_values = np.zeros((GRID_SIZE, GRID_SIZE))

        # go through every state in the grid
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                state = (row, col)
                action_values = []

                # calculate the value of every possible action
                for action in ACTIONS:
                    next_state, reward = transition(state, action, b_reward)
                    action_value = reward + GAMMA * values[next_state]
                    action_values.append(action_value)

                # choose the highest action value
                new_values[state] = max(action_values)

        # check the largest change across all states
        delta = np.max(np.abs(new_values - values))
        values = new_values
        iteration += 1

        # stop when the values have sufficiently converged
        if delta < CONVERGENCE_THRESHOLD:
            break

    print(f"\nValue iteration converged after {iteration} sweeps")
    print(f"Maximum absolute change: {delta:.10f}")

    return values

def extract_optimal_policy(values, b_reward=B_REWARD):
    policy = {}

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            action_values = {}

            # calculate the value of every possible action
            for action in ACTIONS:
                next_state, reward = transition(state, action, b_reward)
                action_values[action] = reward + GAMMA * values[next_state]

            best_value = max(action_values.values())
            best_actions = []

            # find all actions that have the highest value
            for action in ACTIONS:
                if abs(action_values[action] - best_value) < CONVERGENCE_THRESHOLD:
                    best_actions.append(action)

            # assign equal probabilities to the optimal actions
            policy[state] = {}

            for action in ACTIONS:
                if action in best_actions:
                    policy[state][action] = 1 / len(best_actions)
                else:
                    policy[state][action] = 0.0

    return policy


def evaluate_b7():
    # increase the reward at b from 5 to 7
    b_reward = 7

    # find the optimal state values for b7
    values = value_iteration(b_reward)

    # extract the optimal policy for the new environment
    policy = extract_optimal_policy(values, b_reward)

    # evaluate the fixed optimal policy for ten sweeps
    value_history, change_history = iterative_policy_evaluation(
        policy, b_reward
    )

    return policy, value_history, change_history


def evaluate_b6():
    # increase the reward at b from 5 to 6
    b_reward = 6

    # find the optimal state values for b6
    values = value_iteration(b_reward)

    # extract the optimal policy for the new environment
    policy = extract_optimal_policy(values, b_reward)

    # evaluate the fixed optimal policy for ten sweeps
    value_history, change_history = iterative_policy_evaluation(
        policy, b_reward
    )

    return policy, value_history, change_history


def plot_optimal_policy_comparison(original_policy, modified_policy, variant):
    # create a separate folder for optimal policy comparisons
    output_folder = Path(__file__).resolve().parent / "figures/optimal_policy_comparison"
    output_folder.mkdir(parents=True, exist_ok=True)

    arrows = {
        "north": "↑",
        "south": "↓",
        "east": "→",
        "west": "←"
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 5),
                             constrained_layout=True)

    fig.suptitle(f"Optimal Policy Comparison - Original vs {variant}")

    changed_states = []

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)

            # get the optimal actions from both policies
            original_actions = set()
            modified_actions = set()

            for action in ACTIONS:
                if original_policy[state][action] > 0:
                    original_actions.add(action)

                if modified_policy[state][action] > 0:
                    modified_actions.add(action)

            # highlight states where the optimal actions changed
            color = "#ffffbf"

            if original_actions != modified_actions:
                changed_states.append(state)

                if modified_actions - original_actions:
                    color = "#a6d96a"
                else:
                    color = "#f46d43"

            # draw the original and modified policy cells
            for ax, actions in zip(axes, [original_actions, modified_actions]):
                cell = plt.Rectangle(
                    (col - 0.5, row - 0.5), 1, 1,
                    facecolor=color,
                    edgecolor="gray"
                )

                ax.add_patch(cell)

                # display all optimal actions in the cell
                text = ""

                for action in ACTIONS:
                    if action in actions:
                        text += arrows[action] + " "

                if state == A:
                    text = "A\n" + text
                elif state == B:
                    text = "B\n" + text

                ax.text(
                    col, row, text.strip(),
                    ha="center", va="center", fontsize=13
                )

    # format both grids
    axes[0].set_title("Original Optimal Policy (B = 5)")
    axes[1].set_title(f"{variant} Optimal Policy")

    for ax in axes:
        ax.set_xlim(-0.5, GRID_SIZE - 0.5)
        ax.set_ylim(GRID_SIZE - 0.5, -0.5)
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_aspect("equal")

    # explain the colors used in the comparison
    fig.supxlabel(
        "yellow: unchanged | green: new optimal actions | red: removed actions only",
        fontsize=10
    )

    # save the comparison figure
    filename = output_folder / f"optimal_policy_{variant}.png"

    fig.savefig(filename, dpi=300,
                bbox_inches="tight", facecolor="white")

    plt.close(fig)

    # report how many states changed and their locations
    print(f"\n--- Original vs {variant} Policy ---")
    print(f"Changed states: {len(changed_states)}/{GRID_SIZE ** 2}")
    print(f"Locations: {changed_states}")
    print(f"Saved: {filename}")


def plot_results_summary(experiments):
    # create the folder for the summary table
    output_folder = Path(__file__).resolve().parent / "figures/summary"
    output_folder.mkdir(parents=True, exist_ok=True)

    # metrics that we want to compare across experiments
    metrics = [
        "Reward at B",
        "Mean state value",
        "State A value",
        "State B value",
        "Maximum state value",
        "Minimum state value",
        "Positive-valued states",
        "Maximum absolute change"
    ]

    columns = ["Metric"]
    table_data = []

    for metric in metrics:
        table_data.append([metric])

    # calculate the metrics for each experiment
    for name, b_reward, values, changes in experiments:
        columns.append(name)

        final_values = values[-1]
        final_changes = changes[-1]

        results = [
            f"{b_reward}",
            f"{np.mean(final_values):.4f}",
            f"{final_values[A]:.4f}",
            f"{final_values[B]:.4f}",
            f"{np.max(final_values):.4f}",
            f"{np.min(final_values):.4f}",
            f"{np.sum(final_values > 0)}/25",
            f"{np.max(np.abs(final_changes)):.4f}"
        ]

        for i in range(len(metrics)):
            table_data[i].append(results[i])

    # create the summary table
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axis("off")

    ax.set_title(
        "Experimental Results After Ten Evaluation Sweeps",
        fontsize=13,
        pad=15
    )

    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        cellLoc="center",
        colWidths=[0.32, 0.17, 0.17, 0.17, 0.17],
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.7)

    # format the header and metric names
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("gray")
        cell.set_linewidth(0.5)

        if row == 0:
            cell.set_facecolor("#a6d96a")
            cell.set_text_props(weight="bold")
        elif col == 0:
            cell.set_facecolor("#ffffbf")
            cell.set_text_props(ha="left")
        else:
            cell.set_facecolor("white")

    # save the summary table
    filename = output_folder / "results_summary.png"

    fig.savefig(filename, dpi=300,
                bbox_inches="tight", facecolor="white")

    plt.close(fig)

    print(f"Saved: {filename}")

if __name__ == "__main__":

    # steps 3-4: uniform random policy
    print("\n--- Uniform Random Policy ---")

    random_policy = create_random_policy()

    random_values, random_changes = iterative_policy_evaluation(
        random_policy
    )

    # plot_results(
    #     random_values,
    #     random_changes,
    #     "Uniform Random Policy",
    #     "figures"
    # )

    # steps 5-6: optimal policy
    print("\n--- Optimal Policy ---")

    optimal_values = value_iteration()

    optimal_policy = extract_optimal_policy(optimal_values)

    optimal_value_history, optimal_change_history = iterative_policy_evaluation(
        optimal_policy
    )

    # plot_results(
    #     optimal_value_history,
    #     optimal_change_history,
    #     "Optimal Policy",
    #     "figures/optimal_policy"
    # )

    # step 7: compare the final state values of both policies
    # plot_policy_comparison(
    #     random_values[-1],
    #     optimal_value_history[-1]
    # )

    # steps 9-10: b7 optimal policy
    print("\n--- B7 Optimal Policy ---")

    b7_policy, b7_values, b7_changes = evaluate_b7()

    # plot_results(
    #     b7_values,
    #     b7_changes,
    #     "B7 Optimal Policy",
    #     "figures/B7"
    # )

    # steps 12-13: b6 optimal policy
    print("\n--- B6 Optimal Policy ---")

    b6_policy, b6_values, b6_changes = evaluate_b6()

    # generate and save the b6 figures
    # plot_results(
    #     b6_values,
    #     b6_changes,
    #     "B6 Optimal Policy",
    #     "figures/B6"
    # )

        # compare the original optimal policy with b7
    plot_optimal_policy_comparison(
        optimal_policy,
        b7_policy,
        "B7"
    )

    # compare the original optimal policy with b6
    plot_optimal_policy_comparison(
        optimal_policy,
        b6_policy,
        "B6"
    )

        # summarize the results of all four experiments
    experiments = [
        ("Random", 5, random_values, random_changes),
        ("Optimal", 5, optimal_value_history, optimal_change_history),
        ("B7", 7, b7_values, b7_changes),
        ("B6", 6, b6_values, b6_changes)
    ]

    plot_results_summary(experiments)