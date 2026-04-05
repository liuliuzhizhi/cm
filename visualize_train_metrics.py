import argparse
from glob import glob
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensorboard_root", type=str, default="./tensorboard")
    parser.add_argument("--out_dir", type=str, default="./visualization")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from tensorboard.backend.event_processing import event_accumulator
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit(f"Missing deps for plotting: {exc}")

    events = sorted(glob(str(Path(args.tensorboard_root) / "**" / "events.out.tfevents.*"), recursive=True))
    if not events:
        raise SystemExit("No TensorBoard event files found.")

    event_file = events[-1]
    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()

    def plot_pair(tag_a, tag_b, title, out_name):
        plt.figure(figsize=(8, 5))
        for t in (tag_a, tag_b):
            if t in ea.Tags().get("scalars", []):
                steps = [e.step for e in ea.Scalars(t)]
                vals = [e.value for e in ea.Scalars(t)]
                plt.plot(steps, vals, label=t)
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.title(title)
        plt.legend()
        out_file = out_dir / out_name
        plt.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close()
        print(out_file)

    plot_pair("train_loss", "val_loss", "Train vs Val Loss", "loss_train_val.png")
    plot_pair("phys_loss", "val_phys_loss", "Phys Loss vs Val Phys Loss", "loss_phys.png")


if __name__ == "__main__":
    main()
