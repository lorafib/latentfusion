from pathlib import Path

import wandb
import re
import glob


def version_to_int(artifact) -> int:
    """Convert versions of the form vX to X. For example, v12 to 12."""
    return int(artifact.version[1:])


def download_checkpoint(
    run_id: str,
    download_dir: Path,
    version: str | None,
) -> Path:
    api = wandb.Api()
    run = api.run(run_id)

    # Find the latest saved model checkpoint.
    chosen = None
    for artifact in run.logged_artifacts():
        if artifact.type != "model" or artifact.state != "COMMITTED":
            continue

        # If no version is specified, use the latest.
        if version is None:
            if chosen is None or version_to_int(artifact) > version_to_int(chosen):
                chosen = artifact

        # If a specific verison is specified, look for it.
        elif version == artifact.version:
            chosen = artifact
            break

    # Download the checkpoint.
    download_dir.mkdir(exist_ok=True, parents=True)
    root = download_dir / run_id
    chosen.download(root=root)
    return root / "model.ckpt"


def update_checkpoint_path(current_chkpt_dir: str | Path, path: str | None, wandb_cfg: dict) -> Path | None:
    if path is None:
        # check if there are already checkpoint available
        current_chkpt_dir = Path(current_chkpt_dir)
        if current_chkpt_dir.exists():
            # Find all .ckpt files matching the pattern
            pattern = re.compile(r"epoch_(\d+)-step_(\d+)\.ckpt$")
            most_recent = None
            max_epoch = -1
            max_step = -1

            print( "found checkpoints", glob.glob(str(current_chkpt_dir/"*.ckpt"), recursive=True))

            for file in glob.glob(str(current_chkpt_dir/"*.ckpt"), recursive=True):
                file = Path(file)
                match = pattern.match(file.name)
                if match:
                    epoch = int(match.group(1))
                    step = int(match.group(2))
                    if (epoch > max_epoch) or (epoch == max_epoch and step > max_step):
                        max_epoch = epoch
                        max_step = step
                        most_recent = file.name

                # if file.name == "last.ckpt": 
                #     most_recent = "last.ckpt"
                #     break

            if most_recent is not None:
                print("most_recent: ", most_recent)
                return current_chkpt_dir / most_recent
        else: print(current_chkpt_dir, "does not exist")
        return None

    if not str(path).startswith("wandb://"):
        return Path(path)

    run_id, *version = path[len("wandb://") :].split(":")
    if len(version) == 0:
        version = None
    elif len(version) == 1:
        version = version[0]
    else:
        raise ValueError("Invalid version specifier!")

    project = wandb_cfg["project"]
    return download_checkpoint(
        f"{project}/{run_id}",
        Path("checkpoints"),
        version,
    )
