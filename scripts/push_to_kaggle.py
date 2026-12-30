#!/usr/bin/env python3
"""Package this project as a Kaggle script kernel and start a training run."""

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KERNEL_CODE_FILE = "run_training.py"


def project_files():
    """Return only the source, configs, and dependency list needed to train."""
    files = [PROJECT_ROOT / "requirements.txt"]
    for source_dir in (PROJECT_ROOT / "src", PROJECT_ROOT / "configs"):
        files.extend(
            path
            for path in source_dir.rglob("*")
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}
        )
    return sorted(files)


def make_project_archive():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in project_files():
            bundle.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    return base64.b64encode(archive.getvalue()).decode("ascii")


def make_kernel_runner(
    archive_b64,
    train_device="xla",
    training_script="src/train.py",
    model_config="configs/models/bert_reader.yaml",
    batch_size=None,
    microbatch_size=None,
    epochs=None,
    data_config="configs/data/hotpotqa_distractor_full.yaml",
):
    encoded_lines = textwrap.wrap(archive_b64, width=100)
    archive_literal = "\n".join(f'    "{line}"' for line in encoded_lines)
    runner = '''\
        """Bootstrap and run the packaged MultihopQA trainer on Kaggle."""

        import base64
        import io
        import os
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        import zipfile

        TRAIN_DEVICE = "__TRAIN_DEVICE__"
        TRAINING_SCRIPT = "__TRAINING_SCRIPT__"
        MODEL_CONFIG = "__MODEL_CONFIG__"
        DATA_CONFIG = __DATA_CONFIG__
        BATCH_SIZE = __BATCH_SIZE__
        MICROBATCH_SIZE = __MICROBATCH_SIZE__
        EPOCHS = __EPOCHS__
        PROJECT_ARCHIVE = (
            __ARCHIVE_LITERAL__
        )

        def main():
            working_dir = Path("/kaggle/working")
            if not working_dir.is_dir():
                working_dir = Path.cwd()
            project_dir = working_dir / "multihopqa_project"
            project_dir.mkdir(parents=True, exist_ok=True)

            archive_data = base64.b64decode(PROJECT_ARCHIVE)
            with zipfile.ZipFile(io.BytesIO(archive_data)) as project_archive:
                project_archive.extractall(project_dir)

            os.chdir(project_dir)
            sys.path.insert(0, str(project_dir / "src"))

            try:
                import datasets  # noqa: F401
                import torch  # noqa: F401
                import transformers  # noqa: F401
                import yaml  # noqa: F401
                import tqdm  # noqa: F401
            except (ImportError, AttributeError):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-r",
                        str(project_dir / "requirements.txt"),
                    ],
                    check=True,
                )

            if TRAIN_DEVICE == "xla":
                try:
                    import torch_xla  # noqa: F401
                except ImportError as error:
                    raise RuntimeError(
                        "This Kaggle run was configured for TPU, but its image "
                        "does not contain torch_xla. Kaggle may not have assigned "
                        "the requested TPU accelerator to this pushed kernel."
                    ) from error

            import yaml

            data_config_path = project_dir / DATA_CONFIG
            with data_config_path.open(encoding="utf-8") as config_file:
                data_config = yaml.safe_load(config_file)
            if data_config.get("holdout_ids"):
                if TRAINING_SCRIPT != "src/train.py" or TRAIN_DEVICE == "xla":
                    raise ValueError("A training holdout requires a joint reader on GPU or CPU.")
                with tempfile.TemporaryDirectory(prefix="hotpotqa-") as temporary_dir:
                    scratch = Path(temporary_dir)
                    data_config.update(cache_dir=str(scratch / "cache"), output_dir=str(scratch / "source"))
                    source_config = scratch / "source.yaml"
                    source_config.write_text(yaml.safe_dump(data_config), encoding="utf-8")
                    run_training(project_dir, source_config, data_config, scratch / "holdout")
            else:
                run_training(project_dir, data_config_path, data_config)


        def run_training(project_dir, data_config_path, data_config, holdout_dir=None):
            import yaml

            data_dir = Path(data_config["output_dir"])
            if not data_dir.is_absolute():
                data_dir = project_dir / data_dir
            required_splits = (data_dir / "train.jsonl", data_dir / "validation.jsonl")
            if not all(path.is_file() for path in required_splits):
                print("Prepared HotpotQA splits were not found; preparing them now.")
                subprocess.run(
                    [sys.executable, "src/prepare_hotpotqa.py", "--config", str(data_config_path)],
                    cwd=project_dir,
                    check=True,
                )
            if holdout_dir is not None:
                subprocess.run(
                    [sys.executable, "src/run_hotpotqa_holdout.py", "stage",
                     "--data-config", str(data_config_path), "--output", str(holdout_dir)],
                    check=True,
                )
                data_config_path = holdout_dir / "data.yaml"

            print(f"Training project files are in {project_dir}")
            command = [sys.executable, TRAINING_SCRIPT, "--device", TRAIN_DEVICE,
                       "--data-config", str(data_config_path)]
            if TRAINING_SCRIPT == "src/train.py":
                command.extend(["--model-config", MODEL_CONFIG])
                if BATCH_SIZE is not None:
                    command.extend(["--batch-size", str(BATCH_SIZE)])
                if MICROBATCH_SIZE is not None:
                    command.extend(["--microbatch-size", str(MICROBATCH_SIZE)])
                if EPOCHS is not None:
                    command.extend(["--epochs", str(EPOCHS)])
            subprocess.run(
                command,
                cwd=project_dir,
                check=True,
            )
            if holdout_dir is not None:
                with open(MODEL_CONFIG, encoding="utf-8") as config_file:
                    model_config = yaml.safe_load(config_file)
                checkpoint = Path(model_config["checkpoint_dir"]) / "best_reader.pt"
                subprocess.run(
                    [sys.executable, "src/run_hotpotqa_holdout.py", "evaluate",
                     "--checkpoint", str(checkpoint), "--validation", str(data_dir / "validation.jsonl"),
                     "--output", str(Path(model_config["run_dir"])), "--device", TRAIN_DEVICE],
                    check=True,
                )
            print(f"Training artifacts are under {project_dir / 'outputs'}")


        if __name__ == "__main__":
            main()
    '''
    runner = textwrap.dedent(runner)
    runner = runner.replace("__ARCHIVE_LITERAL__", archive_literal)
    runner = runner.replace("__TRAINING_SCRIPT__", training_script)
    runner = runner.replace("__MODEL_CONFIG__", model_config)
    runner = runner.replace("__DATA_CONFIG__", repr(data_config))
    runner = runner.replace("__BATCH_SIZE__", repr(batch_size))
    runner = runner.replace("__MICROBATCH_SIZE__", repr(microbatch_size))
    runner = runner.replace("__EPOCHS__", repr(epochs))
    return runner.replace("__TRAIN_DEVICE__", train_device)


def title_from_kernel_id(kernel_id):
    slug = kernel_id.split("/", maxsplit=1)[1]
    return " ".join(part.capitalize() for part in slug.replace("_", "-").split("-"))


def write_kernel_bundle(
    directory,
    kernel_id,
    title,
    is_private,
    accelerator="tpu",
    training_script="src/train.py",
    model_config="configs/models/bert_reader.yaml",
    batch_size=None,
    microbatch_size=None,
    epochs=None,
    data_config="configs/data/hotpotqa_distractor_full.yaml",
):
    if accelerator not in {"gpu", "cpu", "tpu"}:
        raise ValueError(f"Unsupported Kaggle accelerator: {accelerator}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / KERNEL_CODE_FILE).write_text(
        make_kernel_runner(
            make_project_archive(),
            train_device={"gpu": "cuda", "cpu": "cpu", "tpu": "xla"}[accelerator],
            training_script=training_script,
            model_config=model_config,
            batch_size=batch_size,
            microbatch_size=microbatch_size,
            epochs=epochs,
            data_config=data_config,
        ),
        encoding="utf-8",
    )
    metadata = {
        "id": kernel_id,
        "title": title,
        "code_file": KERNEL_CODE_FILE,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true" if is_private else "false",
        "enable_gpu": "true" if accelerator == "gpu" else "false",
        "enable_tpu": "true" if accelerator == "tpu" else "false",
        "enable_internet": "true",
        "machine_shape": {
            "gpu": "NvidiaTeslaT4",
            "tpu": "TpuV5E8",
        }.get(accelerator, ""),
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (directory / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def build_push_command(staging_dir, accelerator):
    """Build the Kaggle CLI command for the selected accelerator."""
    command = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    accelerator_shapes = {"gpu": "NvidiaTeslaT4", "tpu": "TpuV5E8"}
    if accelerator in accelerator_shapes:
        command.extend(["--accelerator", accelerator_shapes[accelerator]])
    return command


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Push this project as a Kaggle script kernel. Kaggle starts the trainer "
            "after the upload completes."
        )
    )
    parser.add_argument(
        "--kernel-id",
        default=os.environ.get("KAGGLE_KERNEL_ID"),
        help="Kaggle owner/slug (or set KAGGLE_KERNEL_ID).",
    )
    parser.add_argument(
        "--title",
        help="Kernel title. Defaults to a title derived from the slug.",
    )
    accelerator_group = parser.add_mutually_exclusive_group()
    accelerator_group.add_argument(
        "--cpu",
        action="store_true",
        help="Request a CPU kernel instead of an accelerator.",
    )
    accelerator_group.add_argument(
        "--gpu",
        action="store_true",
        help="Request a Kaggle NVIDIA T4 GPU kernel.",
    )
    accelerator_group.add_argument(
        "--tpu",
        action="store_true",
        help="Request a Kaggle TPU v5e-8 kernel (the default).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the Kaggle kernel public. Kernels are private by default.",
    )
    parser.add_argument(
        "--transformer-baseline",
        action="store_true",
        help="Run the older support-only baseline instead of the joint QA reader.",
    )
    parser.add_argument(
        "--reader",
        choices=("bert", "gat"),
        default="bert",
        help="Joint QA reader to train: fine-tuned BERT baseline or graph-enhanced GAT.",
    )
    parser.add_argument("--model-config", help="Custom reader YAML packaged from configs/.")
    parser.add_argument(
        "--data-config", default="configs/data/hotpotqa_distractor_full.yaml",
        help="Data YAML packaged from configs/.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override the model config batch size for the joint QA reader.",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        help=(
            "Per-process microbatch size for the joint QA reader. Gradient "
            "accumulation preserves the requested global batch size."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override the configured number of epochs for the joint QA reader.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        help="Keep the generated upload files in this directory for inspection.",
    )
    arguments = parser.parse_args()
    if arguments.transformer_baseline and (arguments.reader != "bert" or arguments.model_config):
        parser.error("--transformer-baseline cannot be combined with a custom or GAT reader")
    for name in ("model_config", "data_config"):
        value = getattr(arguments, name)
        if value is not None:
            path = (PROJECT_ROOT / value).resolve()
            if (not path.is_relative_to(PROJECT_ROOT / "configs") or not path.is_file()
                    or path.suffix not in {".yaml", ".yml"}):
                parser.error(f"--{name.replace('_', '-')} must name a YAML file in configs/")
            setattr(arguments, name, path.relative_to(PROJECT_ROOT).as_posix())
    if arguments.batch_size is not None and arguments.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if arguments.microbatch_size is not None and arguments.microbatch_size < 1:
        parser.error("--microbatch-size must be a positive integer")
    if arguments.epochs is not None and arguments.epochs < 1:
        parser.error("--epochs must be a positive integer")
    if arguments.transformer_baseline and (
        arguments.batch_size is not None
        or arguments.microbatch_size is not None
        or arguments.epochs is not None
    ):
        parser.error(
            "--batch-size, --microbatch-size, and --epochs are supported only "
            "for the joint QA reader"
        )
    if arguments.microbatch_size is not None and arguments.batch_size is None:
        parser.error("--microbatch-size requires --batch-size")
    if not arguments.kernel_id or arguments.kernel_id.count("/") != 1:
        parser.error("--kernel-id must be Kaggle's owner/slug, or set KAGGLE_KERNEL_ID")
    owner, slug = arguments.kernel_id.split("/", maxsplit=1)
    if not owner or not slug:
        parser.error("--kernel-id must include both a Kaggle owner and a kernel slug")
    if shutil.which("kaggle") is None:
        parser.error("Kaggle CLI was not found; install and configure the Kaggle API first")
    return arguments


def main():
    arguments = parse_args()
    title = arguments.title or title_from_kernel_id(arguments.kernel_id)
    accelerator = "cpu" if arguments.cpu else "gpu" if arguments.gpu else "tpu"
    training_script = (
        "src/train_transformer_baseline.py"
        if arguments.transformer_baseline
        else "src/train.py"
    )
    model_config = (
        "configs/models/transformer_support_baseline.yaml"
        if arguments.transformer_baseline
        else arguments.model_config or f"configs/models/{arguments.reader}_reader.yaml"
    )

    if arguments.staging_dir:
        staging_dir = arguments.staging_dir.resolve()
        write_kernel_bundle(
            staging_dir,
            arguments.kernel_id,
            title,
            is_private=not arguments.public,
            accelerator=accelerator,
            training_script=training_script,
            model_config=model_config,
            batch_size=arguments.batch_size,
            microbatch_size=arguments.microbatch_size,
            epochs=arguments.epochs,
            data_config=arguments.data_config,
        )
        subprocess.run(build_push_command(staging_dir, accelerator), check=True)
    else:
        with tempfile.TemporaryDirectory(prefix="multihopqa-kaggle-") as temporary_dir:
            staging_dir = Path(temporary_dir)
            write_kernel_bundle(
                staging_dir,
                arguments.kernel_id,
                title,
                is_private=not arguments.public,
                accelerator=accelerator,
                training_script=training_script,
                model_config=model_config,
                batch_size=arguments.batch_size,
                microbatch_size=arguments.microbatch_size,
                epochs=arguments.epochs,
                data_config=arguments.data_config,
            )
            subprocess.run(build_push_command(staging_dir, accelerator), check=True)

    print(f"Pushed {arguments.kernel_id}; Kaggle will run the trainer.")


if __name__ == "__main__":
    main()
