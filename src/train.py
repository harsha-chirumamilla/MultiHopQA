import argparse
import importlib.util
import json
import os
import socket
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoConfig, AutoModel, AutoTokenizer

from multihopqa.data.dataset import HotpotJsonlDataset
from multihopqa.data.reader_collator import HotpotQAReaderCollator
from multihopqa.models.reader_qa import HotpotQAReader
from multihopqa.training.reader_trainer import audit_reader_span_alignment
from multihopqa.training.reader_trainer import train_reader
from multihopqa.utils.config import check_data_config
from multihopqa.utils.config import load_config
from multihopqa.utils.seed import set_seed


def resolve_device(requested_device):
    """Choose a backend without importing/initializing XLA in the parent process."""
    if requested_device == "xla":
        if importlib.util.find_spec("torch_xla") is None:
            raise RuntimeError(
                "PyTorch/XLA is not installed. Select Kaggle's TPU runtime, which "
                "provides a torch_xla build compatible with its PyTorch version."
            )
        return "xla"

    if requested_device == "auto":
        tpu_environment = (
            os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
            or bool(os.environ.get("XRT_TPU_CONFIG"))
            or bool(os.environ.get("TPU_NAME"))
        )
        if tpu_environment:
            if importlib.util.find_spec("torch_xla") is None:
                raise RuntimeError(
                    "A TPU runtime was detected, but torch_xla is unavailable. "
                    "Use Kaggle's TPU image or run with --device cpu/cuda."
                )
            return "xla"
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    return requested_device


def build_model_and_tokenizer(model_config, device, is_master=True, *, encoder_assets=None):
    import string
    from multihopqa.experiments.sentence_representation import QUESTION_STOPWORDS

    if encoder_assets is None:
        model_name = model_config["model_name"]
        revision = model_config.get("encoder_revision")
        if is_master:
            print(f"Loading tokenizer and text encoder: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, revision=revision)
        encoder = AutoModel.from_pretrained(model_name, revision=revision)
    else:
        tokenizer = AutoTokenizer.from_pretrained(encoder_assets, use_fast=True, local_files_only=True)
        # Inference loads the complete fine-tuned encoder from the reader checkpoint.
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(encoder_assets, local_files_only=True))
    # This reader only consumes token-level states. Removing BERT's unused
    # pooler lets DDP use its faster reducer path without unused-grad
    # discovery on every backward pass.
    if getattr(encoder, "pooler", None) is not None:
        encoder.pooler = None
    model = HotpotQAReader(
        encoder=encoder,
        use_graph=model_config["use_graph"],
        graph_hidden_size=model_config.get("graph_hidden_size", 128),
        attention_heads=model_config.get("attention_heads", 4),
        graph_layers=model_config.get("graph_layers"),
        graph_residual=model_config.get("graph_residual", False),
        sentence_attention_layers=model_config.get("sentence_attention_layers"),
        sentence_attention_head_size=model_config.get("sentence_attention_head_size", 16),
        sentence_ffn_width=model_config.get("sentence_ffn_width", 128),
        dropout=model_config["dropout"],
        answer_support_bias=model_config["answer_support_bias"],
        use_typed_edge_bias=model_config.get("use_typed_edge_bias", True),
        use_entity_rarity_prior=model_config.get("use_entity_rarity_prior", True),
        graph_token_fusion=model_config.get("graph_token_fusion", "additive"),
        sentence_pooling=model_config.get("sentence_pooling", "mean"),
        question_separator_id=tokenizer.sep_token_id,
        question_ignored_ids=tokenizer.convert_tokens_to_ids(
            [*QUESTION_STOPWORDS, *string.punctuation]
        ),
    ).to(device)
    return model, tokenizer


def resolve_batch_settings(model_config, world_size):
    """Resolve per-process microbatches and accumulation for a global batch."""
    global_batch_size = int(model_config["batch_size"])
    microbatch_size = model_config.get("microbatch_size")
    if microbatch_size is None:
        if global_batch_size % world_size:
            raise ValueError(
                f"Global batch size {global_batch_size} must be divisible by "
                f"the worker count {world_size}."
            )
        microbatch_size = global_batch_size // world_size
    microbatch_size = int(microbatch_size)
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer.")

    batch_per_accumulation = microbatch_size * world_size
    if global_batch_size % batch_per_accumulation:
        raise ValueError(
            f"Global batch size {global_batch_size} must be divisible by "
            f"microbatch_size {microbatch_size} times worker count {world_size}."
        )
    accumulation_steps = global_batch_size // batch_per_accumulation
    return microbatch_size, accumulation_steps


def validate_prepared_data(data_config):
    check_data_config(data_config)
    if (
        "train" not in data_config["splits"]
        or "validation" not in data_config["splits"]
    ):
        raise ValueError("Reader training needs both train and validation splits.")

    data_dir = Path(data_config["output_dir"])
    train_file = data_dir / "train.jsonl"
    validation_file = data_dir / "validation.jsonl"
    if not train_file.exists() or not validation_file.exists():
        raise FileNotFoundError(
            "Prepared train and validation files are required. "
            "Run python src/prepare_hotpotqa.py first."
        )
    return train_file, validation_file


def build_data_loaders(
    train_file,
    validation_file,
    tokenizer,
    model_config,
    batch_size,
    train_sampler=None,
    include_training=True,
    include_validation=True,
    device_type="cpu",
):
    collator = HotpotQAReaderCollator(
        tokenizer,
        max_sequence_length=model_config["max_sequence_length"],
        stride=model_config["window_stride"],
        static_shapes=device_type == "xla",
        static_node_count=model_config.get("static_node_count", 256),
        graph_routing=model_config.get("graph_routing", "anchor"),
        graph_routing_seed=model_config.get("graph_routing_seed", 0),
        graph_paragraph_completion=model_config.get("graph_paragraph_completion", "off"),
        return_span_offsets=model_config.get("decode_from_source", False),
    )
    train_dataset = None
    train_loader = None
    if include_training:
        train_dataset = HotpotJsonlDataset(train_file)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            generator=torch.Generator().manual_seed(model_config["seed"]),
            collate_fn=collator,
            num_workers=0,
            pin_memory=device_type == "cuda",
        )

    validation_loader = None
    validation_dataset = None
    if include_validation:
        validation_dataset = HotpotJsonlDataset(validation_file)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=device_type == "cuda",
        )
    return (
        train_loader,
        validation_loader,
        len(train_dataset) if train_dataset is not None else 0,
        validation_dataset,
    )


def run_single_device(
    arguments,
    model_config,
    train_file,
    validation_file,
    device_name,
):
    device = torch.device("cuda" if device_name == "cuda" else "cpu")
    gpu_count = torch.cuda.device_count() if device_name == "cuda" else 0
    if gpu_count > 1:
        raise RuntimeError(
            "run_single_device cannot handle multiple GPUs; use the DDP launcher."
        )
    elif gpu_count == 1:
        print("Using one GPU.")
    else:
        print("Using CPU. Training will be slow.")

    set_seed(model_config["seed"])
    base_model, tokenizer = build_model_and_tokenizer(model_config, device)
    model = base_model
    microbatch_size, accumulation_steps = resolve_batch_settings(model_config, 1)
    (
        train_loader,
        validation_loader,
        train_count,
        validation_dataset,
    ) = build_data_loaders(
        train_file,
        validation_file,
        tokenizer,
        model_config,
        microbatch_size,
        device_type=device_name,
    )
    print(
        f"Using complete splits: {train_count:,} train and "
        f"{len(validation_dataset):,} validation examples."
    )
    train_reader(
        model,
        train_loader,
        validation_loader,
        device,
        tokenizer,
        model_config,
        gradient_accumulation_steps=accumulation_steps,
    )


def cuda_worker(
    rank,
    world_size,
    init_method,
    arguments,
    model_config,
    train_file,
    validation_file,
):
    """Train one CUDA process per GPU with synchronized DDP updates."""
    from torch.nn.parallel import DistributedDataParallel

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    distributed.init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    try:
        control_group = distributed.new_group(
            ranks=list(range(world_size)),
            backend="gloo",
            timeout=timedelta(minutes=45),
        )
        set_seed(model_config["seed"] + rank)
        local_batch_size, accumulation_steps = resolve_batch_settings(
            model_config, world_size
        )
        is_master = rank == 0

        print(
            f"DDP rank {rank}/{world_size} assigned cuda:{rank} "
            f"({torch.cuda.get_device_name(rank)}), microbatch {local_batch_size}, "
            f"accumulation {accumulation_steps}.",
            flush=True,
        )
        if is_master:
            print(
                f"Using {world_size} CUDA processes with DDP; effective global "
                f"batch size {model_config['batch_size']} = {local_batch_size} per "
                f"GPU x {world_size} GPUs x {accumulation_steps} accumulation steps."
            )
            base_model, tokenizer = build_model_and_tokenizer(
                model_config,
                device,
                is_master=True,
            )
        distributed.barrier()
        if not is_master:
            base_model, tokenizer = build_model_and_tokenizer(
                model_config,
                device,
                is_master=False,
            )

        model = DistributedDataParallel(
            base_model,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
        train_dataset = HotpotJsonlDataset(train_file)
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=model_config["seed"],
            drop_last=False,
        )
        (
            train_loader,
            validation_loader,
            train_count,
            validation_dataset,
        ) = build_data_loaders(
            train_file,
            validation_file,
            tokenizer,
            model_config,
            local_batch_size,
            train_sampler=train_sampler,
            include_validation=is_master,
            device_type="cuda",
        )
        if is_master:
            print(
                f"Using complete splits: {train_count:,} train and "
                f"{len(validation_dataset):,} validation examples."
            )

        train_reader(
            model,
            train_loader,
            validation_loader,
            device,
            tokenizer,
            model_config,
            rank=rank,
            train_sampler=train_sampler,
            distributed_training=True,
            distributed_control_group=control_group,
            gradient_accumulation_steps=accumulation_steps,
        )
    finally:
        distributed.destroy_process_group()


def xla_worker(index, arguments, model_config, train_file, validation_file):
    """Run one PyTorch/XLA worker on its assigned TPU process/device."""
    from torch_xla import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as parallel_loader
    import torch_xla.runtime as xr

    device_type = xr.device_type()
    if device_type != "TPU":
        raise RuntimeError(
            f"PyTorch/XLA reported device type {device_type!r}, not TPU. "
            "The Kaggle push runtime may not have assigned a TPU accelerator."
        )

    device = torch_xla.device()
    rank = index
    world_size = xr.world_size()
    is_master = rank == 0
    if arguments.batch_size is None:
        local_batch_size = arguments.microbatch_size or model_config.get(
            "per_device_batch_size", 1
        )
        accumulation_steps = 1
    else:
        local_batch_size = arguments.microbatch_size or (
            arguments.batch_size // world_size
        )
        if arguments.batch_size % (local_batch_size * world_size) != 0:
            raise ValueError(
                f"--batch-size ({arguments.batch_size}) must be divisible by "
                f"--microbatch-size ({local_batch_size}) times the TPU worker "
                f"count ({world_size})."
            )
        accumulation_steps = arguments.batch_size // (local_batch_size * world_size)
    global_batch_size = local_batch_size * world_size * accumulation_steps

    set_seed(model_config["seed"])
    print(
        f"TPU XLA rank {rank}/{world_size} assigned {device}; microbatch "
        f"{local_batch_size}, accumulation {accumulation_steps}.",
        flush=True,
    )
    if is_master:
        print(
            f"Using Kaggle TPU with {world_size} XLA workers; "
            f"effective global batch size {global_batch_size} ({local_batch_size} "
            f"per worker x {accumulation_steps} accumulation steps)."
        )

    base_model, tokenizer = build_model_and_tokenizer(
        model_config,
        device,
        is_master=is_master,
    )
    train_dataset = HotpotJsonlDataset(train_file)
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=model_config["seed"],
        drop_last=False,
    )
    collator = HotpotQAReaderCollator(
        tokenizer,
        max_sequence_length=model_config["max_sequence_length"],
        stride=model_config["window_stride"],
        static_shapes=True,
        static_node_count=model_config.get("static_node_count", 256),
        graph_routing=model_config.get("graph_routing", "anchor"),
        graph_routing_seed=model_config.get("graph_routing_seed", 0),
        graph_paragraph_completion=model_config.get("graph_paragraph_completion", "off"),
        return_span_offsets=model_config.get("decode_from_source", False),
    )
    cpu_train_loader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        sampler=train_sampler,
        collate_fn=collator,
        num_workers=0,
        pin_memory=False,
    )
    train_loader = parallel_loader.MpDeviceLoader(cpu_train_loader, device)

    validation_loader = None
    if is_master:
        validation_dataset = HotpotJsonlDataset(validation_file)
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=local_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
            pin_memory=False,
        )
        print(
            f"Using complete splits: {len(train_dataset):,} train and "
            f"{len(validation_dataset):,} validation examples."
        )

    train_reader(
        base_model,
        train_loader,
        validation_loader,
        device,
        tokenizer,
        model_config,
        xla_model=xm,
        rank=rank,
        train_sampler=train_sampler,
        gradient_accumulation_steps=accumulation_steps,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train the HotpotQA reader.")
    parser.add_argument(
        "--data-config",
        default="configs/data/hotpotqa_distractor_full.yaml",
        help="Dataset config path, relative to the repository folder.",
    )
    parser.add_argument(
        "--model-config",
        default="configs/models/bert_reader.yaml",
        help="Reader config path; choose bert_reader.yaml or gat_reader.yaml.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "xla"),
        default="auto",
        help="Training backend. Auto prefers a detected TPU, then CUDA, then CPU.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Override the configured batch size. On CUDA this is the total batch "
            "split across visible GPUs; on TPU it is the global batch size."
        ),
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=None,
        help=(
            "Per-process batch size. The remaining factor of --batch-size is "
            "implemented as gradient accumulation."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of training epochs in the model config.",
    )
    parser.add_argument(
        "--audit-span-alignment",
        action="store_true",
        help=(
            "Audit validation span labels through the tokenizer and exit without "
            "loading the reader model or training."
        ),
    )
    return parser.parse_args()


def main():
    arguments = parse_args()
    data_config = load_config(arguments.data_config)
    model_config = load_config(arguments.model_config)
    if arguments.batch_size is not None:
        if arguments.batch_size < 1:
            raise ValueError("--batch-size must be a positive integer.")
        model_config["batch_size"] = arguments.batch_size
    if arguments.microbatch_size is not None:
        if arguments.microbatch_size < 1:
            raise ValueError("--microbatch-size must be a positive integer.")
        model_config["microbatch_size"] = arguments.microbatch_size
    if arguments.epochs is not None:
        if arguments.epochs < 1:
            raise ValueError("--epochs must be a positive integer.")
        model_config["epochs"] = arguments.epochs
    sentence_attention = model_config.get("sentence_attention_layers")
    if sentence_attention:
        print(f"Training reader with sentence attention stack: {' -> '.join(sentence_attention)}")
    else:
        print(f"Training {'GAT-enhanced reader' if model_config['use_graph'] else 'BERT reader baseline'}")
    train_file, validation_file = validate_prepared_data(data_config)
    if arguments.audit_span_alignment:
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["model_name"], use_fast=True
        )
        _, validation_loader, _, _ = build_data_loaders(
            train_file,
            validation_file,
            tokenizer,
            model_config,
            model_config.get("microbatch_size", model_config["batch_size"]),
            include_training=False,
            device_type="cpu",
        )
        audit = audit_reader_span_alignment(validation_loader)
        audit["file"] = str(validation_file)
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return

    device_name = resolve_device(arguments.device)

    if device_name == "xla":
        import torch_xla.distributed.xla_multiprocessing as xmp

        # Kaggle's TPU image exports "local" as a single host address. PJRT
        # interprets it as a worker list and cannot initialize the v5e-8 slice
        # when xmp.spawn starts one process per TPU core.
        if os.environ.get("TPU_PROCESS_ADDRESSES") == "local":
            os.environ.pop("TPU_PROCESS_ADDRESSES")

        print("Launching PyTorch/XLA workers.")
        xmp.spawn(
            xla_worker,
            args=(arguments, model_config, train_file, validation_file),
            start_method="spawn",
        )
        return

    if device_name == "cuda":
        world_size = torch.cuda.device_count()
        required_devices = model_config.get("required_cuda_devices")
        if required_devices is not None and world_size != required_devices:
            raise RuntimeError(
                f"This configuration requires {required_devices} CUDA devices, but {world_size} are visible."
            )
        if world_size > 1:
            if model_config["batch_size"] % world_size != 0:
                raise ValueError(
                    f"Configured global batch size ({model_config['batch_size']}) "
                    f"must be divisible by the visible GPU count ({world_size})."
                )
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as port_socket:
                port_socket.bind(("127.0.0.1", 0))
                port = port_socket.getsockname()[1]
            init_method = f"tcp://127.0.0.1:{port}"
            multiprocessing.spawn(
                cuda_worker,
                args=(
                    world_size,
                    init_method,
                    arguments,
                    model_config,
                    train_file,
                    validation_file,
                ),
                nprocs=world_size,
                join=True,
            )
            return

    run_single_device(
        arguments,
        model_config,
        train_file,
        validation_file,
        device_name,
    )


if __name__ == "__main__":
    main()
