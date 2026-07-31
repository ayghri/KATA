"""Logger for Zoology experiments.

Behavior:
  - If WandB `entity` AND `project_name` are both set, logs to WandB as before.
  - Always ALSO writes a per-run JSON file at
        <results_dir>/<sweep_id>/<run_id>.json
    capturing every `log(...)` call plus the model's state size and param
    count. This means results are always persisted even when WandB is off.

`<results_dir>` resolves to `$ZOOLOGY_RESULTS_DIR` if set, else to
`<repo-root>/experiments/results/zoology/` (two levels above this file).
"""
import json
import os
from pathlib import Path

from zoology.config import TrainConfig
from zoology.model import LanguageModel


def _default_results_dir() -> Path:
    override = os.environ.get("ZOOLOGY_RESULTS_DIR")
    if override:
        return Path(override)
    # logger.py lives at repositories/zoology/zoology/logger.py. The kata
    # repo root is parents[3].
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "experiments" / "results" / "zoology"


class WandbLogger:
    def __init__(self, config: TrainConfig):
        self.config = config
        self._use_wandb = bool(
            config.logger.project_name is not None
            and config.logger.entity is not None
        )

        sweep_id = config.sweep_id or "default"
        run_id = config.run_id or "run"
        results_dir = _default_results_dir() / sweep_id
        results_dir.mkdir(parents=True, exist_ok=True)
        self._json_path = results_dir / f"{run_id}.json"
        self._record: dict = {
            "run_id": run_id,
            "sweep_id": sweep_id,
            "project_name": config.logger.project_name,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "model_name": config.model.name,
            "d_model": config.model.d_model,
            "n_layers": config.model.n_layers,
            "epochs": [],
        }

        if self._use_wandb:
            # lazy: optional (wandb.mode=disabled)
            import wandb
            self.run = wandb.init(
                name=config.run_id,
                entity=config.logger.entity,
                project=config.logger.project_name,
            )

    # WandB-compatible API -----------------------------------------------------

    def log_config(self, config: TrainConfig):
        self._record["config"] = config.model_dump()
        self._flush()
        if self._use_wandb:
            self.run.config.update(config.model_dump(), allow_val_change=True)

    def log_model(self, model: LanguageModel, config: TrainConfig):
        max_seq_len = max(c.input_seq_len for c in config.data.test_configs)
        try:
            state_size = model.state_size(sequence_length=max_seq_len)
        except Exception:
            state_size = None
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self._record["num_parameters"] = n_params
        self._record["state_size"] = state_size
        self._record["max_seq_len"] = max_seq_len
        self._flush()

        if self._use_wandb:
            # lazy: optional (wandb.mode=disabled)
            import wandb
            wandb.log({"num_parameters": n_params, "state_size": state_size})
            wandb.watch(model)

    def log(self, metrics: dict):
        # Zoology's Trainer calls log(...) per-batch with {"train/loss", "epoch"}
        # AND once per epoch with {"valid/loss", "valid/accuracy", ...}. Only the
        # per-epoch validation records are interesting for downstream summary;
        # skipping the per-batch firehose keeps the JSON small.
        if "valid/accuracy" in metrics:
            self._record["epochs"].append(dict(metrics))
            self._record["best_valid_accuracy"] = max(
                self._record.get("best_valid_accuracy", -1.0),
                float(metrics["valid/accuracy"]),
            )
            # save the best of EACH slice metric separately (e.g. per num_kv_pairs),
            # so MQAR vs overwrite (disjoint kv slices) don't collapse into one number.
            bps = self._record.setdefault("best_per_slice", {})
            for k, v in metrics.items():
                if "/accuracy" in k and k != "valid/accuracy":
                    try:
                        bps[k] = max(bps.get(k, -1.0), float(v))
                    except (TypeError, ValueError):
                        pass
            self._flush()
        if self._use_wandb:
            # lazy: optional (wandb.mode=disabled)
            import wandb
            wandb.log(metrics)

    def finish(self):
        self._flush()
        if self._use_wandb:
            self.run.finish()

    # JSON sink ----------------------------------------------------------------

    def _flush(self):
        try:
            self._json_path.write_text(json.dumps(self._record, indent=2, default=str))
        except Exception:
            # Never let logger failures kill training.
            pass

    # Back-compat attribute. Old code checked logger.no_logger to decide
    # whether to skip wandb-only calls.
    @property
    def no_logger(self) -> bool:
        return not self._use_wandb
