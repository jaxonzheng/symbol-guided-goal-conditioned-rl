"""Optional W&B integration kept outside the official TD3+BC implementation."""


class OptionalWandbLogger:
    def __init__(
        self,
        *,
        enabled=False,
        project=None,
        entity=None,
        group=None,
        name=None,
        mode=None,
        tags=None,
        config=None,
    ):
        self.run = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "W&B logging was requested, but the wandb package is unavailable"
            ) from exc

        kwargs = {
            "project": project,
            "entity": entity,
            "group": group,
            "name": name,
            "tags": tags or None,
            "config": config or {},
        }
        if mode is not None:
            kwargs["mode"] = mode
        self.run = wandb.init(**kwargs)
        wandb.define_metric("training_step")
        wandb.define_metric("train/*", step_metric="training_step")
        wandb.define_metric("evaluation_step")
        wandb.define_metric("eval/*", step_metric="evaluation_step")

    @property
    def enabled(self):
        return self.run is not None

    @property
    def run_id(self):
        return None if self.run is None else self.run.id

    def log_training(self, metrics, step):
        if self.run is not None:
            self.run.log({"training_step": int(step), **metrics})

    def log_evaluation(self, metrics, step):
        """Shared hook for success rate/return metrics once evaluation is enabled."""
        if self.run is not None:
            payload = {f"eval/{key}": value for key, value in metrics.items()}
            self.run.log({"evaluation_step": int(step), **payload})

    def finish(self):
        if self.run is not None:
            self.run.finish()
