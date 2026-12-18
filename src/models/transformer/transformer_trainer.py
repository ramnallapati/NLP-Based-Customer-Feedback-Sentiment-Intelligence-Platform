
import copy
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from src.models.transformer.transformer_evaluator import (
    TransformerEvaluator,
)


class TransformerTrainer:
    """Train and select the best Transformer checkpoint."""

    def __init__(
        self,
        model,
        train_dataset,
        validation_dataset,
        config,
        device,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.config = config
        self.device = device

        self.training_config = config["phase8"]["training"]
        self.evaluator = TransformerEvaluator()

    def _create_loaders(self):
        """Create training and validation DataLoaders."""

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.training_config["train_batch_size"],
            shuffle=True,
            num_workers=self.training_config["num_workers"],
            pin_memory=(self.device.type == "cuda"),
        )

        validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=self.training_config["eval_batch_size"],
            shuffle=False,
            num_workers=self.training_config["num_workers"],
            pin_memory=(self.device.type == "cuda"),
        )

        return train_loader, validation_loader

    def train(self, output_dir):
        """Train the model and save the best validation checkpoint."""

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        train_loader, validation_loader = self._create_loaders()

        epochs = self.training_config["epochs"]
        total_steps = len(train_loader) * epochs

        if len(self.train_dataset) == 0:
            raise ValueError("Training dataset is empty.")

        if len(self.validation_dataset) == 0:
            raise ValueError("Validation dataset is empty.")

        if total_steps == 0:
            raise ValueError("No training batches were created.")

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.training_config["learning_rate"],
            weight_decay=self.training_config["weight_decay"],
        )

        warmup_steps = int(
            total_steps * self.training_config["warmup_ratio"]
        )

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        best_f1 = -1.0
        best_epoch = 0
        best_state = None
        patience = 0

        early_stopping_patience = self.training_config[
            "early_stopping_patience"
        ]

        gradient_clip = self.training_config["gradient_clip"]

        history = []
        overall_start = time.perf_counter()

        print(f"Training device: {self.device}")
        print(f"Training records: {len(self.train_dataset):,}")
        print(f"Validation records: {len(self.validation_dataset):,}")
        print(f"Training batches per epoch: {len(train_loader):,}")
        print(f"Total planned epochs: {epochs}")
        print("-" * 60)

        for epoch in range(epochs):
            epoch_start = time.perf_counter()

            self.model.train()
            total_loss = 0.0

            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{epochs}",
                unit="batch",
            )

            for batch in progress:
                optimizer.zero_grad(set_to_none=True)

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                loss = outputs.loss

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite training loss detected. "
                        "Check the learning rate and training data."
                    )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    gradient_clip,
                )

                optimizer.step()
                scheduler.step()

                batch_loss = loss.item()
                total_loss += batch_loss

                progress.set_postfix(
                    loss=f"{batch_loss:.4f}"
                )

            average_loss = total_loss / len(train_loader)

            # Validation
            actuals, predictions = self.evaluator.predict(
                self.model,
                validation_loader,
                self.device,
            )

            metrics = self.evaluator.calculate_metrics(
                actuals,
                predictions,
            )

            validation_f1 = metrics["f1_macro"]

            epoch_elapsed = time.perf_counter() - epoch_start

            epoch_result = {
                "epoch": epoch + 1,
                "training_loss": average_loss,
                **metrics,
                "epoch_seconds": round(epoch_elapsed, 2),
            }

            history.append(epoch_result)

            print("\n" + "=" * 60)
            print(f"Epoch: {epoch + 1}/{epochs}")
            print(f"Training loss: {average_loss:.4f}")
            print(f"Validation macro F1: {validation_f1:.4f}")
            print(f"Epoch duration: {epoch_elapsed / 60:.2f} minutes")

            if validation_f1 > best_f1:
                best_f1 = validation_f1
                best_epoch = epoch + 1
                patience = 0

                best_state = copy.deepcopy(
                    self.model.state_dict()
                )

                self.model.save_pretrained(output_dir)

                print("Best model checkpoint saved.")

            else:
                patience += 1
                print(
                    f"No improvement. "
                    f"Early stopping patience: "
                    f"{patience}/{early_stopping_patience}"
                )

            print("=" * 60)

            if patience >= early_stopping_patience:
                print("Early stopping activated.")
                break

        if best_state is None:
            raise RuntimeError(
                "No best model checkpoint was created."
            )

        self.model.load_state_dict(best_state)

        total_elapsed = time.perf_counter() - overall_start

        print("\nTraining completed.")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation macro F1: {best_f1:.4f}")
        print(
            f"Total training time: "
            f"{total_elapsed / 60:.2f} minutes"
        )

        return {
            "best_epoch": best_epoch,
            "best_validation_f1": best_f1,
            "history": history,
            "training_seconds": round(total_elapsed, 2),
        }
