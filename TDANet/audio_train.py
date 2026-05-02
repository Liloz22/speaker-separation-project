import os
import sys
import torch
from torch import Tensor
import argparse
import json
import look2hear.datas
import look2hear.models
import look2hear.system
import look2hear.losses
import look2hear.metrics
import look2hear.utils
from look2hear.system import make_optimizer
from dataclasses import dataclass
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, RichProgressBar
from pytorch_lightning.callbacks.progress.rich_progress import *
from rich.console import Console
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from rich import print, reconfigure
from collections.abc import MutableMapping
from look2hear.utils import print_only, MyRichProgressBar, RichProgressBarTheme
from pytorch_lightning.callbacks import ProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint

parser = argparse.ArgumentParser()
parser.add_argument(
    "--conf_dir",
    default="TDANet/tdanet_finetune.yml",
    help="Full path to save best validation model",
)

def main(config):
    print_only("Instantiating datamodule <{}>".format(config["datamodule"]["data_name"]))
    datamodule: object = getattr(look2hear.datas, config["datamodule"]["data_name"])(
        **config["datamodule"]["data_config"]
    )
    datamodule.setup()

    train_loader, val_loader, test_loader = datamodule.make_loader()
    print(f"🔍 عدد عينات التدريب: {len(train_loader.dataset)}")

    print_only("Instantiating AudioNet <{}>".format(config["audionet"]["audionet_name"]))
    model = getattr(look2hear.models, config["audionet"]["audionet_name"])(
        sample_rate=config["datamodule"]["data_config"]["sample_rate"],
        **config["audionet"]["audionet_config"],
    )

    # ✅ تحميل الأوزان المدربة مسبقًا (قبل تعديل requires_grad)
    if config["audionet"].get("pretrained_path"):
        checkpoint = torch.load(config["audionet"]["pretrained_path"], map_location="cpu")
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("✅ Loaded pretrained weights from:", config["audionet"]["pretrained_path"])
    else:
        print("⚠️ No pretrained weights path provided, training from scratch.")

    if config["audionet"]["audionet_name"] == "TDANet":
        trainable_params = []
        for name, param in model.named_parameters():
            if name.startswith("mask_net") or name.startswith("decoder"):
                param.requires_grad = True
                trainable_params.append(param)
                print(f"🔧 Fine-tune: {name}")
            else:
                param.requires_grad = False
                print(f"⛔ Frozen: {name}")
    else:
        trainable_params = list(model.parameters())

    print_only("Instantiating Optimizer <{}>".format(config["optimizer"]["optim_name"]))
    optimizer = make_optimizer(trainable_params, **config["optimizer"])

    # Define scheduler
    scheduler = None
    if config["scheduler"]["sche_name"]:
        print_only("Instantiating Scheduler <{}>".format(config["scheduler"]["sche_name"]))
        if config["scheduler"]["sche_name"] != "DPTNetScheduler":
            scheduler = getattr(torch.optim.lr_scheduler, config["scheduler"]["sche_name"])(
                optimizer=optimizer, **config["scheduler"]["sche_config"]
            )
        else:
            scheduler = {
                "scheduler": getattr(look2hear.system.schedulers, config["scheduler"]["sche_name"])(
                    optimizer, len(train_loader) // config["datamodule"]["data_config"]["batch_size"], 64
                ),
                "interval": "step",
            }

    # Save config
    config["main_args"]["exp_dir"] = os.path.join(
        os.getcwd(), "Experiments", "checkpoint", config["exp"]["exp_name"]
    )
    exp_dir = config["main_args"]["exp_dir"]
    os.makedirs(exp_dir, exist_ok=True)
    conf_path = os.path.join(exp_dir, "conf.yml")
    with open(conf_path, "w") as outfile:
        import yaml
        yaml.safe_dump(config, outfile)

    # Define Loss function
    print_only("Instantiating Loss, Train <{}>, Val <{}>".format(
        config["loss"]["train"]["sdr_type"], config["loss"]["val"]["sdr_type"]
    ))
    loss_func = {
        "train": getattr(look2hear.losses, config["loss"]["train"]["loss_func"])(
            getattr(look2hear.losses, config["loss"]["train"]["sdr_type"]),
            **config["loss"]["train"]["config"],
        ),
        "val": getattr(look2hear.losses, config["loss"]["val"]["loss_func"])(
            getattr(look2hear.losses, config["loss"]["val"]["sdr_type"]),
            **config["loss"]["val"]["config"],
        ),
    }

    print_only("Instantiating System <{}>".format(config["training"]["system"]))
    system = getattr(look2hear.system, config["training"]["system"])(
        audio_model=model,
        loss_func=loss_func,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scheduler=scheduler,
        config=config,
    )


    # print_only("🔍 Evaluating model BEFORE training on 1 random sample of 400 files...")
    # system.eval()
    # system.freeze()

    # train_losses = []
    # val_losses = []

    # for i in range(1):
    #     print_only(f"🔁 Sampling {i+1}/1 (train)...")
    #     train_loss = system.evaluate_loss(train_loader, stage="train", max_batches=400, random_sample=True)
    #     train_losses.append(train_loss)

    #     print_only(f"🔁 Sampling {i+1}/1 (val)...")
    #     val_loss = system.evaluate_loss(val_loader, stage="val", max_batches=400, random_sample=True)
    #     val_losses.append(val_loss)

    #     print(f"📉 Sample {i+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

    # before_training_metrics = {
    #     "train_loss_samples": train_losses,
    #     "val_loss_samples": val_losses,
    #     "train_loss_mean": sum(train_losses) / len(train_losses),
    #     "val_loss_mean": sum(val_losses) / len(val_losses)
    # }

    # with open(os.path.join(exp_dir, "metrics_before_trainingtest1.json"), "w") as f:
    #     json.dump(before_training_metrics, f, indent=4)

    # print_only("✅ Saved pre-training evaluation metrics.")

    print_only("🔍 Evaluating model AFTER training...")

    ckpt_path = r"C:\Users\User\Desktop\tda\TDANet\TDANet\TDANet\Experiments\checkpoint\FineTune7_TDANet\epoch=epoch=04_train_loss=train_loss=0_0000_val_loss=val_loss=0.ckpt"

    state_dict = torch.load(ckpt_path, map_location="cpu")
    system.load_state_dict(state_dict=state_dict["state_dict"])
    system.cpu()
    system.eval()
    system.freeze()

    train_loss = system.evaluate_loss(train_loader, stage="train", max_batches=400, random_sample=True)
    val_loss = system.evaluate_loss(val_loader, stage="val", max_batches=400, random_sample=True)

    print(f"✅ [After Training] Train Loss: {train_loss:.4f}")
    print(f"✅ [After Training] Val Loss:   {val_loss:.4f}")

    # ✅ احفظ النتائج بعد التدريب
    after_training_metrics = {
        "train_loss_after": train_loss,
        "val_loss_after": val_loss
    }
    with open(os.path.join(exp_dir, "metrics_after_training.json"), "w") as f:
        json.dump(after_training_metrics, f, indent=4)
    # Define callbacks

    print_only("Instantiating ModelCheckpoint")
    callbacks = []
    
    checkpoint = ModelCheckpoint(
            dirpath=exp_dir,
            filename="epoch={epoch:02d}-train_loss={train_loss:.4f}-val_loss={val_loss:.4f}",
            monitor="val_loss/dataloader_idx_0",
            mode="min",
            save_top_k=-1,       # احفظ كل الموديلات
            verbose=True,
            save_last=True,
            every_n_epochs=1,    # كل إيبـوك
        )
    callbacks.append(checkpoint)

    if config["training"]["early_stop"]:
        print_only("Instantiating EarlyStopping")
        callbacks.append(EarlyStopping(**config["training"]["early_stop"]))
    callbacks.append(ProgressBar())

    # Setup logger
    if torch.cuda.is_available():
        devices = config["training"]["gpus"][0]
        accelerator = "cuda"
    else:
        devices = 1
        accelerator = "cpu"

    logger_dir = os.path.join(os.getcwd(), "Experiments", "tensorboard_logs")
    os.makedirs(os.path.join(logger_dir, config["exp"]["exp_name"]), exist_ok=True)
    comet_logger = WandbLogger(
        name=config["exp"]["exp_name"],
        save_dir=os.path.join(logger_dir, config["exp"]["exp_name"]),
        project="Real-work-dataset",
    )
    logger = TensorBoardLogger("lightning_logs", name="tda_experiment")

    trainer = pl.Trainer(
        logger=logger,
        max_epochs=5,                # 5 إيبـوك
        detect_anomaly=True,
        accelerator=accelerator,
        devices=devices,
        callbacks=callbacks,
        limit_train_batches=13000,   # 13 ألف batch
        limit_val_batches=1000,
        limit_test_batches=10,
    )
    trainer.fit(system)

    print_only("Finished Training")
    
    best_k = {k: v.item() for k, v in checkpoint.best_k_models.items()}
    with open(os.path.join(exp_dir, "best_k_models.json"), "w") as f:
        json.dump(best_k, f, indent=0)

    to_save = system.audio_model.serialize()
    torch.save(to_save, os.path.join(exp_dir, "best_model.pth"))


    # ====== تقييم بعد التدريب =======
#   # ====== تقييم بعد التدريب =======
#     print_only("🔍 Evaluating model AFTER training...")

#     ckpt_path = r"C:\Users\User\Desktop\tda\TDANet\TDANet\TDANet\Experiments\checkpoint\FineTune7_TDANet\epoch=epoch=04_train_loss=train_loss=0_0000_val_loss=val_loss=0.ckpt"

#     state_dict = torch.load(ckpt_path, map_location="cpu")
#     system.load_state_dict(state_dict=state_dict["state_dict"])
#     system.cpu()
#     system.eval()
#     system.freeze()

#     train_loss = system.evaluate_loss(train_loader, stage="train", max_batches=400, random_sample=True)
#     val_loss = system.evaluate_loss(val_loader, stage="val", max_batches=400, random_sample=True)

#     print(f"✅ [After Training] Train Loss: {train_loss:.4f}")
#     print(f"✅ [After Training] Val Loss:   {val_loss:.4f}")

#     # ✅ احفظ النتائج بعد التدريب
#     after_training_metrics = {
#         "train_loss_after": train_loss,
#         "val_loss_after": val_loss
#     }
#     with open(os.path.join(exp_dir, "metrics_after_training.json"), "w") as f:
#         json.dump(after_training_metrics, f, indent=4)



if __name__ == "__main__":
    import yaml
    from pprint import pprint
    from look2hear.utils.parser_utils import (
        prepare_parser_from_dict,
        parse_args_as_dict,
    )

    args = parser.parse_args()
    with open(args.conf_dir) as f:
        def_conf = yaml.safe_load(f)
    parser = prepare_parser_from_dict(def_conf, parser=parser)

    arg_dic, plain_args = parse_args_as_dict(parser, return_plain_args=True)
    main(arg_dic)
