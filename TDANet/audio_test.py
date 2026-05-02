###
# Author: Kai Li (modified for local pretrained)
# Date: 2021-06-21
# LastEditTime: 2025-08-20
###

import os
import torch
import yaml
import json
import argparse
import warnings
import soundfile as sf
warnings.filterwarnings("ignore")

import look2hear.models
import look2hear.datas
from look2hear.metrics import MetricsTracker
from look2hear.utils import RichProgressBarTheme, MyMetricsTextColumn, BatchesProcessedColumn

from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

parser = argparse.ArgumentParser()
parser.add_argument("--conf_dir",
                    default="TDANet/tdanet_finetune.yml",
                    help="Path to training config YAML")

compute_metrics = ["si_sdr", "sdr"]

def main(config):

    max_samples = 3000   # تقييم أول 3000 عينة فقط

    metricscolumn = MyMetricsTextColumn(style=RichProgressBarTheme.metrics)
    progress = Progress(
        TextColumn("[bold blue]Testing", justify="right"),
        BarColumn(bar_width=None),
        "•",
        BatchesProcessedColumn(style=RichProgressBarTheme.batch_progress), 
        "•",
        TransferSpeedColumn(),
        "•",
        TimeRemainingColumn(),
        "•",
        metricscolumn
    )

    # مجلد النتائج
    exp_dir = os.path.join(os.getcwd(), "Experiments", "checkpoint", config["train_conf"]["exp"]["exp_name"])
    os.makedirs(exp_dir, exist_ok=True)
    ex_save_dir = os.path.join(exp_dir, "results/")
    os.makedirs(ex_save_dir, exist_ok=True)

    # إعداد النموذج
    audionet_name = config["train_conf"]["audionet"]["audionet_name"]
    audionet_config = config["train_conf"]["audionet"]["audionet_config"]
    pretrained_path = config["train_conf"]["audionet"]["pretrained_path"]

    model = getattr(look2hear.models, audionet_name)(
        sample_rate=config["train_conf"]["datamodule"]["data_config"]["sample_rate"],
        **audionet_config
    )

    # تحميل الأوزان المحفوظة
    checkpoint = torch.load(pretrained_path, map_location="cpu")

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # ✅ معالجة أسماء المفاتيح إذا فيها "audio_model."
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("audio_model."):
            new_state_dict[k.replace("audio_model.", "", 1)] = v
        else:
            new_state_dict[k] = v

    # تحميل الـ weights المعدلة
    model.load_state_dict(new_state_dict, strict=True)
    print(f"✅ Loaded pretrained model from {pretrained_path}")

    # كل شيء على CPU
    device = "cpu"
    model.to(device)
    model_device = next(model.parameters()).device

    # إعداد datamodule
    datamodule = getattr(look2hear.datas, config["train_conf"]["datamodule"]["data_name"])(
        **config["train_conf"]["datamodule"]["data_config"]
    )
    datamodule.setup()

    # استخدام make_loader للحصول على test_dataset
    _, _, _ = datamodule.make_loader()  # لا نحتاج إلى loaders هنا
    test_set = datamodule.test_dataset

    # إعداد Metrics
    metrics = MetricsTracker(save_file=os.path.join(ex_save_dir, "metricsafter2.csv"))

    torch.no_grad().__enter__()
    with progress:
        loop_range = min(len(test_set), max_samples)
        for idx in progress.track(range(loop_range)):
            sample = test_set[idx]  # قاموس من __getitem__

            # تحميل الصوت
            mix_audio, _ = sf.read(sample["mix_path"])
            s1_audio, _ = sf.read(sample["s1_path"])
            s2_audio, _ = sf.read(sample["s2_path"])

            # تحويل الصوت إلى mono إذا كان ستيريو
            if mix_audio.ndim > 1:
                mix_audio = mix_audio.mean(axis=1)
            if s1_audio.ndim > 1:
                s1_audio = s1_audio.mean(axis=1)
            if s2_audio.ndim > 1:
                s2_audio = s2_audio.mean(axis=1)

            # تطابق الأطوال
            min_len = min(len(mix_audio), len(s1_audio), len(s2_audio))
            mix_audio = mix_audio[:min_len]
            s1_audio = s1_audio[:min_len]
            s2_audio = s2_audio[:min_len]

            # تحويل إلى Tensors
            mix = torch.tensor(mix_audio, dtype=torch.float32).to(model_device)
            sources = torch.stack([
                torch.tensor(s1_audio, dtype=torch.float32),
                torch.tensor(s2_audio, dtype=torch.float32)
            ]).to(model_device)

            key = sample["mix_path"]  # استخدام المسار كمعرف
            est_sources = model(mix[None])
            est_sources_np = est_sources.squeeze(0)
            metrics(mix=mix, clean=sources, estimate=est_sources_np, key=key)

            if idx % 50 == 0:
                metricscolumn.update(metrics.update())

    # النتائج النهائية
    results = metrics.final()

    out_path = os.path.join(exp_dir, "baseline_metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"✅ Saved baseline metrics to {out_path}")


if __name__ == "__main__":
    args = parser.parse_args()
    arg_dic = dict(vars(args))

    with open(args.conf_dir, "rb") as f:
        train_conf = yaml.safe_load(f)
    arg_dic["train_conf"] = train_conf

    main(arg_dic)
